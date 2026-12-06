#!/usr/bin/env python3
"""Build the injection text for a conversation (SPEC.md: 注入).

Usage: python3 scripts/inject.py <memory-repo> [--with <subject-id>]
           [--today YYYY-MM-DD] [--match any|all] [--query "<utterance>"]
           [--profile roleplay|agent]
           [--scoring bm25|legacy] [--depth-mode soft|hard]
           [--prf | --no-prf] [--temporal-boost | --no-temporal-boost]
           [--archive-fallback | --no-archive-fallback]
           [--hops 1|2] [--min-score FLOAT] [--max-tokens N] [--max-related N]
           [--fatrag <receptacle-dir>] [--max-classification <level>]
           [--fatrag-max N] [keyword...]

Selection is 100% deterministic (no embeddings, no internal LLM):
- Multilingual BM25 (CJK 2-grams + English stopword-filtered stems) with
  subject mention detection and entity boost.
- Soft depth penalty (surface slightly favored over settled without letting
  weak surface hits evict strongly matched settled memories).
- Bidirectional 1-hop / 2-hop `related` expansion with reserved slots.
- Optional deterministic 2-stage PRF (pseudo-relevance feedback) for multi-hop
  and vocabulary-gap queries.
- Temporal query detection + `event_date` boost and chronological ordering.
- Optional `archive/` fallback when live entries score below threshold.

Output groups, in order (SPEC.md + fatrag.md):
1. core-depth entries, always included and fused into a single paragraph;
2. fatrag static knowledge packs (if --fatrag is provided, cap --fatrag-max);
3. keyword/query-matched entries (+ bidirectional `related` neighbors);
4. pinned entries and active intentions, always included (cap 5 each).
Output is entry/pack bodies only - no frontmatter, no labels, no headings.
Entries whose status != active or whose ttl_days has passed since
`updated` are never injected.

Exit codes: 0 = something injected, 1 = nothing selected,
2 = usage error or index unreadable.
Standard library only.
"""
import argparse
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry
from text_search import (
    ASSISTANT_TURN_RE,
    JP_STOP_BIGRAMS,
    USER_TURN_RE,
    bipartite_ppr_scores,
    bm25_scores,
    dialogue_role_target,
    estimate_tokens,
    extract_entities,
    extract_temporal_signals,
    fuzzy_recover_tokens,
    normalize,
    pack_focused_passages,
    speaker_alignment_score,
    split_passages,
    split_query_clauses,
    temporal_match_boost,
    tokenize,
)

MAX_RELATED = 10
MAX_INTENTIONS = 5
MAX_PINNED = 5
MAX_CORE = 10
DEPTH_RANK = {"surface": 0, "settled": 1, "core": 2}
CJK_END_PUNCT = ("。", "！", "？", "」", "』", "）", "、")
CLASSIFICATION_RANK = {"public": 0, "internal": 1, "confidential": 2}
PUNCT_RE = re.compile(r"[\s。、．，,.!！?？「」『』（）()\[\]\-—・:/]+")
CONTENT_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u30a0-\u30ffA-Za-z0-9]")

PROFILE_DEFAULTS = {
    "roleplay": {
        "scoring": "bm25",
        "depth_mode": "soft",
        "settled_factor": 0.90,
        "prf": False,
        "temporal_boost": True,
        "archive_fallback": False,
        "hops": 1,
        "min_score": 0.0,
        "max_tokens": 0,
        "max_related": MAX_RELATED,
        "neighbor_reserve": 3,
        "passage_packing": False,
        "submodular": False,
        "fuzzy_recovery": True,
        "speaker_align": True,
        "ppr": False,
    },
    "agent": {
        "scoring": "bm25",
        "depth_mode": "soft",
        "settled_factor": 0.98,
        "prf": True,
        "temporal_boost": True,
        "archive_fallback": True,
        "hops": 2,
        "min_score": 0.5,
        "max_tokens": 2500,
        "max_related": 20,
        "neighbor_reserve": 5,
        "passage_packing": True,
        "submodular": False,
        "fuzzy_recovery": True,
        "speaker_align": True,
        "ppr": True,
    },
}


def _query_grams(text):
    """Legacy character 2-gram + alphanumeric token extractor (for ablation)."""
    norm = normalize(text)
    compact = PUNCT_RE.sub("", norm)
    grams = set()
    for i in range(max(0, len(compact) - 1)):
        g = compact[i:i + 2]
        if g not in JP_STOP_BIGRAMS:
            grams.add(g)
    for tok in re.findall(r"[a-z0-9_]{2,}", norm):
        grams.add(tok)
    return grams


def _subject_tokens(subject):
    """Normalized tokens for named subjects/parties (excluding self/shared)."""
    if not subject or subject in ("self", "shared", "counterpart"):
        return set()
    if subject.startswith("rel:"):
        tokens = set()
        for party in subject[4:].split("|"):
            if party and party != "self":
                tokens.add(normalize(party))
                tokens.add(normalize(party.split(":", 1)[-1]))
        return tokens
    return {normalize(subject), normalize(subject.split(":", 1)[-1])}


def _mentioned(tokens, terms, query_norm):
    if any(t in tokens for t in terms):
        return True
    if query_norm:
        return any(tok and tok in query_norm for tok in tokens)
    return False


def eligible(entry, interlocutor, terms, query_norm=""):
    """Audience filter for the multi-party profile (multi.md)."""
    if interlocutor is None:
        return True
    subject = entry.get("subject", "")
    if subject in (interlocutor, "shared"):
        return True
    if subject == "self":
        target = entry.get("for", "")
        return not target or target == interlocutor
    if subject.startswith("rel:"):
        parties = subject[4:].split("|")
        if interlocutor in parties:
            return True
        return _mentioned(_subject_tokens(subject), terms, query_norm)
    return _mentioned(_subject_tokens(subject), terms, query_norm)


def expired(entry, today):
    ttl = entry.get("ttl_days")
    if ttl is None:
        return False
    try:
        updated = date.fromisoformat(str(entry.get("updated", "")))
    except ValueError:
        return False
    return (today - updated).days > ttl


def _fuse_core(texts):
    if not texts:
        return ""
    out = texts[0]
    for part in texts[1:]:
        if out.endswith(CJK_END_PUNCT):
            out += part
        else:
            out += " " + part
    return out


def _term_hits(entry, body, terms):
    norm_body = normalize(body)
    subj_tokens = _subject_tokens(entry.get("subject", ""))
    kws = [normalize(str(k)) for k in (entry.get("keywords") or []) if k]
    return sum(
        1 for t in terms
        if t in norm_body or t in subj_tokens or any(t in kw for kw in kws)
    )


def _has_content_gram(grams):
    return any(CONTENT_CHAR_RE.search(g) for g in grams)


def _score_by_query_legacy(entries, bodies, query_norm, query_grams):
    """Legacy IDF-weighted character 2-gram scorer (kept for ablation)."""
    doc_grams = {e["id"]: _query_grams(bodies[e["id"]]) for e in entries}
    df = {}
    for grams in doc_grams.values():
        for g in grams:
            df[g] = df.get(g, 0) + 1
    n_docs = max(1, len(entries))
    scored = {}
    for e in entries:
        overlap = query_grams & doc_grams[e["id"]]
        subj_hit = any(
            tok and tok in query_norm
            for tok in _subject_tokens(e.get("subject", "")))
        if len(overlap) < 2 and not _has_content_gram(overlap) and not subj_hit:
            continue
        idf_sum = sum(math.log((n_docs + 1) / (df.get(g, 0) + 1)) + 1.0
                      for g in overlap)
        if subj_hit:
            idf_sum += 2.0
        scored[e["id"]] = idf_sum
    return scored


def _score_by_query_bm25(entries, bodies, raw_query, query_norm,
                         use_prf=False, use_temporal=True):
    """Backwards-compatible wrapper returning (scores, temporal_signals)."""
    scores, temporal_signals, _ = _score_by_query_bm25_detailed(
        entries, bodies, raw_query, query_norm,
        use_prf=use_prf, use_temporal=use_temporal,
        use_fuzzy=True, use_speaker_align=True, use_ppr=use_prf,
    )
    return scores, temporal_signals


def _score_by_query_bm25_detailed(entries, bodies, raw_query, query_norm,
                                  use_prf=False, use_temporal=True,
                                  use_fuzzy=True, use_speaker_align=True,
                                  use_ppr=False):
    """Multilingual doc+passage BM25 + fuzzy recovery + speaker alignment + PPR."""
    query_tokens = tokenize(raw_query)
    q_set = set(query_tokens)
    doc_tokens = {}
    kw_tokens = {}
    passage_tokens = {}
    passage_texts = {}
    passage_owner = {}
    passage_idx_map = {}
    has_extra_kw = False
    for e in entries:
        eid = e["id"]
        subj_extra = " ".join(_subject_tokens(e.get("subject", "")))
        evd = str(e.get("event_date", "") or "")
        body_toks = tokenize(f"{bodies[eid]} {subj_extra} {evd}")
        doc_tokens[eid] = body_toks
        for idx, ptxt in enumerate(split_passages(bodies[eid])):
            pid = f"{eid}#{idx}"
            passage_tokens[pid] = tokenize(ptxt)
            passage_texts[pid] = ptxt
            passage_owner[pid] = eid
            passage_idx_map[pid] = idx
        raw_kws = [str(k) for k in (e.get("keywords") or []) if k]
        if raw_kws:
            body_set = set(body_toks)
            extra = [t for t in tokenize(" ".join(raw_kws))
                     if t not in body_set]
            kw_tokens[eid] = extra
            if extra:
                has_extra_kw = True
        else:
            kw_tokens[eid] = []

    n_docs = max(1, len(entries))
    df = {}
    for toks in doc_tokens.values():
        for t in set(toks):
            df[t] = df.get(t, 0) + 1

    # Pillar 5: Zero-DF fuzzy char-trigram recovery for typos / rare inflections
    fuzzy_tokens = []
    if use_fuzzy and query_tokens and df:
        recovered = fuzzy_recover_tokens(query_tokens, df.keys())
        if recovered:
            fuzzy_tokens = list(recovered.values())

    effective_q_set = set(q_set) | set(fuzzy_tokens)

    scores = bm25_scores(query_tokens, doc_tokens, k1=1.5, b=0.45)
    if fuzzy_tokens:
        f_scores = bm25_scores(fuzzy_tokens, doc_tokens, k1=1.5, b=0.45)
        for eid, fsc in f_scores.items():
            scores[eid] = scores.get(eid, 0.0) + 0.75 * fsc

    # Local passage MaxSim BM25 prevents a specific fact in a longer entry
    # from being diluted by surrounding lines.
    passage_scores_by_entry = {}
    best_passage_pid = {}
    p_scores = {}
    if passage_tokens:
        p_scores = bm25_scores(query_tokens, passage_tokens, k1=1.2, b=0.35)
        if fuzzy_tokens:
            fp_scores = bm25_scores(fuzzy_tokens, passage_tokens, k1=1.2, b=0.35)
            for pid, fsc in fp_scores.items():
                p_scores[pid] = p_scores.get(pid, 0.0) + 0.75 * fsc
        best_p = {}
        for pid, psc in p_scores.items():
            eid = passage_owner[pid]
            pidx = passage_idx_map[pid]
            by_idx = passage_scores_by_entry.setdefault(eid, {})
            by_idx[pidx] = by_idx.get(pidx, 0.0) + psc
            if psc > best_p.get(eid, 0.0):
                best_p[eid] = psc
                best_passage_pid[eid] = pid
        for eid, bsc in best_p.items():
            scores[eid] = scores.get(eid, 0.0) + 0.60 * bsc

    # Local-window IDF co-occurrence bonus when >=2 distinct query terms
    # appear in the same passage window.
    if len(effective_q_set) >= 2 and passage_tokens:
        q_idf = {
            qt: math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
            for qt in effective_q_set
        }
        best_cooc = {}
        for pid, ptoks in passage_tokens.items():
            matched = effective_q_set & set(ptoks)
            if len(matched) >= 2:
                val = sum(q_idf[t] for t in matched) * (len(matched) / len(effective_q_set))
                eid = passage_owner[pid]
                pidx = passage_idx_map[pid]
                by_idx = passage_scores_by_entry.setdefault(eid, {})
                by_idx[pidx] = by_idx.get(pidx, 0.0) + 0.25 * val
                if val > best_cooc.get(eid, 0.0):
                    best_cooc[eid] = val
        for eid, csc in best_cooc.items():
            scores[eid] = scores.get(eid, 0.0) + 0.15 * csc

    if has_extra_kw:
        kw_scores = bm25_scores(query_tokens, kw_tokens, k1=1.2, b=0.25)
        for eid, kscore in kw_scores.items():
            scores[eid] = scores.get(eid, 0.0) + 0.25 * kscore

    query_entities = extract_entities(raw_query)
    temporal_signals = (extract_temporal_signals(raw_query)
                        if use_temporal else None)

    # Pillar 2: Speaker-attributed passage alignment (fixes IDF=0 protagonist collapse)
    if use_speaker_align and query_entities and passage_texts:
        content_toks = effective_q_set - query_entities
        best_sp = {}
        for pid, ptxt in passage_texts.items():
            if ":" not in ptxt:
                continue
            sp_sc = speaker_alignment_score(ptxt, query_entities, content_toks)
            if sp_sc > 0.0:
                eid = passage_owner[pid]
                pidx = passage_idx_map[pid]
                by_idx = passage_scores_by_entry.setdefault(eid, {})
                by_idx[pidx] = by_idx.get(pidx, 0.0) + 0.40 * sp_sc
                if sp_sc > best_sp.get(eid, 0.0):
                    best_sp[eid] = sp_sc
        for eid, ssc in best_sp.items():
            if eid in scores:
                scores[eid] = scores.get(eid, 0.0) + 0.45 * ssc

    # Dialogue role alignment for User:/Assistant: transcripts (passage-level only,
    # so concise User facts are not drowned out by 500-1500 token Assistant essays).
    if use_speaker_align and passage_texts:
        role_target = dialogue_role_target(raw_query)
        if role_target == "user":
            for pid, ptxt in passage_texts.items():
                if USER_TURN_RE.match(ptxt):
                    eid = passage_owner[pid]
                    pidx = passage_idx_map[pid]
                    by_idx = passage_scores_by_entry.setdefault(eid, {})
                    by_idx[pidx] = by_idx.get(pidx, 0.0) * 1.9 + 0.35
        elif role_target == "assistant":
            for pid, ptxt in passage_texts.items():
                if ASSISTANT_TURN_RE.match(ptxt):
                    eid = passage_owner[pid]
                    pidx = passage_idx_map[pid]
                    by_idx = passage_scores_by_entry.get(eid)
                    if by_idx and by_idx.get(pidx, 0.0) > 0.0:
                        by_idx[pidx] *= 1.45

    for e in entries:
        eid = e["id"]
        subj_hit = any(
            tok and tok in query_norm
            for tok in _subject_tokens(e.get("subject", "")))
        if subj_hit:
            scores[eid] = scores.get(eid, 0.0) + 2.0

        if query_entities:
            body_norm = normalize(bodies[eid])
            ent_hits = sum(1 for ent in query_entities if ent in body_norm)
            if ent_hits:
                scores[eid] = scores.get(eid, 0.0) + ent_hits * 1.2

        if temporal_signals and eid in scores:
            t_boost = temporal_match_boost(e, bodies[eid], temporal_signals)
            if t_boost > 0.0:
                scores[eid] += t_boost

    # Pillar 3: Passage-scoped bipartite PPR diffusion (laser-focused on winning passages)
    if use_ppr and p_scores:
        ppr_map, passage_ppr = bipartite_ppr_scores(
            p_scores, passage_tokens, passage_owner, df, n_docs, effective_q_set,
            return_passage_scores=True)
        for eid, ppr_sc in ppr_map.items():
            scores[eid] = scores.get(eid, 0.0) + 1.15 * ppr_sc
        for pid, pval in passage_ppr.items():
            eid = passage_owner[pid]
            pidx = passage_idx_map[pid]
            by_idx = passage_scores_by_entry.setdefault(eid, {})
            by_idx[pidx] = by_idx.get(pidx, 0.0) + 0.90 * pval

    # Calibrated deterministic 2-stage PRF from top-2 rare terms (passage-focused
    # when multi-passage entries exist, full doc on concise entries).
    if use_prf and scores:
        top_ids = sorted(scores, key=lambda k: -scores[k])[:2]
        cand_weights = {}
        for rank_idx, tid in enumerate(top_ids):
            decay_w = 1.0 / (rank_idx + 1)
            seed_pid = best_passage_pid.get(tid)
            src_toks = passage_tokens.get(seed_pid) if seed_pid else doc_tokens[tid]
            if not src_toks:
                src_toks = doc_tokens[tid]
            for tok in set(src_toks):
                if tok in effective_q_set:
                    continue
                d_freq = df.get(tok, 1)
                if d_freq > max(2, n_docs * 0.35):
                    continue
                idf = math.log((n_docs - d_freq + 0.5) / (d_freq + 0.5) + 1.0)
                cand_weights[tok] = cand_weights.get(tok, 0.0) + idf * decay_w

        expansion_tokens = [
            tok for tok, _ in sorted(
                cand_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        ]
        if expansion_tokens:
            prf_scores = bm25_scores(expansion_tokens, doc_tokens, k1=1.5, b=0.45)
            for eid, pscore in prf_scores.items():
                scores[eid] = scores.get(eid, 0.0) + 0.50 * pscore

    # Clause sub-scores for compound multi-hop queries
    clause_scores = []
    clauses = split_query_clauses(raw_query)
    if clauses and passage_tokens:
        for c_toks in clauses:
            c_p = bm25_scores(c_toks, passage_tokens, k1=1.2, b=0.35)
            c_best = {}
            for pid, psc in c_p.items():
                eid = passage_owner[pid]
                if psc > c_best.get(eid, 0.0):
                    c_best[eid] = psc
            if c_best:
                clause_scores.append(c_best)

    best_passage_toks = {}
    for eid in scores:
        pid = best_passage_pid.get(eid)
        if pid and pid in passage_tokens:
            best_passage_toks[eid] = set(passage_tokens[pid])
        else:
            best_passage_toks[eid] = set(doc_tokens.get(eid, ()))

    details = {
        "passage_scores_by_entry": passage_scores_by_entry,
        "best_passage_tokens": best_passage_toks,
        "effective_q_set": effective_q_set,
        "df": df,
        "n_docs": n_docs,
        "clause_scores": clause_scores,
    }
    return scores, temporal_signals, details


def _submodular_rerank(scored_pairs, details, max_select):
    """Greedy residual-query & novelty-maximizing reranking for multi-hop coverage.

    Picks the top entry first, then discounts query terms and clauses already
    strongly covered by selected passages while softly penalizing redundant
    high-IDF lexical overlap so distinct evidence entries reach top-k.
    """
    if not scored_pairs or len(scored_pairs) <= 2 or not details:
        return [e for _, e in scored_pairs]

    q_set = details.get("effective_q_set") or set()
    df = details.get("df") or {}
    n_docs = max(1, details.get("n_docs", 1))
    best_ptoks = details.get("best_passage_tokens") or {}
    clause_scores = details.get("clause_scores") or []

    if not q_set:
        return [e for _, e in scored_pairs]

    q_idf = {
        t: math.log((n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0)
        for t in q_set
    }
    rare_cutoff = max(2, int(n_docs * 0.35))

    # Only rerank top candidate pool to keep latency tiny and preserve tail order
    pool_limit = min(len(scored_pairs), max(max_select * 2, 15))
    candidates = list(scored_pairs[:pool_limit])
    tail = [e for _, e in scored_pairs[pool_limit:]]

    remaining_w = {t: 1.0 for t in q_set}
    selected_rare = set()
    clause_covered = [False] * len(clause_scores)
    clause_top = []
    for c_map in clause_scores:
        top_c = sorted(c_map.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        clause_top.append({eid: sc for eid, sc in top_c})

    chosen = []
    # Always keep #1 as the strongest direct anchor
    first_sc, first_e = candidates.pop(0)
    chosen.append(first_e)
    f_toks = best_ptoks.get(first_e["id"], set())
    for t in (q_set & f_toks):
        remaining_w[t] *= 0.35
    selected_rare.update(t for t in f_toks if df.get(t, n_docs) <= rare_cutoff)
    for ci, ctop in enumerate(clause_top):
        if first_e["id"] in ctop:
            clause_covered[ci] = True

    k_target = min(max_select, len(candidates) + 1)
    while candidates and len(chosen) < k_target:
        best_idx = 0
        best_gain = -1e9
        for idx, (base_sc, cand_e) in enumerate(candidates):
            cid = cand_e["id"]
            ptoks = best_ptoks.get(cid, set())

            # Residual query term coverage bonus (high when covering uncovered terms)
            uncovered_gain = sum(
                q_idf[t] * remaining_w[t] for t in (q_set & ptoks)
            )
            # Uncovered clause bonus for compound multi-hop queries
            c_bonus = 0.0
            for ci, ctop in enumerate(clause_top):
                if not clause_covered[ci] and cid in ctop:
                    c_bonus = max(c_bonus, 0.30 * ctop[cid])

            # Soft novelty penalty when winning passage repeats already-selected rare terms
            cand_rare = {t for t in ptoks if df.get(t, n_docs) <= rare_cutoff}
            if cand_rare and selected_rare:
                overlap = len(cand_rare & selected_rare) / max(1, len(cand_rare))
            else:
                overlap = 0.0

            gain = (base_sc + 0.22 * uncovered_gain + c_bonus) * (1.0 - 0.18 * overlap)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx

        _, pick = candidates.pop(best_idx)
        chosen.append(pick)
        p_toks = best_ptoks.get(pick["id"], set())
        for t in (q_set & p_toks):
            remaining_w[t] *= 0.35
        selected_rare.update(t for t in p_toks if df.get(t, n_docs) <= rare_cutoff)
        for ci, ctop in enumerate(clause_top):
            if pick["id"] in ctop:
                clause_covered[ci] = True

    return chosen + [e for _, e in candidates] + tail


def _build_bidirectional_graph(live_by_id):
    adj = {eid: set() for eid in live_by_id}
    for eid, e in live_by_id.items():
        for rid in e.get("related", []) or []:
            if rid in live_by_id and rid != eid:
                adj[eid].add(rid)
                adj[rid].add(eid)
    return adj


def _expand_neighbors(direct, adj, live_by_id, excluded, direct_ids,
                      hops, order_pos):
    """Collect 1-hop (and optionally 2-hop) bidirectional neighbors."""
    hop1 = []
    seen = set(excluded) | set(direct_ids)
    for seed in direct:
        for rid in sorted(adj.get(seed["id"], ()), key=lambda x: order_pos[x]):
            if rid not in seen:
                seen.add(rid)
                hop1.append((1, live_by_id[rid]))

    hop2 = []
    if hops >= 2:
        for _, n1 in hop1:
            for rid in sorted(adj.get(n1["id"], ()), key=lambda x: order_pos[x]):
                if rid not in seen:
                    seen.add(rid)
                    hop2.append((2, live_by_id[rid]))

    combined = hop1 + hop2
    combined.sort(key=lambda item: (
        item[0],
        DEPTH_RANK.get(item[1].get("depth", "surface"), 0),
        order_pos[item[1]["id"]],
    ))
    return [e for _, e in combined]


def _apply_budget_and_cap(direct, neighbors, bodies, max_related,
                          max_tokens, neighbor_reserve):
    """Select direct + reserved neighbor entries within count and token budgets."""
    if neighbor_reserve > 0 and neighbors and max_related > 1:
        n_keep = min(len(neighbors), neighbor_reserve)
        d_cap = max(1, max_related - n_keep)
        ordered = direct[:d_cap] + neighbors[:n_keep]
        if len(ordered) < max_related:
            ordered += direct[d_cap:d_cap + (max_related - len(ordered))]
    else:
        ordered = (direct + neighbors)[:max_related]

    if max_tokens <= 0:
        return ordered[:max_related]

    selected = []
    used = 0
    for e in ordered:
        tok = estimate_tokens(bodies[e["id"]])
        if selected and used + tok > max_tokens:
            continue
        selected.append(e)
        used += tok
        if len(selected) >= max_related:
            break
    return selected


def _search_archive(root, interlocutor, terms, raw_query, query_norm,
                    scoring, use_temporal, min_score, limit=5):
    """Fallback search over archive/*.md when live entries are insufficient."""
    archive_dir = root / "archive"
    if not archive_dir.is_dir():
        return [], {}
    arch_entries = []
    arch_bodies = {}
    for path in sorted(archive_dir.glob("*.md")):
        try:
            fm, body = parse_entry(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if not body:
            continue
        eid = f"archive:{fm.get('id', path.stem)}"
        entry = {
            "id": eid,
            "type": fm.get("type", "episode"),
            "subject": fm.get("subject", ""),
            "for": fm.get("for", ""),
            "depth": "settled",
            "updated": fm.get("updated", ""),
            "event_date": fm.get("event_date", ""),
            "salience": int(fm.get("salience", 1))
            if str(fm.get("salience", "1")).isdigit() else 1,
            "status": "active",
            "keywords": fm.get("keywords", []) if isinstance(fm.get("keywords"), list) else [],
            "related": [],
        }
        if not eligible(entry, interlocutor, terms, query_norm):
            continue
        arch_entries.append(entry)
        arch_bodies[eid] = body

    if not arch_entries:
        return [], {}

    score_map = {}
    if terms:
        for e in arch_entries:
            hits = _term_hits(e, arch_bodies[e["id"]], terms)
            if hits > 0:
                score_map[e["id"]] = score_map.get(e["id"], 0.0) + hits * 3.0
    if raw_query:
        if scoring == "legacy":
            qmap = _score_by_query_legacy(
                arch_entries, arch_bodies, query_norm, _query_grams(raw_query))
        else:
            qmap, _ = _score_by_query_bm25(
                arch_entries, arch_bodies, raw_query, query_norm,
                use_prf=False, use_temporal=use_temporal)
        for eid, sc in qmap.items():
            score_map[eid] = score_map.get(eid, 0.0) + sc

    ranked = [
        (score_map[e["id"]], e) for e in arch_entries
        if score_map.get(e["id"], 0.0) >= max(min_score, 0.5)
    ]
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [e for _, e in ranked[:limit]], arch_bodies


def _select_fatrag_packs(fatrag_dirs, terms, query_norm, query_grams,
                         match_mode, max_cls, limit):
    """Read matched static knowledge pack bodies from fatrag receptacles."""
    if not fatrag_dirs or limit <= 0 or (not terms and not query_norm):
        return []
    max_rank = CLASSIFICATION_RANK[max_cls] if max_cls else None
    selected = []
    seen_files = set()

    for raw_dir in fatrag_dirs:
        root = Path(raw_dir).resolve()
        index_path = root / "index.json"
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            packs = data["packs"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"cannot read fatrag index {index_path}: {e}")

        for p in packs:
            if not isinstance(p, dict) or not isinstance(p.get("file"), str):
                continue
            cls = p.get("classification") or "public"
            rank = CLASSIFICATION_RANK.get(cls)
            if max_rank is not None and (rank is None or rank > max_rank):
                continue
            title = normalize(str(p.get("title", "")))
            kws = [normalize(str(k)) for k in (p.get("keywords") or [])]

            score = 0.0
            if terms:
                hits = sum(
                    1 for t in terms
                    if t in title or any(t in kw for kw in kws))
                if match_mode == "all" and hits < len(terms):
                    continue
                score += hits * 3.0
            if query_norm:
                kw_hits = sum(1 for kw in kws if kw and kw in query_norm)
                title_overlap = len(query_grams & _query_grams(title))
                if kw_hits > 0:
                    score += kw_hits * 3.0
                if title_overlap >= 2:
                    score += float(title_overlap)
            if score <= 0:
                continue

            pack_path = (root / p["file"]).resolve()
            if not pack_path.is_relative_to(root) or not pack_path.is_file():
                continue
            if pack_path in seen_files:
                continue
            seen_files.add(pack_path)
            _, body = parse_entry(pack_path.read_text(encoding="utf-8"))
            if body:
                selected.append((score, len(selected), body))

    selected.sort(key=lambda item: (-item[0], item[1]))
    return [body for _, _, body in selected[:limit]]


def main():
    parser = argparse.ArgumentParser(
        description="Build the injection text for a conversation (SPEC.md).")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--with", dest="interlocutor", default=None,
                        help="Current interlocutor subject id (multi.md)")
    parser.add_argument("--today", default=None,
                        help="Reference date YYYY-MM-DD")
    parser.add_argument("--match", choices=("any", "all"), default="any",
                        help="Keyword matching mode (default: any)")
    parser.add_argument("--query", default=None,
                        help="Full natural-language utterance for matching")
    parser.add_argument("--profile", choices=("roleplay", "agent"),
                        default="roleplay",
                        help="Retrieval profile: roleplay (default) or agent")
    parser.add_argument("--scoring", choices=("bm25", "legacy"), default=None,
                        help="Query scoring algorithm (override profile)")
    parser.add_argument("--depth-mode", choices=("soft", "hard"), default=None,
                        help="Depth ranking mode: soft penalty or hard priority")
    parser.add_argument("--prf", dest="prf", action="store_true", default=None,
                        help="Enable deterministic 2-stage PRF expansion")
    parser.add_argument("--no-prf", dest="prf", action="store_false",
                        help="Disable 2-stage PRF expansion")
    parser.add_argument("--temporal-boost", dest="temporal_boost",
                        action="store_true", default=None,
                        help="Enable temporal query boost & chronological sort")
    parser.add_argument("--no-temporal-boost", dest="temporal_boost",
                        action="store_false",
                        help="Disable temporal boost")
    parser.add_argument("--archive-fallback", dest="archive_fallback",
                        action="store_true", default=None,
                        help="Search archive/ when live hits are insufficient")
    parser.add_argument("--no-archive-fallback", dest="archive_fallback",
                        action="store_false",
                        help="Disable archive/ fallback")
    parser.add_argument("--hops", type=int, choices=(1, 2), default=None,
                        help="Related-graph expansion depth (1 or 2)")
    parser.add_argument("--min-score", type=float, default=None,
                        help="Minimum relevance score cutoff")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Token budget for related entries (0 = count cap)")
    parser.add_argument("--max-related", type=int, default=None,
                        help="Maximum number of related entries to inject")
    parser.add_argument("--passage-packing", dest="passage_packing",
                        action="store_true", default=None,
                        help="Distill long entries to top passages under token budget")
    parser.add_argument("--no-passage-packing", dest="passage_packing",
                        action="store_false",
                        help="Disable focused passage packing (inject full bodies)")
    parser.add_argument("--submodular", dest="submodular",
                        action="store_true", default=None,
                        help="Enable residual-query submodular reranking")
    parser.add_argument("--no-submodular", dest="submodular",
                        action="store_false",
                        help="Disable submodular reranking")
    parser.add_argument("--fatrag", action="append", default=[],
                        help="Path to a fatrag static knowledge receptacle")
    parser.add_argument("--max-classification",
                        choices=("public", "internal", "confidential"),
                        default=None,
                        help="Max fatrag pack classification level")
    parser.add_argument("--fatrag-max", type=int, default=3,
                        help="Max fatrag packs to inject (default: 3)")
    parser.add_argument("keywords", nargs="*", help="Conversation keywords")
    args = parser.parse_args()

    cfg = dict(PROFILE_DEFAULTS[args.profile])
    for key in ("scoring", "depth_mode", "prf", "temporal_boost",
                "archive_fallback", "hops", "min_score", "max_tokens",
                "max_related", "passage_packing", "submodular"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    today = date.today()
    if args.today:
        try:
            today = date.fromisoformat(args.today)
        except ValueError:
            print("error: --today needs YYYY-MM-DD", file=sys.stderr)
            return 2

    root = Path(args.repo)
    interlocutor = args.interlocutor
    terms = [normalize(k) for k in args.keywords]
    terms = [t for t in terms if t]
    raw_query = args.query or ""
    query_norm = normalize(raw_query) if raw_query else ""
    query_grams = _query_grams(raw_query) if raw_query else set()

    index_path = root / "index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        meta = {e["id"]: e for e in index["entries"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"error: cannot read {index_path}: {e}", file=sys.stderr)
        return 2

    bodies = {}
    for eid, e in meta.items():
        path = root / e["file"]
        try:
            _, body = parse_entry(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        bodies[eid] = body

    ordered = list(meta.values())  # index.json order: salience desc
    live = [e for e in ordered
            if e.get("status", "active") == "active"
            and not expired(e, today)
            and eligible(e, interlocutor, terms, query_norm)
            and bodies.get(e["id"])]
    live_by_id = {e["id"]: e for e in live}
    order_pos = {e["id"]: idx for idx, e in enumerate(live)}

    core = [e for e in live if e.get("depth") == "core"][:MAX_CORE]
    core_ids = {e["id"] for e in core}

    intentions = [
        e for e in live
        if e["type"] == "intention" and e["status"] == "active"
        and e["id"] not in core_ids
    ][:MAX_INTENTIONS]
    intention_ids = {e["id"] for e in intentions}

    pinned = [
        e for e in live
        if e.get("pin") and e["type"] != "intention"
        and e["id"] not in core_ids
    ][:MAX_PINNED]
    pinned_ids = {e["id"] for e in pinned}

    excluded = core_ids | intention_ids | pinned_ids
    related = []
    temporal_signals = None
    render_bodies = dict(bodies)
    if terms or query_norm:
        pool = [e for e in live if e["id"] not in excluded]
        score_map = {}
        bm25_details = None
        if terms:
            for e in pool:
                hits = _term_hits(e, bodies[e["id"]], terms)
                if args.match == "all" and hits < len(terms):
                    continue
                if hits > 0:
                    score_map[e["id"]] = score_map.get(e["id"], 0.0) + hits * 3.0
        if query_norm:
            if cfg["scoring"] == "legacy":
                qmap = _score_by_query_legacy(pool, bodies, query_norm, query_grams)
            else:
                qmap, temporal_signals, bm25_details = _score_by_query_bm25_detailed(
                    pool, bodies, raw_query, query_norm,
                    use_prf=cfg["prf"], use_temporal=cfg["temporal_boost"],
                    use_fuzzy=cfg["fuzzy_recovery"],
                    use_speaker_align=cfg["speaker_align"],
                    use_ppr=cfg["ppr"])
            for eid, qscore in qmap.items():
                score_map[eid] = score_map.get(eid, 0.0) + qscore

        scored = []
        for e in pool:
            raw_sc = score_map.get(e["id"], 0.0)
            if raw_sc <= 0.0 or raw_sc < cfg["min_score"]:
                continue
            eff_sc = raw_sc
            if cfg["depth_mode"] == "soft" and e.get("depth") == "settled":
                eff_sc *= cfg["settled_factor"]
            scored.append((eff_sc, e))

        if cfg["depth_mode"] == "hard":
            scored.sort(key=lambda pair: (
                DEPTH_RANK.get(pair[1].get("depth", "surface"), 0),
                -pair[0],
                order_pos[pair[1]["id"]],
            ))
        else:
            scored.sort(key=lambda pair: (
                -pair[0],
                DEPTH_RANK.get(pair[1].get("depth", "surface"), 0),
                order_pos[pair[1]["id"]],
            ))

        if cfg["submodular"] and cfg["depth_mode"] != "hard" and bm25_details:
            direct = _submodular_rerank(scored, bm25_details, cfg["max_related"])
        else:
            direct = [e for _, e in scored]

        # Pillar 1: Rank-adaptive Pyramid Passage Packing for long entries under agent budget
        # Top-2 hits retain up to 4 passages (near-zero evidence loss), rank 3-5 retain 3,
        # and rank 6+ retain 2, bounded by per-entry token caps so ultra-long sessions
        # never monopolize the token budget.
        if (cfg["passage_packing"] and cfg["max_tokens"] > 0
                and bm25_details and bm25_details.get("passage_scores_by_entry")):
            p_by_entry = bm25_details["passage_scores_by_entry"]
            q_eff = bm25_details.get("effective_q_set")
            df_map = bm25_details.get("df") or {}
            n_docs_val = bm25_details.get("n_docs") or 1
            q_idf_map = (
                {
                    qt: math.log((n_docs_val - df_map.get(qt, 0) + 0.5)
                                 / (df_map.get(qt, 0) + 0.5) + 1.0)
                    for qt in q_eff
                }
                if q_eff else None
            )
            rank_by_id = {e["id"]: idx for idx, e in enumerate(direct)}
            budget = cfg["max_tokens"]
            role_tgt = dialogue_role_target(raw_query)
            preserve_long = role_tgt == "assistant"
            compact_asst = role_tgt == "user"
            for e in pool:
                eid = e["id"]
                if eid in p_by_entry:
                    rk = rank_by_id.get(eid, 99)
                    if rk < 2:
                        tok_cap = (
                            min(1400, max(500, budget // 2))
                            if preserve_long
                            else min(650, max(280, budget // 4))
                        )
                        max_p = 4
                    elif rk < 5:
                        max_p, tok_cap = 3, min(480, max(200, budget // 6))
                    else:
                        max_p, tok_cap = 2, min(320, max(140, budget // 10))
                    render_bodies[eid] = pack_focused_passages(
                        bodies[eid], p_by_entry[eid],
                        max_passages=max_p, min_lines_to_pack=8,
                        max_entry_tokens=tok_cap, query_tokens=q_eff,
                        idf=q_idf_map, preserve_long_turn=preserve_long,
                        compact_assistant=compact_asst)

        direct_ids = {e["id"] for e in direct}
        adj = _build_bidirectional_graph(live_by_id)
        neighbors = _expand_neighbors(
            direct[:cfg["max_related"]], adj, live_by_id,
            excluded, direct_ids, cfg["hops"], order_pos)
        related = _apply_budget_and_cap(
            direct, neighbors, render_bodies,
            cfg["max_related"], cfg["max_tokens"], cfg["neighbor_reserve"])

        # Archive fallback when live results are empty, weak, or miss most query tokens
        top_live = scored[0][0] if scored else 0.0
        low_coverage = False
        if raw_query and scored:
            q_tok_set = set(tokenize(raw_query))
            if q_tok_set:
                top_body_toks = set(tokenize(bodies[scored[0][1]["id"]]))
                low_coverage = (len(q_tok_set & top_body_toks) / len(q_tok_set)) < 0.5
        if cfg["archive_fallback"] and (top_live < 1.5 or low_coverage):
            arch_entries, arch_bodies = _search_archive(
                root, interlocutor, terms, raw_query, query_norm,
                cfg["scoring"], cfg["temporal_boost"], cfg["min_score"],
                limit=max(1, cfg["max_related"] - len(related)))
            if arch_entries:
                bodies.update(arch_bodies)
                render_bodies.update(arch_bodies)
                related = (related + arch_entries)[:cfg["max_related"]]

        # Chronological ordering for temporal queries in agent profile
        if (args.profile == "agent" and cfg["temporal_boost"]
                and temporal_signals and temporal_signals["is_temporal"]
                and len(related) > 1):
            related.sort(key=lambda e: (
                0 if e.get("event_date") else 1,
                str(e.get("event_date") or e.get("updated") or "9999-99-99"),
                e["id"],
            ))

    try:
        fatrag_bodies = _select_fatrag_packs(
            args.fatrag, terms, query_norm, query_grams,
            args.match, args.max_classification, args.fatrag_max)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    blocks = []
    if core:
        blocks.append(_fuse_core([bodies[e["id"]] for e in core]))
    blocks += fatrag_bodies
    blocks += [render_bodies[e["id"]] for e in related]
    blocks += [bodies[e["id"]] for e in pinned + intentions]
    if blocks:
        print("\n\n".join(blocks))
    return 0 if blocks else 1


if __name__ == "__main__":
    sys.exit(main())
