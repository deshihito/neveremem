#!/usr/bin/env python3
"""Build the injection text for a conversation (SPEC.md: 注入).

Usage: python3 scripts/inject.py <memory-repo> [--with <subject-id>]
           [--today YYYY-MM-DD] [--match any|all] [--query "<utterance>"]
           [--fatrag <receptacle-dir>] [--max-classification <level>]
           [--fatrag-max N] [keyword...]

Selection is deterministic:
- Explicit keywords hit when their normalized form (NFKC + casefold) is a
  substring of the entry body or its named subject/relationship parties.
- --query accepts a full natural-language utterance (no whitespace tokenization
  needed) and scores entries with IDF-weighted character 2-grams plus subject
  mention detection.
- --fatrag attaches one or more fatrag static knowledge receptacles (fatrag.md)
  and injects matched pack bodies (frontmatter stripped, classification-checked)
  between the core layer and dynamic memory entries.

Output groups, in order (SPEC.md + fatrag.md):
1. core-depth entries, always included and fused into a single paragraph;
2. fatrag static knowledge packs (if --fatrag is provided, cap --fatrag-max);
3. keyword/query-matched entries (+ 1-hop `related` neighbors; surface before
   settled at the cap of 10);
4. pinned entries and active intentions, always included (cap 5 each).
Output is entry/pack bodies only - no frontmatter, no labels, no headings.
Entries whose status != active or whose ttl_days has passed since
`updated` are never injected. Archived entries are never injected.

Exit codes: 0 = something injected, 1 = nothing selected,
2 = usage error or index unreadable.
Standard library only.
"""
import argparse
import json
import math
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

MAX_RELATED = 10
MAX_INTENTIONS = 5
MAX_PINNED = 5
MAX_CORE = 10
DEPTH_RANK = {"surface": 0, "settled": 1, "core": 2}
CJK_END_PUNCT = ("。", "！", "？", "」", "』", "）", "、")
CLASSIFICATION_RANK = {"public": 0, "internal": 1, "confidential": 2}
PUNCT_RE = re.compile(r"[\s。、．，,.!！?？「」『』（）()\[\]\-—・:/]+")
STOP_BIGRAMS = {
    "です", "ます", "して", "した", "いる", "ある", "こと", "もの", "ので",
    "から", "けど", "って", "ない", "よう", "ため", "それ", "これ", "あれ",
    "ここ", "そこ", "でも", "また", "その", "この", "あの", "する", "なる",
}


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _query_grams(text):
    norm = normalize(text)
    compact = PUNCT_RE.sub("", norm)
    grams = set()
    for i in range(max(0, len(compact) - 1)):
        g = compact[i:i + 2]
        if g not in STOP_BIGRAMS:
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
    # About someone else: only when a keyword/query names them (mention trigger).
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
    return sum(1 for t in terms if t in norm_body or t in subj_tokens)


CONTENT_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u30a0-\u30ffA-Za-z0-9]")


def _has_content_gram(grams):
    return any(CONTENT_CHAR_RE.search(g) for g in grams)


def _score_by_query(entries, bodies, query_norm, query_grams):
    """Score entries against a full utterance using IDF-weighted 2-grams."""
    doc_grams = {e["id"]: _query_grams(bodies[e["id"]]) for e in entries}
    df = {}
    for grams in doc_grams.values():
        for g in grams:
            df[g] = df.get(g, 0) + 1
    n_docs = max(1, len(entries))
    scored = []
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
        scored.append((idf_sum, e))
    return scored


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
    query_norm = normalize(args.query) if args.query else ""
    query_grams = _query_grams(args.query) if args.query else set()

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
    if terms or query_norm:
        pool = [e for e in live if e["id"] not in excluded]
        score_map = {}
        if terms:
            for e in pool:
                hits = _term_hits(e, bodies[e["id"]], terms)
                if args.match == "all" and hits < len(terms):
                    continue
                if hits > 0:
                    score_map[e["id"]] = score_map.get(e["id"], 0.0) + hits * 3.0
        if query_norm:
            for qscore, e in _score_by_query(pool, bodies, query_norm, query_grams):
                score_map[e["id"]] = score_map.get(e["id"], 0.0) + qscore

        scored = [(score_map[e["id"]], e) for e in pool if e["id"] in score_map]
        scored.sort(key=lambda pair: (
            DEPTH_RANK.get(pair[1].get("depth", "surface"), 0),
            -pair[0],
            order_pos[pair[1]["id"]],
        ))
        direct = [e for _, e in scored]
        direct_ids = {e["id"] for e in direct}

        # 1-hop related expansion for remaining slots under MAX_RELATED.
        neighbors = []
        seen_neighbors = set()
        for e in direct[:MAX_RELATED]:
            for rid in e.get("related", []) or []:
                if (rid in live_by_id and rid not in excluded
                        and rid not in direct_ids and rid not in seen_neighbors):
                    seen_neighbors.add(rid)
                    neighbors.append(live_by_id[rid])
        neighbors.sort(key=lambda e: (
            DEPTH_RANK.get(e.get("depth", "surface"), 0),
            order_pos[e["id"]],
        ))
        related = (direct + neighbors)[:MAX_RELATED]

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
    blocks += [bodies[e["id"]] for e in related + pinned + intentions]
    if blocks:
        print("\n\n".join(blocks))
    return 0 if blocks else 1


if __name__ == "__main__":
    sys.exit(main())
