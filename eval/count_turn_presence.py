#!/usr/bin/env python3
"""Turn-ID presence counter for neveremem LoCoMo benches.

Reconstructs the ALL / MEAN / ANS bench metrics used by the Devin-side
harness (whose code was never committed) from raw `neveremem inject`
outputs. A gold evidence turn (dia_id, e.g. "D1:3") counts as PRESENT in a
question's injected text when ANY of three channels maps to it:

  (a) fact channel  -- an injected line matches (exactly, or by fuzzy
      stem containment, see below) a materialized atomic-fact line whose
      facts.json record lists the turn in `source_turns`.
  (b) card channel  -- same, for a line of a materialized Entity x Facet
      agg-*.md card. Card lines are regenerated deterministically from
      facts.json by replaying the generator in
      scripts/extract_atomic_facts.py, so every card line is traced to the
      constituent fact's `source_turns`.
  (c) episode channel -- token coverage: with T = content-token set of the
      gold turn's text ("Speaker: text") and O = content-token set of the
      whole injected text, the turn is present iff |T & O| / |T| >= 0.6
      (the run_500 convention; cov = 1.0 when T is empty).

Why fuzzy matching for (a)/(b): at small budgets `inject` Shannon-compresses
lines (drops stopwords / low-IDF words, stems, protects query windows), so
stored fact/card lines often appear in compressed form. A compressed line's
content stems are (near-)subset of its source line's stems, so an injected
line L maps to source line S iff containment |stems(L) & stems(S)| /
|stems(L)| >= 0.8 with >= 3 shared stems; among candidates the highest
containment (tie-break: most shared stems) wins. Exact matches are a
special case (containment 1.0).

Content tokens: NFKC + casefold, Latin words [a-z0-9_]+ of length >= 2,
EN-stopword filtered, lightweight suffix stemmer -- a faithful port of the
tokenizer in fatrag-bench's vendor_text_search.py (itself a port of
src/text_search.rs), i.e. the run_500 bench convention. CJK bigram handling
is omitted (LoCoMo is English).

Metrics (pooled over questions, micro-averaged):
  ALL  = fraction of questions whose gold turns are ALL present.
  MEAN = mean over questions of per-question gold-turn recall
         (|present gold| / |gold|).
  ANS  = mean over questions of the fraction of gold-answer tokens present
         in the injected text. Answer tokens: SQuAD-style normalization
         (lowercase, punctuation removed, articles a/an/the removed),
         whitespace split; presence = token occurs in the identically
         normalized injected token set. A question whose answer yields no
         tokens counts as 1.0.
  AvgTok / MaxTok use the run_500 token estimator
  (CJK chars count 1, other chars (n+3)//4).

Question inclusion (matches the historical n): a QA is counted iff at
least one of its evidence dia_ids (split on ';') resolves to a dataset
turn. This yields C1 282 / C2 320 / C3 89 / C4 841 / C5 446 = 1,978
questions (4cat n = 1,532) on locomo10.json. Gold = resolvable dias only.

Usage:
    python3 eval/count_turn_presence.py \
        --conversations <locomo10.json> --facts <facts.json> \
        --inject-dir <dir> [--out-json results.json] [--out-jsonl rows.jsonl]

Inject outputs are read from <inject-dir>/conv_<ci>/q<qi:04d>.txt where
<ci> is the conversation index in the dataset and <qi> the QA index
within that conversation's qa list (original order, unfiltered).
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import extract_atomic_facts as ex  # noqa: E402  (card-generator replay)

# --------------------------------------------------------------------------
# Tokenizer port (vendor_text_search.py / src/text_search.rs, Latin path)
# --------------------------------------------------------------------------

EN_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "nor", "so", "yet",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "done",
    "will", "would", "could", "should", "may", "might", "can", "must",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "about",
    "into", "through", "during", "above", "below", "between", "out", "off",
    "over", "under", "again", "further", "then", "once", "here", "there",
    "where", "why", "how", "what", "which", "who", "whom", "whose", "when",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "not", "only", "own", "same", "than", "too", "very",
    "just", "that", "this", "these", "those", "because", "as", "until",
    "while", "i", "me", "my", "mine", "myself", "you", "your", "yours",
    "he", "him", "his", "she", "her", "hers", "it", "its", "we", "us",
    "our", "they", "them", "their", "also", "really", "much", "many",
    "like", "get", "got", "go", "went", "going", "said", "say", "says",
    "told", "tell", "asked", "ask", "think", "know", "want", "make",
    "made", "see", "saw", "one", "two", "still", "even", "ever", "never",
    "already", "always", "often", "usually", "well", "back", "now",
    "before", "after", "since",
})

LATIN_WORD_RE = re.compile(r"[a-z0-9_]+")


def stem_en(word: str) -> str:
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxzho":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    if word.endswith("ly") and len(word) > 5:
        return word[:-2]
    return word


def content_stems(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).casefold()
    out = set()
    for w in LATIN_WORD_RE.findall(norm):
        if len(w) < 2 or w in EN_STOPWORDS:
            continue
        out.add(stem_en(w))
    return out


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    other = len(text) - cjk
    return max(1, cjk + (other + 3) // 4)


# --------------------------------------------------------------------------
# ANS normalization (SQuAD style)
# --------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def norm_answer_tokens(s: str) -> list[str]:
    s = str(s or "").lower().translate(_PUNCT)
    return _ARTICLES.sub(" ", s).split()


# --------------------------------------------------------------------------
# Card-line replay (mirrors write_neveremem_repos in extract_atomic_facts.py)
# --------------------------------------------------------------------------

_ORIGIN_PRIO = {
    "observation_repaired": 0,
    "reextracted_omission": 1,
    "reextracted_image": 2,
    "fidelity_gate_repair": 3,
    "reextracted_sentence": 4,
}


def replay_card_lines(conv_facts: list[dict]) -> dict[str, set[str]]:
    """Return {card_line: set(source_turns)} exactly as the generator wrote."""
    by_spk_facet: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for fobj in conv_facts:
        spk = (fobj.get("speaker") or "").strip()
        if not spk:
            continue
        for facet in ex._classify_fact_facets(fobj):
            by_spk_facet[(spk, facet)].append(fobj)

    line2dias: dict[str, set[str]] = {}
    for (spk, facet), f_list in sorted(by_spk_facet.items()):
        if len(f_list) < 2:
            continue
        ordered = sorted(
            f_list,
            key=lambda x: (int(x["session"]), _ORIGIN_PRIO.get(x.get("origin", ""), 5)),
        )
        card_lines = [f"[{spk} — {facet} timeline]"]
        kept: list[tuple[str, set[str]]] = []
        kept_stems: list[set[str]] = []
        for fobj in ordered:
            ln = ex._compact_facet_line(fobj)
            st = ex._concrete_stems(ln, {spk.lower()})
            if not st:
                continue
            if any(
                len(st & prev) / max(1, min(len(st), len(prev))) >= 0.72
                for prev in kept_stems
            ):
                continue
            kept_stems.append(st)
            kept.append((ln, set(fobj.get("source_turns") or [])))
            card_lines.append(ln)
            if len(card_lines) >= 28:
                break
        if len(card_lines) < 3:
            continue
        for ln, dias in kept:
            line2dias.setdefault(ln.strip(), set()).update(dias)
    return line2dias


# --------------------------------------------------------------------------
# Line mapping (fact + card channels)
# --------------------------------------------------------------------------

_DATE_HDR = re.compile(r"^\[\d{1,2}/\d{1,2}/\d{2,4}\]$")
_TIMELINE_HDR = re.compile(r"^\[.*timeline\]$")
_SESSION_HDR = re.compile(r"^\[Session \d+:")


class LineMapper:
    def __init__(self, fact_lines: dict[str, set[str]], card_lines: dict[str, set[str]]):
        # sources: list of (stems, dias, channel)
        self.sources: list[tuple[set[str], set[str], str]] = []
        self.exact: dict[str, tuple[set[str], str]] = {}
        for ln, dias in fact_lines.items():
            self.sources.append((content_stems(ln), dias, "fact"))
            self.exact[ln] = (dias, "fact")
        for ln, dias in card_lines.items():
            self.sources.append((content_stems(ln), dias, "card"))
            if ln not in self.exact:
                self.exact[ln] = (dias, "card")
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, (stems, _, _) in enumerate(self.sources):
            for s in stems:
                self.index[s].append(i)

    def map_text(self, text: str) -> tuple[set[str], dict[str, set[str]]]:
        """Return (present dias, {dia: {channels}}) from fact/card line matching."""
        present: set[str] = set()
        channels: dict[str, set[str]] = defaultdict(set)
        for raw in text.splitlines():
            ln = raw.strip()
            if not ln or _DATE_HDR.match(ln) or _TIMELINE_HDR.match(ln) or _SESSION_HDR.match(ln):
                continue
            if ln in self.exact:
                dias, ch = self.exact[ln]
                present |= dias
                for d in dias:
                    channels[d].add(ch)
                continue
            stems = content_stems(ln)
            if len(stems) < 3:
                continue
            cand: dict[int, int] = defaultdict(int)
            for s in stems:
                for i in self.index.get(s, ()):
                    cand[i] += 1
            best = None  # (containment, shared, dias, channel)
            for i, shared in cand.items():
                if shared < 3:
                    continue
                src_stems, dias, ch = self.sources[i]
                containment = shared / len(stems)
                if containment < 0.8:
                    continue
                key = (containment, shared)
                if best is None or key > best[0]:
                    best = (key, dias, ch)
            if best is not None:
                _, dias, ch = best
                present |= dias
                for d in dias:
                    channels[d].add(ch)
        return present, channels


# --------------------------------------------------------------------------
# Main counting
# --------------------------------------------------------------------------

CAT_NAME = {1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5"}


def load_questions(conv: dict) -> list[dict]:
    """QA list with run_500-style gold filtering (keeps original indices)."""
    convd = conv["conversation"]
    dia_text: dict[str, str] = {}
    n = 1
    while f"session_{n}" in convd:
        for t in convd[f"session_{n}"]:
            dia_text[t["dia_id"]] = f"{t['speaker']}: {t['text']}"
        n += 1
    out = []
    for qi, qa in enumerate(conv["qa"]):
        ev = []
        for e in qa.get("evidence") or []:
            ev.extend(p.strip() for p in str(e).split(";") if p.strip())
        gold = [d for d in ev if d in dia_text]
        out.append({
            "qi": qi,
            "question": qa["question"],
            "answer": qa.get("answer", ""),
            "category": qa["category"],
            "gold": gold,
            "gold_texts": {d: dia_text[d] for d in gold},
            "included": bool(gold),
        })
    return out


def aggregate(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    return {
        "n": len(rows),
        "ALL": round(sum(r["all"] for r in rows) / len(rows), 4),
        "MEAN": round(sum(r["recall"] for r in rows) / len(rows), 4),
        "ANS": round(sum(r["ans"] for r in rows) / len(rows), 4),
        "AvgTok": round(sum(r["toks"] for r in rows) / len(rows), 1),
        "MaxTok": max(r["toks"] for r in rows),
    }


def aggregate_lme(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    return {
        "n": len(rows),
        "sessALL": round(sum(r["all"] for r in rows) / len(rows), 4),
        "sessMEAN": round(sum(r["recall"] for r in rows) / len(rows), 4),
        "sessALL_run500variant": round(sum(r["all_var"] for r in rows) / len(rows), 4),
        "sessMEAN_run500variant": round(sum(r["recall_var"] for r in rows) / len(rows), 4),
        "ANS": round(sum(r["ans"] for r in rows) / len(rows), 4),
        "AvgTok": round(sum(r["toks"] for r in rows) / len(rows), 1),
        "MaxTok": max(r["toks"] for r in rows),
    }


def count_lme(args) -> int:
    """LongMemEval-S mode: gold evidence is session-level (answer_session_ids).

    A gold session counts as PRESENT when any injected line originates from
    that session, via any channel: (a)/(b) fact/card line mapping whose
    source_turns include a turn of the session, or (c) token coverage
    >= 0.6 for at least one turn of the session. This differs from LoCoMo
    (turn-level gold) by design of the dataset.
    Also reported (run500variant): run_500's rule -- coverage >= 0.6 over
    has_answer turns of the gold session only, no fact/card channels.
    Inject files: <inject-dir>/conv_<qi>/q0000.txt (one question per repo).
    """
    data = json.loads(Path(args.conversations).read_text(encoding="utf-8"))
    facts_all = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    inject_dir = Path(args.inject_dir)

    rows: list[dict] = []
    jsonl: list[dict] = []
    no_gold = 0
    missing = 0
    for qi, item in enumerate(data):
        qid = item["question_id"]
        conv_facts = facts_all[qid]
        fact_lines: dict[str, set[str]] = {}
        for f in conv_facts:
            fact_lines.setdefault(f["rendered"].strip(), set()).update(f.get("source_turns") or [])
        mapper = LineMapper(fact_lines, replay_card_lines(conv_facts))

        gold_sess = {si for si, sid in enumerate(item["haystack_session_ids"], start=1)
                     if sid in set(item["answer_session_ids"])}
        if not gold_sess:
            no_gold += 1
            continue
        path = inject_dir / f"conv_{qi}" / "q0000.txt"
        if not path.exists():
            missing += 1
            ctx = ""
        else:
            ctx = path.read_text(encoding="utf-8")
        present_dias, channels = mapper.map_text(ctx)
        present_sess = {int(d.split(":")[0][1:]) for d in present_dias}
        out_stems = content_stems(ctx)
        sess_cov: dict[int, bool] = {}
        sess_cov_var: dict[int, bool] = {}
        for si in gold_sess:
            turns = item["haystack_sessions"][si - 1]
            any_cov = False
            any_cov_var = False
            for t in turns:
                txt = f"{t['role'].capitalize()}: {t['content']}"
                ts = content_stems(txt)
                cov = len(ts & out_stems) / len(ts) if ts else 1.0
                if cov >= 0.6:
                    any_cov = True
                    if t.get("has_answer"):
                        any_cov_var = True
            sess_cov[si] = any_cov
            sess_cov_var[si] = any_cov_var
            if any_cov:
                present_sess.add(si)
        hit = gold_sess & present_sess
        recall = len(hit) / len(gold_sess)
        hit_var = {si for si in gold_sess if sess_cov_var[si]}
        recall_var = len(hit_var) / len(gold_sess)
        ans_toks = norm_answer_tokens(item.get("answer", ""))
        if ans_toks:
            inj_toks = set(norm_answer_tokens(ctx))
            ans = sum(1 for t in ans_toks if t in inj_toks) / len(ans_toks)
        else:
            ans = 1.0
        row = {
            "cat": item["question_type"],
            "all": recall == 1.0,
            "recall": recall,
            "all_var": recall_var == 1.0,
            "recall_var": recall_var,
            "ans": ans,
            "toks": estimate_tokens(ctx),
        }
        rows.append(row)
        jsonl.append({
            "question_id": qid,
            "question_idx": qi,
            "category": row["cat"],
            "question": item["question"],
            "answer": item.get("answer", ""),
            "gold_sessions": sorted(gold_sess),
            "present_sessions": sorted(hit),
            "present_sessions_run500variant": sorted(hit_var),
            "recall": recall,
            "all": row["all"],
            "ans": ans,
            "toks": row["toks"],
        })

    summary = {"overall": aggregate_lme(rows)}
    for c in sorted({r["cat"] for r in rows}):
        summary[c] = aggregate_lme([r for r in rows if r["cat"] == c])
    summary["no_gold_session_questions"] = no_gold
    summary["missing_inject_files"] = missing
    print(json.dumps(summary, indent=1))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as fh:
            for r in jsonl:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Turn-ID presence counter for neveremem LoCoMo benches")
    ap.add_argument("--conversations", required=True)
    ap.add_argument("--facts", required=True)
    ap.add_argument("--inject-dir", required=True)
    ap.add_argument("--dataset", choices=["locomo", "lme"], default="locomo",
                    help="lme: LongMemEval-S session-level gold (answer_session_ids)")
    ap.add_argument("--out-json")
    ap.add_argument("--out-jsonl")
    args = ap.parse_args()
    if args.dataset == "lme":
        return count_lme(args)

    data = json.loads(Path(args.conversations).read_text(encoding="utf-8"))
    facts_all = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    inject_dir = Path(args.inject_dir)

    rows: list[dict] = []
    jsonl: list[dict] = []
    missing = 0
    for ci, conv in enumerate(data):
        sample_id = conv["sample_id"]
        conv_facts = facts_all[sample_id]
        fact_lines: dict[str, set[str]] = {}
        for f in conv_facts:
            fact_lines.setdefault(f["rendered"].strip(), set()).update(f.get("source_turns") or [])
        card_lines = replay_card_lines(conv_facts)
        mapper = LineMapper(fact_lines, card_lines)

        for q in load_questions(conv):
            if not q["included"]:
                continue
            path = inject_dir / f"conv_{ci}" / f"q{q['qi']:04d}.txt"
            if not path.exists():
                missing += 1
                ctx = ""
            else:
                ctx = path.read_text(encoding="utf-8")
            present, channels = mapper.map_text(ctx)
            # episode channel: token coverage over the whole injection
            out_stems = content_stems(ctx)
            dia_cov: dict[str, float] = {}
            for d, txt in q["gold_texts"].items():
                t = content_stems(txt)
                cov = len(t & out_stems) / len(t) if t else 1.0
                dia_cov[d] = cov
                if cov >= 0.6:
                    present.add(d)
                    channels[d].add("episode")
            gold = q["gold"]
            hit = [d for d in gold if d in present]
            recall = len(hit) / len(gold)
            ans_toks = norm_answer_tokens(q["answer"])
            if ans_toks:
                inj_toks = set(norm_answer_tokens(ctx))
                ans = sum(1 for t in ans_toks if t in inj_toks) / len(ans_toks)
            else:
                ans = 1.0
            row = {
                "cat": CAT_NAME[q["category"]],
                "all": recall == 1.0,
                "recall": recall,
                "ans": ans,
                "toks": estimate_tokens(ctx),
            }
            rows.append(row)
            jsonl.append({
                "conv": sample_id,
                "conv_idx": ci,
                "qa_idx": q["qi"],
                "category": row["cat"],
                "question": q["question"],
                "answer": q["answer"],
                "gold": gold,
                "present": hit,
                "dia_coverage": dia_cov,
                "channels": {d: sorted(channels[d]) for d in hit},
                "recall": recall,
                "all": row["all"],
                "ans": ans,
                "toks": row["toks"],
            })

    summary = {
        "4cat": aggregate([r for r in rows if r["cat"] in ("C1", "C2", "C3", "C4")]),
        "5cat": aggregate(rows),
    }
    for c in ("C1", "C2", "C3", "C4", "C5"):
        summary[c] = aggregate([r for r in rows if r["cat"] == c])
    summary["missing_inject_files"] = missing

    print(json.dumps(summary, indent=1))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as fh:
            for r in jsonl:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
