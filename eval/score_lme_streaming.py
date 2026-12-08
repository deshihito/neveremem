#!/usr/bin/env python3
"""Memory-bounded LongMemEval-S scoring with the PR #24 counter logic.

eval/count_turn_presence.py --dataset lme loads the combined facts.json
in one json.load; the local LME facts file is ~1 GB (~1.9M facts), which
does not fit this VM's RAM. The per-item fact files
(neveremem-bench-local/lme/items/facts_<qi:04d>.json, one question_id key
each) carry the same records, so this driver scores one item at a time
with the counter's own LineMapper / replay_card_lines / aggregate_lme,
keeping peak memory at one item's fact set. Definitions are unchanged:
a gold session is present iff any injected line maps to it via the
fact/card channels or some turn of the session reaches coverage >= 0.6
(episode channel); the run500 variant uses has_answer turns only.

Usage:
    python3 eval/score_lme_streaming.py \
        --conversations <lme_converted.json> \
        --facts-dir <dir with facts_%04d.json> \
        --inject-dir <dir> [--out-json results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_turn_presence as ctp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conversations", required=True)
    ap.add_argument("--facts-dir", required=True)
    ap.add_argument("--facts-pattern", default="facts_{qi:04d}.json",
                    help="per-item facts filename pattern (e.g. '{qi}.json')")
    ap.add_argument("--inject-dir", required=True)
    ap.add_argument("--out-json")
    args = ap.parse_args()

    data = json.loads(Path(args.conversations).read_text(encoding="utf-8"))
    facts_dir = Path(args.facts_dir)
    inject_dir = Path(args.inject_dir)

    rows: list[dict] = []
    no_gold = 0
    missing = 0
    for qi, item in enumerate(data):
        qid = item["question_id"]
        facts_path = facts_dir / args.facts_pattern.format(qi=qi)
        facts_all = json.loads(facts_path.read_text(encoding="utf-8"))
        conv_facts = facts_all[qid]
        fact_lines: dict[str, set[str]] = {}
        for f in conv_facts:
            st = f.get("source_turns") or []
            if isinstance(st, str):
                try:
                    st = json.loads(st.replace("'", '"'))
                except Exception:
                    st = []
            fact_lines.setdefault(f["rendered"].strip(), set()).update(st)
        mapper = ctp.LineMapper(fact_lines, ctp.replay_card_lines(conv_facts))
        del facts_all, conv_facts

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
        present_dias, _channels = mapper.map_text(ctx)
        present_sess = set()
        for d in present_dias:
            try:
                present_sess.add(int(str(d).split(":")[0].lstrip("Dd")))
            except ValueError:
                continue
        out_stems = ctp.content_stems(ctx)
        sess_cov: dict[int, bool] = {}
        sess_cov_var: dict[int, bool] = {}
        for si in gold_sess:
            turns = item["haystack_sessions"][si - 1]
            any_cov = False
            any_cov_var = False
            for t in turns:
                txt = f"{t['role'].capitalize()}: {t['content']}"
                ts = ctp.content_stems(txt)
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
        ans_toks = ctp.norm_answer_tokens(item.get("answer", ""))
        if ans_toks:
            inj_toks = set(ctp.norm_answer_tokens(ctx))
            ans = sum(1 for t in ans_toks if t in inj_toks) / len(ans_toks)
        else:
            ans = 1.0
        rows.append({
            "cat": item["question_type"],
            "all": recall == 1.0,
            "recall": recall,
            "all_var": recall_var == 1.0,
            "recall_var": recall_var,
            "ans": ans,
            "toks": ctp.estimate_tokens(ctx),
        })
        del mapper

    summary = {"overall": ctp.aggregate_lme(rows)}
    for c in sorted({r["cat"] for r in rows}):
        summary[c] = ctp.aggregate_lme([r for r in rows if r["cat"] == c])
    summary["no_gold_session_questions"] = no_gold
    summary["missing_inject_files"] = missing
    print(json.dumps(summary, indent=1))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
