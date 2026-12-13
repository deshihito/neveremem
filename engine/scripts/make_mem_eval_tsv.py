#!/usr/bin/env python3
"""Generate eval TSVs for the Rust MemoryIndex bench (examples/mem_retrieval_bench.rs).

Uses the same loaders and evidence-session definition as the Python engine
(memsearch.eval.datasets + memsearch.eval.runner.evidence_sessions):
LoCoMo categories 1-5 included, LongMemEval-S cleaned. Turn text is the bare body (no speaker prefix, matching the
Babelea SPEC section 13.3 eval TSVs); the day column is days since the Unix epoch from the
session timestamp (19500 when unparseable).

Usage:
    python3 engine/scripts/make_mem_eval_tsv.py <data_dir> <out_dir>
    # data_dir must contain locomo10.json and longmemeval_s_cleaned.json
    # (see engine/scripts/download_datasets.py)
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memsearch.engine.temporal import parse_timestamp
from memsearch.eval.datasets import load_locomo, load_longmemeval


def evidence_sessions(example) -> list[str]:
    # Same definition as memsearch.eval.runner.evidence_sessions (inlined to
    # avoid importing the runner's retriever dependencies).
    native = example.question.metadata.get("answer_session_ids")
    if native:
        return sorted(set(native))
    gold = set(example.question.evidence_turn_ids)
    return sorted(
        {turn.session_id for turn in example.conversation.iter_turns() if turn.id in gold}
    )

EPOCH = date(1970, 1, 1)


def day_of(timestamp: str | None) -> int:
    parsed = parse_timestamp(timestamp)
    if parsed is None:
        return 19500
    return (parsed.date() - EPOCH).days


def clean(text: str) -> str:
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    locomo = load_locomo(data_dir / "locomo10.json", include_adversarial=True)
    seen_convs: set[str] = set()
    with open(out_dir / "locomo_eval.tsv", "w") as f:
        for ex in locomo:
            conv = ex.conversation
            if conv.id not in seen_convs:
                seen_convs.add(conv.id)
                f.write("CONV\n")
                for turn in conv.iter_turns():
                    f.write(
                        f"TURN\t{turn.session_id}\t{turn.id}\t{day_of(turn.timestamp)}\t"
                        f"{clean(turn.text)}\n"
                    )
            q = ex.question
            f.write(
                f"QA\t{q.raw_category}\t{','.join(q.evidence_turn_ids)}\t"
                f"{','.join(evidence_sessions(ex))}\t{clean(q.question)}\n"
            )

    lme = load_longmemeval(data_dir / "longmemeval_s_cleaned.json")
    with open(out_dir / "lme_eval.tsv", "w") as f:
        for i, ex in enumerate(lme):
            q = ex.question
            f.write(
                f"INST\t{i}\t{q.raw_category}\t{day_of(q.metadata.get('question_date'))}\t"
                f"{','.join(evidence_sessions(ex))}\t{clean(q.question)}\n"
            )
            for turn in ex.conversation.iter_turns():
                f.write(
                    f"TURN\t{turn.session_id}\t{turn.id}\t{day_of(turn.timestamp)}\t"
                    f"{clean(turn.text)}\n"
                )
            f.write(f"END\t{','.join(q.evidence_turn_ids)}\n")

    print(f"locomo questions={len(locomo)} convs={len(seen_convs)} lme instances={len(lme)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
