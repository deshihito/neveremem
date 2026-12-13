#!/usr/bin/env python3
"""Dynamic-budget experiment on the dev200 subset (harness only; engine untouched).

Fixed budgets treat the budget as a target: the packer fills 96-99% of it on
every question. This experiment treats the budget as a *ceiling* and decides a
per-question effective budget B(q) before calling the stock packer:

Method A (score-ratio stop):
  Score once with score_wavefront (ceiling 500). Let s1 be the top score.
  k = number of leading turns with score >= r * s1 (scores are sorted desc,
  so this is a prefix). B(q) = sum of index turn token costs of those k turns,
  clamped to [60, 500]. r in {0.50, 0.35, 0.25}. If s1 <= 0 then k = 0 and
  B(q) = 60 (the clamp floor).

Method B (intent caps), applied to the lowercased question text, in order:
  1. state/single-evidence -> cap 150 if STATE_RE matches:
       favourite|favorite|prefer|preference|job|occupation|career|
       works as|working as|studying|studies|major|live|lives|living|located|
       hometown|married|relationship|boyfriend|girlfriend|husband|wife|
       partner|pet|pets|dog|cat|hobby|hobbies|collect|collects|collecting|
       own|owns|owned|car|house|home|school|university|college
  2. temporal -> cap 300 if TEMPORAL_RE matches:
       when|what date|what day|what time|how long|before|after|first|last|
       ago|yesterday|tomorrow|today|tonight|recently|earlier|later|during|
       since|until|month names (full or 3-letter)|a 4-digit year 19xx/20xx
  3. otherwise -> cap 500.

Indexes are restored from the bench_checkpoint disk cache (no rebuild).
Each (config, question) row is written to its own JSON file immediately, so a
crash loses at most the in-flight question and re-runs skip finished rows.
Row fields match memsearch.eval.runner.eval_one plus method metadata, so the
stock summarize() produces TURN/MEAN/SESSION directly.

Fixed-budget dev200 baselines are NOT re-run: rows are re-aggregated from the
existing full-run checkpoint JSONs (100/250) and the official 500tok runner
JSON, filtered to the dev200 question ids (--fixed-only prints just those).

Usage:
  PYTHONPATH=.deps:src python3 scripts/bench_dynamic.py --fixed-only
  PYTHONPATH=.deps:src python3 scripts/bench_dynamic.py --workers 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".deps"))

from memsearch.engine.chrono_resonance import ChronoResonanceRetriever, _fingerprint  # noqa: E402
from memsearch.engine.packer import ensure_token_costs, pack_wavefront, retrieval_result  # noqa: E402
from memsearch.engine.wavefront import score_wavefront  # noqa: E402
from memsearch.eval.metrics import (  # noqa: E402
    TokenCounter,
    any_hit_recall,
    mean_turn_recall,
    session_all_recall,
    strict_all_recall,
)
from memsearch.eval.runner import evidence_sessions, load_benchmark, summarize  # noqa: E402

CEILING = 500
CLAMP_MIN = 60
RATIOS = (0.50, 0.35, 0.25)
CONFIGS = [f"A_r{r:.2f}" for r in RATIOS] + ["B_intent"]

STATE_RE = re.compile(
    r"\b(favou?rite|prefer|preference|job|occupation|career|works as|working as|"
    r"studying|studies|major|live|lives|living|located|hometown|married|"
    r"relationship|boyfriend|girlfriend|husband|wife|partner|pet|pets|dog|cat|"
    r"hobby|hobbies|collect|collects|collecting|own|owns|owned|car|house|home|"
    r"school|university|college)\b",
    re.I,
)
TEMPORAL_RE = re.compile(
    r"\b(when|what date|what day|what time|how long|before|after|first|last|"
    r"ago|yesterday|tomorrow|today|tonight|recently|earlier|later|during|since|"
    r"until|january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b"
    r"|\b(19|20)\d{2}\b",
    re.I,
)


def classify_intent(question: str) -> tuple[int, str]:
    if STATE_RE.search(question):
        return 150, "state"
    if TEMPORAL_RE.search(question):
        return 300, "temporal"
    return 500, "other"


def budget_for_ratio(wave, index, ratio: float) -> tuple[int, int]:
    """Return (effective budget, k) for method A."""
    if not wave.turns:
        return CLAMP_MIN, 0
    top = wave.turns[0].score
    if top <= 0:
        return CLAMP_MIN, 0
    threshold = ratio * top
    total = 0
    k = 0
    for item in wave.turns:
        if item.score < threshold:
            break
        total += index.records[item.index].token_cost
        k += 1
    return min(CEILING, max(CLAMP_MIN, total)), k


# ---------------------------------------------------------------- worker side
_WORKER: dict[str, Any] = {}


def _worker_init(data_dir: str, include_adversarial: bool, tokenizer: str, benchmark: str) -> None:
    datasets = load_benchmark(benchmark, Path(data_dir), include_adversarial=include_adversarial)
    by_id: dict[str, Any] = {}
    for rows in datasets.values():
        for ex in rows:
            by_id[ex.question.id] = ex
    _WORKER["by_id"] = by_id
    _WORKER["counter"] = TokenCounter(tokenizer=tokenizer)
    _WORKER["retriever"] = ChronoResonanceRetriever(cache_capacity=8)


def _engine_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10
        ).strip()
    except Exception:
        return "unknown"


def _cache_path(cache_dir: Path, fingerprint: bytes, backend: str, commit: str) -> Path:
    key = hashlib.sha256(
        fingerprint + b"|" + backend.encode() + b"|" + commit.encode()
    ).hexdigest()
    return cache_dir / f"index_{key}.pkl"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


def _row_from_result(ex: Any, result: Any, budget: int, extra: dict[str, Any]) -> dict[str, Any]:
    gold = ex.question.evidence_turn_ids
    retrieved = result.retrieved_turn_ids
    gold_sessions = evidence_sessions(ex)
    retrieved_sessions = list(dict.fromkeys(item.turn.session_id for item in result.retrieved))
    row = {
        "question_id": ex.question.id,
        "benchmark": ex.question.benchmark,
        "category": ex.question.category,
        "unit": result.unit,
        "strict_all_recall": strict_all_recall(gold, retrieved),
        "mean_turn_recall": mean_turn_recall(gold, retrieved),
        "any_hit_recall": any_hit_recall(gold, retrieved),
        "session_all_recall": session_all_recall(gold_sessions, retrieved_sessions),
        "gold_turn_ids": sorted(set(gold)),
        "retrieved_turn_ids": sorted(retrieved),
        "retrieved_unit_ids": list(dict.fromkeys(item.unit_id for item in result.retrieved)),
        "retrieved_session_ids": retrieved_sessions,
        "gold_session_ids": gold_sessions,
        "gold_turns": len(set(gold)),
        "retrieved_turns": len(retrieved),
        "used_tokens": result.used_tokens,
        "budget_tokens": budget,
        "is_abstention": ex.question.is_abstention,
        "haystack_session_count": len(ex.conversation.sessions),
        "haystack_turn_count": sum(len(s.turns) for s in ex.conversation.sessions),
    }
    row.update(extra)
    return row


def _run_bucket(payload: dict[str, Any]) -> dict[str, Any]:
    by_id: dict[str, Any] = _WORKER["by_id"]
    retriever: ChronoResonanceRetriever = _WORKER["retriever"]
    counter: TokenCounter = _WORKER["counter"]
    backend = counter.backend
    out_root = Path(payload["out_root"])
    cache_dir = Path(payload["cache_dir"]) if payload["cache_dir"] else None
    commit = payload["commit"]
    todo: dict[str, set[str]] = {c: set(v) for c, v in payload["todo"].items()}

    conv_order: list[str] = []
    conv_questions: dict[str, list[str]] = {}
    seen_q: set[str] = set()
    for cfg_ids in todo.values():
        for qid in cfg_ids:
            if qid in seen_q:
                continue
            seen_q.add(qid)
            cid = by_id[qid].conversation.id
            if cid not in conv_questions:
                conv_questions[cid] = []
                conv_order.append(cid)
            conv_questions[cid].append(qid)

    done = 0
    for cid in conv_order:
        qids = conv_questions[cid]
        conversation = by_id[qids[0]].conversation
        fingerprint = _fingerprint(conversation)
        if cache_dir is not None:
            cpath = _cache_path(cache_dir, fingerprint, backend, commit)
            if cpath.exists():
                try:
                    with cpath.open("rb") as fh:
                        index = pickle.load(fh)
                    key = (conversation.id, fingerprint, backend)
                    retriever.cache._cache[key] = index
                    retriever.cache._cache.move_to_end(key)
                    while len(retriever.cache._cache) > retriever.cache.capacity:
                        retriever.cache._cache.popitem(last=False)
                except Exception:
                    pass
        index = retriever.cache.get(conversation, backend)
        ensure_token_costs(index, counter)
        for qid in qids:
            ex = by_id[qid]
            started = time.perf_counter()
            wave = score_wavefront(
                index, ex.question.question, query_time=ex.question.metadata.get("question_date")
            )
            wave_ms = (time.perf_counter() - started) * 1000.0
            plans: list[tuple[str, int, dict[str, Any]]] = []
            for ratio, cfg in zip(RATIOS, CONFIGS[: len(RATIOS)]):
                if qid not in todo.get(cfg, set()):
                    continue
                budget, k = budget_for_ratio(wave, index, ratio)
                plans.append((cfg, budget, {"method": "A", "ratio": ratio, "k_turns": k}))
            if qid in todo.get("B_intent", set()):
                cap, cls = classify_intent(ex.question.question)
                plans.append(("B_intent", cap, {"method": "B", "intent_class": cls}))
            for cfg, budget, extra in plans:
                p0 = time.perf_counter()
                packed = pack_wavefront(
                    index, wave, budget, counter, query=ex.question.question,
                    include_state_card=False,
                )
                result = retrieval_result(conversation, index, packed, budget, "chrono")
                extra = dict(extra)
                extra["effective_budget"] = budget
                extra["wave_ms"] = round(wave_ms, 2)
                extra["elapsed_ms"] = (time.perf_counter() - p0) * 1000.0
                row = _row_from_result(ex, result, budget, extra)
                out_dir = out_root / cfg
                out_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(out_dir / f"q_{qid}.json", row)
                done += 1
    return {"done": done}


# ---------------------------------------------------------------- fixed side
def fixed_dev200_rows(root: Path, subset: dict[str, list[str]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Re-aggregate fixed-budget rows for dev200 ids from existing result files."""
    official = sorted((root / "results").glob("chrono_all_turn_500tok_*.json"))
    sources: dict[int, Path] = {
        100: root / "results" / "checkpoints" / "ckpt_locomo_100tok.json",
        250: root / "results" / "checkpoints" / "ckpt_locomo_250tok.json",
    }
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for budget in (100, 250, 500):
        per_bench: dict[str, list[dict[str, Any]]] = {}
        for bench in ("locomo", "longmemeval_s"):
            if budget == 500:
                path = official[-1]
            else:
                path = root / "results" / "checkpoints" / f"ckpt_{bench}_{budget}tok.json"
            data = json.loads(path.read_text())
            rows = data["benchmarks"][bench]["rows"]
            wanted = set(subset[bench])
            per_bench[bench] = [r for r in rows if r["question_id"] in wanted]
        out[f"fixed_{budget}"] = per_bench
    return out


def compact_summary(rows: list[dict[str, Any]], bench: str) -> dict[str, Any]:
    s = summarize(rows, bench)
    used = [r["used_tokens"] for r in rows]
    eff = [r.get("effective_budget", r["budget_tokens"]) for r in rows]
    return {
        "n": s["n"],
        "turn": s["overall"]["strict_all_recall"]["mean"],
        "mean": s["overall"]["mean_turn_recall"]["mean"],
        "session": s["overall"]["session_all_recall"]["mean"],
        "mean_used_tokens": sum(used) / len(used) if used else 0.0,
        "max_used_tokens": max(used) if used else 0,
        "mean_effective_budget": sum(eff) / len(eff) if eff else 0.0,
        "categories": {
            cat: {
                "n": c["n"],
                "turn": c["strict_all_recall"]["mean"],
                "mean_used_tokens": c["mean_used_tokens"],
            }
            for cat, c in s["categories"].items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="all", choices=["all", "locomo", "longmemeval_s"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--tokenizer", default="o200k")
    parser.add_argument("--include-adversarial", action="store_true", default=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--subset-file", type=Path, default=ROOT / "subsets" / "dev200.json")
    parser.add_argument("--out-root", type=Path, default=ROOT / "results" / "dynamic")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "results" / "index-cache")
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args(argv)

    subset = json.loads(args.subset_file.read_text())
    benches = ["locomo", "longmemeval_s"] if args.benchmark == "all" else [args.benchmark]

    fixed = fixed_dev200_rows(ROOT, subset)
    report: dict[str, Any] = {"fixed": {}, "dynamic": {}}
    for name, per_bench in fixed.items():
        report["fixed"][name] = {
            b: compact_summary(per_bench[b], b) for b in benches if per_bench.get(b)
        }
        for b in benches:
            got = len(per_bench.get(b, []))
            want = len(subset[b])
            print(f"{name} {b}: dev rows {got}/{want}")
    (args.out_root).mkdir(parents=True, exist_ok=True)
    (args.out_root / "fixed_dev200.json").write_text(json.dumps(report["fixed"], indent=1, sort_keys=True))
    if args.fixed_only:
        print(json.dumps(report["fixed"], indent=1, sort_keys=True))
        return 0

    # pending per config
    todo_by_bench: dict[str, dict[str, list[str]]] = {}
    for bench in benches:
        todo: dict[str, list[str]] = {}
        for cfg in CONFIGS:
            out_dir = args.out_root / bench / cfg
            existing = {p.name[2:-5] for p in out_dir.glob("q_*.json")} if out_dir.exists() else set()
            todo[cfg] = [q for q in subset[bench] if q not in existing]
        todo_by_bench[bench] = todo
        print(f"{bench}: pending " + ", ".join(f"{c}={len(v)}" for c, v in todo.items()))

    for bench in benches:
        todo = todo_by_bench[bench]
        if not any(todo.values()):
            continue
        datasets = load_benchmark(bench, args.data_dir, include_adversarial=True)
        by_id = {ex.question.id: ex for ex in datasets[bench]}
        conv_qids: dict[str, list[str]] = {}
        all_q = sorted({q for ids in todo.values() for q in ids})
        for qid in all_q:
            conv_qids.setdefault(by_id[qid].conversation.id, []).append(qid)
        buckets: list[dict[str, list[str]]] = [dict() for _ in range(max(1, args.workers))]
        loads = [0] * len(buckets)
        for _cid, qids in sorted(conv_qids.items(), key=lambda kv: -len(kv[1])):
            i = loads.index(min(loads))
            for cfg, ids in todo.items():
                sel = [q for q in qids if q in set(ids)]
                if sel:
                    buckets[i].setdefault(cfg, []).extend(sel)
            loads[i] += len(qids)
        payloads = [
            {
                "todo": bucket,
                "out_root": str(args.out_root / bench),
                "cache_dir": str(args.cache_dir),
                "commit": _engine_commit(),
            }
            for bucket in buckets
            if bucket
        ]
        started = time.time()
        if len(payloads) == 1:
            _worker_init(str(args.data_dir), True, args.tokenizer, bench)
            results = [_run_bucket(payloads[0])]
        else:
            with ProcessPoolExecutor(
                max_workers=len(payloads),
                initializer=_worker_init,
                initargs=(str(args.data_dir), True, args.tokenizer, bench),
            ) as pool:
                results = list(pool.map(_run_bucket, payloads))
        print(f"{bench}: wrote {sum(r['done'] for r in results)} rows in {time.time() - started:.1f}s")

    for bench in benches:
        for cfg in CONFIGS:
            out_dir = args.out_root / bench / cfg
            rows = []
            if out_dir.exists():
                wanted = set(subset[bench])
                for p in sorted(out_dir.glob("q_*.json")):
                    row = json.loads(p.read_text())
                    if row["question_id"] in wanted:
                        rows.append(row)
            if rows:
                report["dynamic"].setdefault(bench, {})[cfg] = compact_summary(rows, bench)
    (args.out_root / "dynamic_dev200.json").write_text(
        json.dumps(report, indent=1, sort_keys=True)
    )
    print(json.dumps(report["dynamic"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
