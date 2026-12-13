#!/usr/bin/env python3
"""Checkpointed, question-level benchmark runner (wrapper; engine untouched).

Why this exists: the stock runner only writes results at the very end and
rebuilds every conversation index in every process. This wrapper:

- processes questions independently and writes one JSON file per question
  the moment it finishes (a crash loses at most the in-flight question);
- on re-run, skips questions whose file already exists (resume);
- pre-builds each conversation index separately from query answering and
  records stage timings (index build vs query+pack) per conversation;
- optionally caches built indexes on disk, keyed by the engine's own
  conversation fingerprint + engine git commit + tokenizer backend, and
  restores them into the retriever's index cache. Retrieval behavior is
  unchanged: the same engine functions run on an index object that is
  either freshly built or restored byte-for-byte from pickle;
- can generate and consume a fixed-seed, category-stratified dev subset.

Row format is identical to memsearch.eval.runner.eval_one, so summaries
are produced by the stock runner's summarize()/print_table().

Usage:
  PYTHONPATH=.deps:src python3 scripts/bench_checkpoint.py \
      --benchmark locomo --budget 250 --workers 2 --include-adversarial
  ... --subset-file subsets/dev200.json        # dev subset only
  ... --aggregate-only                          # rebuild summary from files
  ... --verify-vs results/chrono_all_turn_500tok_<stamp>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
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
from memsearch.eval.metrics import (  # noqa: E402
    TokenCounter,
    any_hit_recall,
    mean_turn_recall,
    session_all_recall,
    strict_all_recall,
)
from memsearch.eval.runner import evidence_sessions, load_benchmark, print_table, summarize  # noqa: E402

# ---------------------------------------------------------------- worker side
_WORKER: dict[str, Any] = {}


def _worker_init(data_dir: str, include_adversarial: bool, tokenizer: str, benchmark: str = "all") -> None:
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


def _eval_question(ex: Any, budget: int) -> dict[str, Any]:
    """Same row computation as memsearch.eval.runner.eval_one."""
    retriever: ChronoResonanceRetriever = _WORKER["retriever"]
    counter: TokenCounter = _WORKER["counter"]
    started = time.perf_counter()
    result = retriever.retrieve(ex.conversation, ex.question, budget, counter)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    gold = ex.question.evidence_turn_ids
    retrieved = result.retrieved_turn_ids
    gold_sessions = evidence_sessions(ex)
    retrieved_sessions = list(dict.fromkeys(item.turn.session_id for item in result.retrieved))
    return {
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
        "budget_tokens": result.budget_tokens,
        "is_abstention": ex.question.is_abstention,
        "elapsed_ms": elapsed_ms,
        "haystack_session_count": len(ex.conversation.sessions),
        "haystack_turn_count": sum(len(s.turns) for s in ex.conversation.sessions),
    }


def _run_bucket(payload: dict[str, Any]) -> dict[str, Any]:
    """Process all pending questions for a set of conversations, in order."""
    by_id: dict[str, Any] = _WORKER["by_id"]
    retriever: ChronoResonanceRetriever = _WORKER["retriever"]
    counter: TokenCounter = _WORKER["counter"]
    backend = counter.backend
    out_dir = Path(payload["out_dir"])
    cache_dir = Path(payload["cache_dir"]) if payload["cache_dir"] else None
    commit = payload["commit"]
    budget = payload["budget"]
    done = 0
    timings: list[dict[str, Any]] = []

    # group the bucket's question ids by conversation, preserving order
    conv_order: list[str] = []
    conv_questions: dict[str, list[str]] = {}
    for qid in payload["question_ids"]:
        ex = by_id[qid]
        cid = ex.conversation.id
        if cid not in conv_questions:
            conv_questions[cid] = []
            conv_order.append(cid)
        conv_questions[cid].append(qid)

    for cid in conv_order:
        qids = conv_questions[cid]
        conversation = by_id[qids[0]].conversation
        fingerprint = _fingerprint(conversation)
        # --- stage 1: index (restore from disk cache if present) ---
        t0 = time.perf_counter()
        source = "built"
        if cache_dir is not None:
            cpath = _cache_path(cache_dir, fingerprint, backend, commit)
            if cpath.exists():
                try:
                    with cpath.open("rb") as fh:
                        index = pickle.load(fh)
                    key = (conversation.id, fingerprint, backend)
                    retriever.cache._cache[key] = index
                    retriever.cache._cache.move_to_end(key)
                    # manual insertion bypasses the cache's own eviction;
                    # enforce the capacity here or restored indexes pile up
                    while len(retriever.cache._cache) > retriever.cache.capacity:
                        retriever.cache._cache.popitem(last=False)
                    source = "disk"
                except Exception:
                    source = "built"
        index = retriever.cache.get(conversation, backend)
        index_sec = time.perf_counter() - t0
        # --- stage 2: questions ---
        q_started = time.perf_counter()
        for qid in qids:
            row = _eval_question(by_id[qid], budget)
            _atomic_write_json(out_dir / f"q_{qid}.json", row)
            done += 1
        query_sec = time.perf_counter() - q_started
        timings.append(
            {
                "conversation_id": cid,
                "questions": len(qids),
                "index_source": source,
                "index_sec": round(index_sec, 3),
                "query_sec": round(query_sec, 3),
            }
        )
        # --- persist index for future budgets/runs ---
        if cache_dir is not None and source == "built":
            cpath = _cache_path(cache_dir, fingerprint, backend, commit)
            if not cpath.exists():
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_suffix(".tmp")
                try:
                    with tmp.open("wb") as fh:
                        pickle.dump(index, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, cpath)
                except Exception:
                    tmp.unlink(missing_ok=True)
    return {"done": done, "timings": timings}


# ---------------------------------------------------------------- parent side
def _load_rows(out_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(out_dir.glob("q_*.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def _make_subset(datasets: dict[str, list], total: int, seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out: dict[str, list[str]] = {}
    for bench, rows in datasets.items():
        by_cat: dict[str, list[str]] = {}
        for ex in rows:
            by_cat.setdefault(ex.question.category, []).append(ex.question.id)
        n_total = len(rows)
        picked: list[str] = []
        for cat, ids in sorted(by_cat.items()):
            take = max(1, round(total * len(ids) / n_total))
            shuffled = sorted(ids)
            rng.shuffle(shuffled)
            picked.extend(shuffled[:take])
        out[bench] = sorted(picked)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=["locomo", "longmemeval_s"])
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--tokenizer", default="o200k")
    parser.add_argument("--include-adversarial", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-root", type=Path, default=ROOT / "results" / "checkpoints")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "results" / "index-cache")
    parser.add_argument("--no-index-cache", action="store_true")
    parser.add_argument("--subset-file", type=Path, default=None)
    parser.add_argument("--make-subset", type=int, default=None, help="write a stratified subset file and exit")
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--verify-vs", type=Path, default=None, help="official runner JSON to compare rows against")
    args = parser.parse_args(argv)

    if args.make_subset is not None:
        datasets = load_benchmark("all", args.data_dir, include_adversarial=args.include_adversarial)
        subset = _make_subset(datasets, args.make_subset, args.subset_seed)
        target = args.subset_file or (ROOT / "subsets" / f"dev{args.make_subset}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(subset, indent=1, sort_keys=True))
        print(f"subset written: {target} " + ", ".join(f"{k}={len(v)}" for k, v in subset.items()))
        return 0

    datasets = load_benchmark(args.benchmark, args.data_dir, include_adversarial=args.include_adversarial)
    examples = datasets[args.benchmark]

    wanted: list[str] | None = None
    tag = f"{args.benchmark}_{args.budget}tok"
    if args.subset_file is not None:
        subset = json.loads(args.subset_file.read_text())
        wanted = subset[args.benchmark]
        tag += "_dev"
    out_dir = args.out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ids = [ex.question.id for ex in examples]
    if wanted is not None:
        wanted_set = set(wanted)
        all_ids = [q for q in all_ids if q in wanted_set]
    existing = {p.name[2:-5] for p in out_dir.glob("q_*.json")}
    pending = [q for q in all_ids if q not in existing]
    print(f"{tag}: total={len(all_ids)} done={len(all_ids) - len(pending)} pending={len(pending)}")

    if pending and not args.aggregate_only:
        # partition pending questions into per-worker buckets, keeping each
        # conversation inside one bucket, balanced by question count
        by_id = {ex.question.id: ex for ex in examples}
        conv_qids: dict[str, list[str]] = {}
        for qid in pending:
            conv_qids.setdefault(by_id[qid].conversation.id, []).append(qid)
        buckets: list[list[str]] = [[] for _ in range(max(1, args.workers))]
        loads = [0] * len(buckets)
        for _cid, qids in sorted(conv_qids.items(), key=lambda kv: -len(kv[1])):
            i = loads.index(min(loads))
            buckets[i].extend(qids)
            loads[i] += len(qids)
        buckets = [b for b in buckets if b]
        payloads = [
            {
                "question_ids": bucket,
                "out_dir": str(out_dir),
                "cache_dir": None if args.no_index_cache else str(args.cache_dir),
                "commit": _engine_commit(),
                "budget": args.budget,
            }
            for bucket in buckets
        ]
        started = time.time()
        if len(payloads) == 1:
            _worker_init(str(args.data_dir), args.include_adversarial, args.tokenizer, args.benchmark)
            results = [_run_bucket(payloads[0])]
        else:
            with ProcessPoolExecutor(
                max_workers=len(payloads),
                initializer=_worker_init,
                initargs=(str(args.data_dir), args.include_adversarial, args.tokenizer, args.benchmark),
            ) as pool:
                results = list(pool.map(_run_bucket, payloads))
        timings = [t for r in results for t in r["timings"]]
        timing_path = out_dir / "_timings.json"
        prior = json.loads(timing_path.read_text()) if timing_path.exists() else []
        timing_path.write_text(json.dumps(prior + timings, indent=1, sort_keys=True))
        print(f"ran {sum(r['done'] for r in results)} questions in {time.time() - started:.1f}s")

    rows = _load_rows(out_dir)
    rows = [r for r in rows if r["question_id"] in set(all_ids)]
    if not rows:
        print("no rows yet")
        return 1
    summary = summarize(rows, args.benchmark)
    summary["rows"] = rows
    combined = {
        "engine": "chrono",
        "unit": "turn",
        "budget_tokens": args.budget,
        "token_counter": TokenCounter(tokenizer=args.tokenizer).backend,
        "benchmarks": {args.benchmark: summary},
    }
    combined_path = args.out_root / f"ckpt_{tag}.json"
    combined_path.write_text(json.dumps(combined, indent=2, sort_keys=True))
    print_table(summary, "turn", args.budget)
    print(f"combined: {combined_path} (n={len(rows)})")

    timing_path = out_dir / "_timings.json"
    if timing_path.exists():
        timings = json.loads(timing_path.read_text())
        idx_built = sum(t["index_sec"] for t in timings if t["index_source"] == "built")
        idx_disk = sum(t["index_sec"] for t in timings if t["index_source"] == "disk")
        query = sum(t["query_sec"] for t in timings)
        print(
            f"stage time (worker-sum): index built={idx_built:.1f}s "
            f"index disk-load={idx_disk:.1f}s query+pack={query:.1f}s "
            f"conversations={len(timings)}"
        )

    if args.verify_vs is not None:
        official = json.loads(args.verify_vs.read_text())
        off_rows = official["benchmarks"][args.benchmark]["rows"]
        off_by_id = {r["question_id"]: r for r in off_rows}
        mine = {r["question_id"]: r for r in rows}
        common = sorted(set(off_by_id) & set(mine))
        mismatches = []
        for qid in common:
            a, b = off_by_id[qid], mine[qid]
            for field in ("retrieved_turn_ids", "used_tokens", "strict_all_recall", "mean_turn_recall", "session_all_recall"):
                if a[field] != b[field]:
                    mismatches.append((qid, field, a[field], b[field]))
        print(f"verify vs {args.verify_vs.name}: compared={len(common)} mismatches={len(mismatches)}")
        for m in mismatches[:10]:
            print("  MISMATCH", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
