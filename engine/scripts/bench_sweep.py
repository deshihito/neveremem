#!/usr/bin/env python3
"""Micro-tier config sweep on dev200 (or full) reusing wavefront + index cache.

Each question is scored once; every config then packs from the same wave.
Excerpt extraction is memoised across configs that share target/minimum.
Config = dict of packer module attribute overrides.  Baseline is
MICRO_BUDGET_MAX=0 (upstream tight-budget behaviour at any budget).

Usage:
  PYTHONPATH=.deps:src python3 scripts/bench_sweep.py --configs base,header
  PYTHONPATH=.deps:src python3 scripts/bench_sweep.py --list
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".deps"))

CONFIGS: dict[str, dict] = {
    "base": {"MICRO_BUDGET_MAX": 0},
    "final": {},  # shipped micro defaults
    "header": {"MICRO_MIN_EXCERPT": 6, "MICRO_TARGET_MANY": 6, "MICRO_TOPK": 0, "MICRO_RHO": 0.30},
    "header_sd": {"MICRO_HEADER": "session_date"},
    "header_only": {"MICRO_SPEAKER_COLON": True},
    "colon_only": {"MICRO_HEADER": "compact"},
    "min5": {"MICRO_MIN_EXCERPT": 5, "MICRO_TARGET_MANY": 5},
    "min4": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4},
    "tgt5": {"MICRO_TARGET_MANY": 5},
    "tgt7": {"MICRO_TARGET_MANY": 7},
    "tgt8": {"MICRO_TARGET_MANY": 8, "MICRO_TARGET_SOME": 12},
    "rho05": {"MICRO_RHO": 0.5},
    "rho07": {"MICRO_RHO": 0.7},
    "rho10": {"MICRO_RHO": 1.0},
    "fill03": {"MICRO_FILL_RHO": 0.3},
    "fill05": {"MICRO_FILL_RHO": 0.5},
    "pass085": {"MICRO_PASS1_FRACTION": 0.85},
    "pass100": {"MICRO_PASS1_FRACTION": 1.0},
    "pass055": {"MICRO_PASS1_FRACTION": 0.55},
    "sat40": {"MICRO_SAT_SCALE": 40.0},
    "sat25": {"MICRO_SAT_SCALE": 25.0},
    "cand60": {"MICRO_CANDIDATE_LIMIT": 60},
    "cand200": {"MICRO_CANDIDATE_LIMIT": 200},
    "min4s6": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4, "MICRO_TARGET_SOME": 6, "MICRO_TARGET_FEW": 8},
    "min4s8": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4, "MICRO_TARGET_SOME": 8, "MICRO_TARGET_FEW": 12},
    "min4top2": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4, "MICRO_TOPK": 2},
    "min4top3": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4, "MICRO_TOPK": 3},
    "min4top5": {"MICRO_MIN_EXCERPT": 4, "MICRO_TARGET_MANY": 4, "MICRO_TOPK": 5},
    "min5top3": {"MICRO_MIN_EXCERPT": 5, "MICRO_TARGET_MANY": 5, "MICRO_TOPK": 3},
    "min5s8": {"MICRO_MIN_EXCERPT": 5, "MICRO_TARGET_MANY": 5, "MICRO_TARGET_SOME": 8, "MICRO_TARGET_FEW": 12},
}
# combined configs are built by "+" in the CLI, e.g. header+rho05+fill03

_W: dict = {}


def _init(benchmark: str) -> None:
    from memsearch.engine.chrono_resonance import ChronoResonanceRetriever
    from memsearch.eval.metrics import TokenCounter
    from memsearch.eval.runner import load_benchmark

    datasets = load_benchmark(benchmark, ROOT / "data", include_adversarial=True)
    _W["by_id"] = {ex.question.id: ex for ex in datasets[benchmark]}
    _W["counter"] = TokenCounter(tokenizer="o200k")
    _W["retriever"] = ChronoResonanceRetriever(cache_capacity=3)
    _W["commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _restore_index(conversation) -> None:
    from memsearch.engine.chrono_resonance import _fingerprint

    retriever, counter = _W["retriever"], _W["counter"]
    fingerprint = _fingerprint(conversation)
    key = hashlib.sha256(
        fingerprint + b"|" + counter.backend.encode() + b"|" + _W["commit"].encode()
    ).hexdigest()
    cpath = ROOT / "results" / "index-cache" / f"index_{key}.pkl"
    if cpath.exists():
        try:
            with cpath.open("rb") as fh:
                index = pickle.load(fh)
            ckey = (conversation.id, fingerprint, counter.backend)
            retriever.cache._cache[ckey] = index
            retriever.cache._cache.move_to_end(ckey)
            while len(retriever.cache._cache) > retriever.cache.capacity:
                retriever.cache._cache.popitem(last=False)
        except Exception:
            pass
    return retriever.cache.get(conversation, counter.backend)


def _run_bucket(payload: dict) -> list[dict]:
    from memsearch.engine import packer
    from memsearch.engine.packer import ensure_token_costs, pack_wavefront
    from memsearch.engine.wavefront import score_wavefront
    from memsearch.eval.metrics import mean_turn_recall, session_all_recall, strict_all_recall
    from memsearch.eval.runner import evidence_sessions

    counter = _W["counter"]
    budget = payload["budget"]
    configs = payload["configs"]  # list[(name, overrides)]
    defaults = {k: getattr(packer, k) for k in
                {key for _, ov in configs for key in ov} | {"MICRO_BUDGET_MAX"}}

    # memoise excerpt extraction across configs (same wave per question)
    orig_extract = packer.extract_excerpt
    cache: dict = {}

    def cached_extract(turn, wave, limit, count, timestamp, min_tokens=6):
        key = (id(wave), turn.id, limit, min_tokens)
        if key not in cache:
            cache[key] = orig_extract(turn, wave, limit, count, timestamp, min_tokens=min_tokens)
        return cache[key]

    packer.extract_excerpt = cached_extract

    by_conv: dict[str, list[str]] = defaultdict(list)
    for qid in payload["question_ids"]:
        by_conv[_W["by_id"][qid].conversation.id].append(qid)

    rows: list[dict] = []
    for cid, qids in by_conv.items():
        conversation = _W["by_id"][qids[0]].conversation
        index = _restore_index(conversation)
        ensure_token_costs(index, counter)
        for qid in qids:
            ex = _W["by_id"][qid]
            wave = score_wavefront(
                index, ex.question.question,
                query_time=ex.question.metadata.get("question_date"),
            )
            gold = ex.question.evidence_turn_ids
            gold_sessions = evidence_sessions(ex)
            for name, overrides in configs:
                for k, v in defaults.items():
                    setattr(packer, k, v)
                for k, v in overrides.items():
                    setattr(packer, k, v)
                packed = pack_wavefront(index, wave, budget, counter, query=ex.question.question)
                retrieved = {index.records[i].turn.id for i in packed.selected_indices}
                retrieved_sessions = list(dict.fromkeys(
                    index.records[i].turn.session_id for i in packed.selected_indices))
                rows.append({
                    "config": name,
                    "question_id": qid,
                    "category": ex.question.category,
                    "strict": strict_all_recall(gold, retrieved),
                    "mean": mean_turn_recall(gold, retrieved),
                    "session": session_all_recall(gold_sessions, retrieved_sessions),
                    "used": packed.used_tokens,
                    "retrieved": len(retrieved),
                    "gold": len(set(gold)),
                    "context": packed.context if payload.get("keep_context") else None,
                    "answer": ex.question.answer if payload.get("keep_context") else None,
                    "question": ex.question.question if payload.get("keep_context") else None,
                })
            cache.clear()
    for k, v in defaults.items():
        setattr(packer, k, v)
    packer.extract_excerpt = orig_extract
    return rows


def resolve_configs(spec: str) -> list[tuple[str, dict]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        merged: dict = {}
        for part in item.split("+"):
            merged.update(CONFIGS[part])
        out.append((item, merged))
    return out


def summarise(rows: list[dict], configs) -> None:
    for name, _ in configs:
        rs = [r for r in rows if r["config"] == name]
        scored = [r for r in rs if r["strict"] is not None]
        def avg(key, pool=scored):
            vals = [r[key] for r in pool if r[key] is not None]
            return sum(vals) / len(vals) if vals else float("nan")
        cats = {}
        for r in scored:
            cats.setdefault(r["category"], []).append(r)
        cat_str = " ".join(
            f"{c}={sum(x['strict'] for x in v)/len(v):.3f}" for c, v in sorted(cats.items()))
        print(f"{name:28s} TURN={avg('strict'):.4f} MEAN={avg('mean'):.4f} "
              f"SESS={avg('session'):.4f} used={avg('used', rs):.1f} "
              f"ret={avg('retrieved', rs):.2f} over={sum(1 for r in rs if r['used']>100)} | {cat_str}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="both", choices=["locomo", "longmemeval_s", "both"])
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--configs", default="base,header")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--full", action="store_true", help="all questions instead of dev200")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keep-context", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print("\n".join(CONFIGS))
        return 0
    configs = resolve_configs(args.configs)
    subset = json.loads((ROOT / "subsets" / "dev200.json").read_text())
    benches = ["locomo", "longmemeval_s"] if args.benchmark == "both" else [args.benchmark]
    all_rows: dict[str, list[dict]] = {}
    for bench in benches:
        if args.full:
            # question ids come from checkpoint rows (full population)
            ids = sorted({json.loads(p.read_text())["question_id"]
                          for p in (ROOT / "results" / "checkpoints" / f"{bench}_100tok").glob("q_*.json")})
        else:
            ids = subset[bench]
        # bucket by conversation hash for balance; worker regroups anyway
        buckets: list[list[str]] = [[] for _ in range(args.workers)]
        for i, qid in enumerate(ids):
            buckets[i % args.workers].append(qid)
        payloads = [{"question_ids": b, "budget": args.budget,
                     "configs": configs, "keep_context": args.keep_context}
                    for b in buckets if b]
        started = time.time()
        if len(payloads) == 1:
            _init(bench)
            results = [_run_bucket(payloads[0])]
        else:
            with ProcessPoolExecutor(max_workers=len(payloads), initializer=_init,
                                     initargs=(bench,)) as pool:
                results = list(pool.map(_run_bucket, payloads))
        rows = [r for res in results for r in res]
        all_rows[bench] = rows
        print(f"== {bench} n={len(ids)} budget={args.budget} ({time.time()-started:.0f}s)")
        summarise(rows, configs)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_rows, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
