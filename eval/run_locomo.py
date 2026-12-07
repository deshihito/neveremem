#!/usr/bin/env python3
"""LoCoMo-style benchmark & ablation harness for neveremem (stdlib only).

Computes standard SQuAD/LoCoMo token-level F1, BLEU-1, retrieval evidence
recall, and injected token counts per category (single-hop, multi-hop,
temporal, open-domain, adversarial), always printing full measurement
conditions (backbone, scoring method, sample count, profile, flags).

Usage:
    python3 eval/run_locomo.py [--dataset eval/scenarios/locomo_smoke.json]
        [--driver mock|cmd|openai] [--cmd "<command>"]
        [--base-url URL --model NAME]
        [--profile roleplay|agent] [--ablation-matrix] [--json]

Exit codes: 0 = ok, 1 = check failed, 2 = usage/config error.
"""
import argparse
import json
import math
import os
import re
import string
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _resolve_bin():
    env = os.environ.get("NEVEREMEM_BIN")
    if env:
        return env
    for cand in (
        ROOT / "target" / "release" / "neveremem",
        ROOT / "target" / "debug" / "neveremem",
    ):
        if cand.exists():
            return str(cand)
    return "neveremem"


def _dump_entry(fm, body):
    lines = ["---"]
    for k, v in fm.items():
        if isinstance(v, bool):
            val = "true" if v else "false"
        elif isinstance(v, list):
            val = "[" + ", ".join(str(x) for x in v) + "]"
        else:
            val = str(v)
        lines.append(f"{k}: {val}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + body.strip() + "\n"


def _estimate_tokens(text):
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, int(ascii_chars / 4.0 + non_ascii * 1.1))

CATEGORIES = ("single-hop", "multi-hop", "temporal", "open-domain", "adversarial")
FOUR_CATS = ("single-hop", "multi-hop", "temporal", "open-domain")

ABLATION_CONFIGS = [
    ("1_legacy_hard_depth", [
        "--profile", "roleplay", "--scoring", "legacy", "--depth-mode", "hard",
        "--no-prf", "--no-temporal-boost", "--no-archive-fallback",
        "--hops", "1", "--max-tokens", "0", "--max-related", "10",
    ]),
    ("2_bm25_hard_depth", [
        "--profile", "roleplay", "--scoring", "bm25", "--depth-mode", "hard",
        "--no-prf", "--no-temporal-boost", "--no-archive-fallback",
        "--hops", "1", "--max-tokens", "0", "--max-related", "10",
    ]),
    ("3_bm25_soft_depth", [
        "--profile", "roleplay", "--scoring", "bm25", "--depth-mode", "soft",
        "--no-prf", "--no-temporal-boost", "--no-archive-fallback",
        "--hops", "1", "--max-tokens", "0", "--max-related", "10",
    ]),
    ("4_bm25_soft_temporal", [
        "--profile", "roleplay", "--scoring", "bm25", "--depth-mode", "soft",
        "--no-prf", "--temporal-boost", "--no-archive-fallback",
        "--hops", "1", "--max-tokens", "0", "--max-related", "10",
    ]),
    ("5_agent_full", [
        "--profile", "agent",
    ]),
]

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text):
    """Standard SQuAD / LoCoMo answer normalization."""
    s = str(text or "").lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(prediction, ground_truth):
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def bleu1(prediction, ground_truth):
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    clipped = sum(common.values())
    if clipped == 0:
        return 0.0
    prec = clipped / len(pred_toks)
    bp = 1.0 if len(pred_toks) >= len(gold_toks) else math.exp(
        1.0 - len(gold_toks) / len(pred_toks))
    return bp * prec


def _run_cmd(subcmd, *args):
    return subprocess.run(
        [_resolve_bin(), subcmd, *map(str, args)],
        capture_output=True, text=True)


def _materialize_repo(spec, tmp_dir):
    """Build a temporary memory repo from inline entries/archive if provided."""
    if spec.get("repo_path"):
        return Path(spec["repo_path"])
    repo = Path(tmp_dir) / "mem"
    (repo / "entries").mkdir(parents=True)
    for item in spec.get("entries", []):
        fm = {k: v for k, v in item.items() if k != "body"}
        (repo / "entries" / f"{item['id']}.md").write_text(
            _dump_entry(fm, item["body"]), encoding="utf-8")
    if spec.get("archive"):
        (repo / "archive").mkdir(parents=True)
        for item in spec["archive"]:
            fm = {k: v for k, v in item.items() if k != "body"}
            (repo / "archive" / f"{item['id']}.md").write_text(
                _dump_entry(fm, item["body"]), encoding="utf-8")
    r = _run_cmd("index", repo)
    if r.returncode != 0:
        raise RuntimeError(f"build_index failed: {r.stderr}")
    return repo


def _call_driver(driver, system_prompt, question, case, args):
    if driver == "mock":
        # Mock answers correctly only if all gold evidence_substrings were injected
        ev = case.get("evidence_substrings", [])
        if ev:
            ctx_low = system_prompt.lower()
            if all(s.lower() in ctx_low for s in ev):
                return case.get("mock_hit_answer", case["answer"])
            return case.get("mock_miss_answer", "I do not have that information.")
        # Adversarial case: if unrelated context was injected, mock hallucinates
        if case.get("category") == "adversarial":
            if system_prompt.strip():
                return case.get("mock_noise_answer", "Maybe pottery on weekends.")
            return case["answer"]
        return case["answer"]

    if driver == "cmd":
        if not args.cmd:
            raise ValueError("--cmd is required when --driver=cmd")
        payload = json.dumps(
            {"system": system_prompt, "user": question},
            ensure_ascii=False)
        proc = subprocess.run(
            args.cmd, shell=True, input=payload,
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"cmd failed: {proc.stderr.strip()}")
        return proc.stdout.strip()

    if driver == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when --driver=openai")
        url = args.base_url.rstrip("/") + "/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})
        body = json.dumps({
            "model": args.model,
            "messages": messages,
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            })
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    raise ValueError(f"unknown driver: {driver}")


def evaluate_config(repo, spec, inject_flags, driver, args, label):
    questions = spec.get("questions", [])
    per_cat = {c: [] for c in CATEGORIES}
    all_rows = []
    token_counts = []

    for q in questions:
        cat = q.get("category", "single-hop")
        cmd_args = [str(repo), *inject_flags, "--query", q["question"]]
        if q.get("today") or spec.get("today"):
            cmd_args += ["--today", q.get("today") or spec["today"]]
        if q.get("with"):
            cmd_args += ["--with", q["with"]]
        r = _run_cmd("inject", *cmd_args)
        ctx = r.stdout.strip() if r.returncode == 0 else ""
        toks = _estimate_tokens(ctx) if ctx else 0
        token_counts.append(toks)

        ev = q.get("evidence_substrings", [])
        if ev:
            ctx_low = ctx.lower()
            ev_hit = all(s.lower() in ctx_low for s in ev)
        else:
            ev_hit = (not ctx) if cat == "adversarial" else True

        pred = _call_driver(driver, ctx, q["question"], q, args)
        f1 = token_f1(pred, q["answer"]) * 100.0
        b1 = bleu1(pred, q["answer"]) * 100.0
        row = {
            "id": q["id"],
            "category": cat,
            "f1": round(f1, 2),
            "bleu1": round(b1, 2),
            "evidence_hit": ev_hit,
            "injected_tokens": toks,
            "prediction": pred,
        }
        all_rows.append(row)
        per_cat.setdefault(cat, []).append(row)

    def _avg(rows, key):
        return round(sum(r[key] for r in rows) / len(rows), 2) if rows else 0.0

    cat_summary = {}
    for cat in CATEGORIES:
        rows = per_cat.get(cat, [])
        if rows:
            cat_summary[cat] = {
                "n": len(rows),
                "f1": _avg(rows, "f1"),
                "bleu1": _avg(rows, "bleu1"),
                "evidence_recall": round(
                    sum(1 for r in rows if r["evidence_hit"]) / len(rows) * 100.0, 2),
            }

    rows_4 = [r for r in all_rows if r["category"] in FOUR_CATS]
    return {
        "label": label,
        "conditions": {
            "backbone": args.model if driver == "openai" else driver,
            "scoring_method": "token-level F1 / BLEU-1 (SQuAD/LoCoMo normalized)",
            "dataset": spec.get("name", "custom"),
            "split": spec.get("split", "smoke"),
            "n_total": len(all_rows),
            "n_4cat": len(rows_4),
            "inject_flags": inject_flags,
        },
        "overall_4cat_f1": _avg(rows_4, "f1"),
        "overall_4cat_bleu1": _avg(rows_4, "bleu1"),
        "overall_5cat_f1": _avg(all_rows, "f1"),
        "evidence_recall_pct": round(
            sum(1 for r in all_rows if r["evidence_hit"]) / max(1, len(all_rows)) * 100.0, 2),
        "avg_injected_tokens": round(
            sum(token_counts) / max(1, len(token_counts)), 1),
        "max_injected_tokens": max(token_counts) if token_counts else 0,
        "by_category": cat_summary,
        "details": all_rows,
    }


def _print_table(reports):
    header = (
        f"{'config':<22} {'4cat_F1':>7} {'5cat_F1':>7} {'B1':>6} "
        f"{'EvRec%':>7} {'AvgTok':>7} {'MaxTok':>7}"
    )
    print(header)
    print("-" * len(header))
    for rep in reports:
        print(
            f"{rep['label']:<22} {rep['overall_4cat_f1']:>7.2f} "
            f"{rep['overall_5cat_f1']:>7.2f} {rep['overall_4cat_bleu1']:>6.2f} "
            f"{rep['evidence_recall_pct']:>7.2f} "
            f"{rep['avg_injected_tokens']:>7.1f} "
            f"{rep['max_injected_tokens']:>7d}"
        )
    cond = reports[-1]["conditions"]
    print(f"\nconditions: backbone={cond['backbone']} | "
          f"scoring={cond['scoring_method']} | "
          f"dataset={cond['dataset']} ({cond['split']}, n_4cat={cond['n_4cat']}, "
          f"n_total={cond['n_total']})")


def main():
    parser = argparse.ArgumentParser(
        description="Run LoCoMo-style benchmark and ablation suite on neveremem.")
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "eval" / "scenarios" / "locomo_smoke.json"),
        help="Path to LoCoMo-formatted evaluation JSON")
    parser.add_argument(
        "--driver", choices=("mock", "cmd", "openai"), default="mock")
    parser.add_argument("--cmd", default=None,
                        help="External command for --driver cmd")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--profile", choices=("roleplay", "agent"),
                        default="agent")
    parser.add_argument("--ablation-matrix", action="store_true",
                        help="Run the 5-step deterministic ablation matrix")
    parser.add_argument("--min-4cat-f1", type=float, default=0.0,
                        help="Fail if final 4-category F1 is below threshold")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        spec = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: cannot read dataset: {e}", file=sys.stderr)
        return 2

    configs = (ABLATION_CONFIGS if args.ablation_matrix
               else [(f"profile_{args.profile}", ["--profile", args.profile])])

    try:
        with tempfile.TemporaryDirectory() as td:
            repo = _materialize_repo(spec, td)
            reports = [
                evaluate_config(repo, spec, flags, args.driver, args, label)
                for label, flags in configs
            ]
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps({"reports": reports}, ensure_ascii=False, indent=2))
    else:
        _print_table(reports)

    return 0 if reports[-1]["overall_4cat_f1"] >= args.min_4cat_f1 else 1


if __name__ == "__main__":
    sys.exit(main())
