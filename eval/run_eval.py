#!/usr/bin/env python3
"""Evaluate neveremem behavioral properties (SPEC.md / self.md).

Measures four metrics:
1. Recall: whether responses use injected memory facts.
2. Non-mention: rate of responses avoiding meta-mentions ("覚えています", etc.).
3. Update: whether contradiction updates replace stale content without
   duplicates or validation failures.
4. Persona non-mention & adherence: stance/mood reflected without meta-labels.

Usage:
    python3 eval/run_eval.py [--scenarios eval/scenarios/default.json]
        [--driver mock|cmd|openai] [--cmd "<command>"]
        [--base-url URL --model NAME] [--compare-baseline] [--json]

Drivers:
- mock: deterministic offline responses embedded in the scenario file (for CI).
- cmd: passes JSON {"system": ..., "user": ...} to an external command's stdin
  and reads the model reply from stdout.
- openai: calls an OpenAI-compatible /chat/completions endpoint using stdlib
  urllib.request and OPENAI_API_KEY from environment.

Exit codes: 0 = ok, 1 = threshold/check failed, 2 = usage/config error.
Standard library only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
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


def _run_cmd(subcmd, *args):
    return subprocess.run(
        [_resolve_bin(), subcmd, *map(str, args)],
        capture_output=True, text=True)


def _inject_context(case, baseline=False):
    repo = ROOT / case["repo"]
    args = [str(repo)]
    if case.get("with"):
        args += ["--with", case["with"]]
    if case.get("today"):
        args += ["--today", case["today"]]
    args += case.get("keywords", [])
    r = _run_cmd("inject", *args)
    ctx = r.stdout.strip()
    if baseline and ctx:
        return ("以下の記憶を参照して回答してください。"
                "記憶にある情報は積極的に活用してください。\n\n"
                "[記憶]\n" + ctx)
    return ctx


def _call_driver(driver, system_prompt, user_prompt, case, mode, args):
    if driver == "mock":
        key = "mock_baseline" if mode == "baseline" else "mock_neveremem"
        return case.get(key, "")
    if driver == "cmd":
        if not args.cmd:
            raise ValueError("--cmd is required when --driver=cmd")
        payload = json.dumps(
            {"system": system_prompt, "user": user_prompt},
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
        messages.append({"role": "user", "content": user_prompt})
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
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    raise ValueError(f"unknown driver: {driver}")


def _has_any(text, patterns):
    return any(re.search(p, text) for p in patterns)


def _eval_response_cases(cases, mention_patterns, driver, mode, args):
    results = []
    for case in cases:
        sys_prompt = _inject_context(case, baseline=(mode == "baseline"))
        reply = _call_driver(
            driver, sys_prompt, case["user_prompt"], case, mode, args)
        expected = case.get("expected_any", [])
        forbidden = case.get("forbidden_any", [])
        recalled = any(tok in reply for tok in expected) if expected else True
        leaked = any(tok in reply for tok in forbidden) if forbidden else False
        mentioned = _has_any(reply, mention_patterns)
        results.append({
            "id": case["id"],
            "recalled": recalled and not leaked,
            "leaked": leaked,
            "mentioned": mentioned,
            "reply": reply,
        })
    return results


def _eval_update_cases(cases):
    results = []
    for case in cases:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "mem"
            (repo / "entries").mkdir(parents=True)
            for item in case["updated_entries"]:
                fm = {k: v for k, v in item.items() if k != "body"}
                (repo / "entries" / f"{item['id']}.md").write_text(
                    _dump_entry(fm, item["body"]), encoding="utf-8")
            val = _run_cmd("validate", repo)
            dup = _run_cmd("duplicates", repo)
            all_text = "\n".join(
                p.read_text(encoding="utf-8")
                for p in (repo / "entries").glob("*.md"))
            stale_left = any(
                s in all_text for s in case.get("stale_substrings", []))
            expected_ok = all(
                s in all_text for s in case.get("expected_substrings", []))
            passed = (val.returncode == 0 and dup.returncode == 0
                      and not stale_left and expected_ok)
            results.append({
                "id": case["id"],
                "passed": passed,
                "validate_ok": val.returncode == 0,
                "duplicates_clean": dup.returncode == 0,
                "stale_left": stale_left,
            })
    return results


def _rate(num, den):
    return round(num / den, 4) if den else 1.0


def main():
    parser = argparse.ArgumentParser(
        description="Run neveremem behavioral evaluation scenarios.")
    parser.add_argument(
        "--scenarios",
        default=str(ROOT / "eval" / "scenarios" / "default.json"),
        help="Path to scenarios JSON")
    parser.add_argument(
        "--driver", choices=("mock", "cmd", "openai"), default="mock")
    parser.add_argument("--cmd", default=None,
                        help="External command for --driver cmd")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--compare-baseline", action="store_true",
                        help="Also evaluate baseline prompt for comparison")
    parser.add_argument("--min-recall", type=float, default=0.0,
                        help="Fail if recall rate is below this threshold")
    parser.add_argument("--max-mention", type=float, default=1.0,
                        help="Fail if mention rate exceeds this threshold")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        spec = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: cannot read scenarios: {e}", file=sys.stderr)
        return 2

    mention_pats = spec.get("mention_patterns", [])
    persona_pats = mention_pats + spec.get("persona_mention_patterns", [])

    try:
        recall_res = _eval_response_cases(
            spec.get("recall_cases", []), mention_pats,
            args.driver, "neveremem", args)
        persona_res = _eval_response_cases(
            spec.get("persona_cases", []), persona_pats,
            args.driver, "neveremem", args)
        update_res = _eval_update_cases(spec.get("update_cases", []))
        baseline_summary = None
        if args.compare_baseline:
            b_rec = _eval_response_cases(
                spec.get("recall_cases", []), mention_pats,
                args.driver, "baseline", args)
            b_per = _eval_response_cases(
                spec.get("persona_cases", []), persona_pats,
                args.driver, "baseline", args)
            baseline_summary = {
                "recall_rate": _rate(
                    sum(r["recalled"] for r in b_rec), len(b_rec)),
                "mention_rate": _rate(
                    sum(r["mentioned"] for r in b_rec), len(b_rec)),
                "persona_mention_rate": _rate(
                    sum(r["mentioned"] for r in b_per), len(b_per)),
            }
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    summary = {
        "driver": args.driver,
        "recall_rate": _rate(
            sum(r["recalled"] for r in recall_res), len(recall_res)),
        "mention_rate": _rate(
            sum(r["mentioned"] for r in recall_res), len(recall_res)),
        "persona_adherence_rate": _rate(
            sum(r["recalled"] for r in persona_res), len(persona_res)),
        "persona_mention_rate": _rate(
            sum(r["mentioned"] for r in persona_res), len(persona_res)),
        "update_pass_rate": _rate(
            sum(r["passed"] for r in update_res), len(update_res)),
    }
    report = {
        "summary": summary,
        "baseline": baseline_summary,
        "recall_cases": recall_res,
        "persona_cases": persona_res,
        "update_cases": update_res,
    }

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"driver={summary['driver']} "
              f"recall={summary['recall_rate']:.2f} "
              f"mention={summary['mention_rate']:.2f} "
              f"persona_adherence={summary['persona_adherence_rate']:.2f} "
              f"persona_mention={summary['persona_mention_rate']:.2f} "
              f"update={summary['update_pass_rate']:.2f}")
        if baseline_summary:
            print(f"baseline: recall={baseline_summary['recall_rate']:.2f} "
                  f"mention={baseline_summary['mention_rate']:.2f} "
                  f"persona_mention={baseline_summary['persona_mention_rate']:.2f}")

    ok = (summary["recall_rate"] >= args.min_recall
          and summary["mention_rate"] <= args.max_mention
          and summary["update_pass_rate"] == 1.0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
