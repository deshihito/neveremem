#!/usr/bin/env python3
"""A/B bench for the Chrono-adapted opt-in mechanisms (chronoport branch).

Protocol: identical to fatrag-bench RESULTS-500.md -- episode repos
(1 session = 1 episode entry, verbatim body), `neveremem distill`, then
`neveremem inject --profile agent --max-tokens 500`. Scoring is done by
eval/count_turn_presence.py (PR #24 counter, coverage >= 0.6 definition)
on the raw inject outputs produced here.

Arms (all at 500 tokens):
  base     : distill, no flags
  temporal : distill --resolve-dates
  session  : distill + inject --session-saturation
  dual     : distill + inject --dual-surprisal
  combined : distill --resolve-dates + both inject flags

Outputs are written in the counter's layout:
  LoCoMo: <out>/<arm>/conv_<ci>/q<qi:04d>.txt
  LME:    <out>/<arm>/conv_<qi>/q0000.txt
Resumable: existing non-empty outputs are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARMS = {
    "base": {"distill": [], "inject": []},
    "temporal": {"distill": ["--resolve-dates"], "inject": []},
    "session": {"distill": [], "inject": ["--session-saturation"]},
    "dual": {"distill": [], "inject": ["--dual-surprisal"]},
    "combined": {
        "distill": ["--resolve-dates"],
        "inject": ["--session-saturation", "--dual-surprisal"],
    },
}
# arms sharing a distill variant share one built repo
DISTILL_VARIANT = {
    "base": "plain", "session": "plain", "dual": "plain",
    "temporal": "dates", "combined": "dates",
}

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}


def parse_locomo_date(s: str) -> str:
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", s or "")
    if not m:
        return "2023-01-01"
    mon = MONTHS.get(m.group(2).casefold())
    if not mon:
        return "2023-01-01"
    return f"{int(m.group(3)):04d}-{mon:02d}-{int(m.group(1)):02d}"


def run_bin(binpath: str, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([binpath, *args], capture_output=True, text=True,
                          timeout=timeout)


def build_repo(binpath: str, root: Path, sessions: list[dict], subject: str,
               distill_args: list[str]) -> Path:
    entries = root / "entries"
    entries.mkdir(parents=True, exist_ok=True)
    for old in entries.glob("*.md"):
        old.unlink()
    for i, s in enumerate(sessions):
        rel = []
        if i > 0:
            rel.append(sessions[i - 1]["eid"])
        if i < len(sessions) - 1:
            rel.append(sessions[i + 1]["eid"])
        fm = ("---\n"
              f"id: {s['eid']}\n"
              "type: episode\n"
              f"subject: {subject}\n"
              f"updated: {s['date']}\n"
              "salience: 3\n"
              "status: active\n"
              f"related: [{', '.join(rel)}]\n"
              f"event_date: {s['date']}\n"
              "---\n\n")
        (entries / f"{s['eid']}.md").write_text(fm + s["body"] + "\n",
                                                encoding="utf-8")
    r = run_bin(binpath, "index", str(root))
    if r.returncode != 0:
        raise RuntimeError(f"index failed for {root}: {r.stderr[:300]}")
    r = run_bin(binpath, "distill", str(root), *distill_args)
    if r.returncode != 0:
        raise RuntimeError(f"distill failed for {root}: {r.stderr[:300]}")
    return root


def locomo_units(data_path: Path):
    data = json.loads(data_path.read_text(encoding="utf-8"))
    units = []
    for ci, item in enumerate(data):
        conv = item["conversation"]
        sessions = []
        n = 1
        while f"session_{n}" in conv:
            dialogs = conv[f"session_{n}"]
            body = "\n".join(f"{d['speaker']}: {d['text']}" for d in dialogs)
            date_iso = parse_locomo_date(conv.get(f"session_{n}_date_time", ""))
            eid = f"{item['sample_id'].replace('-', '')}-session-{n:02d}"
            sessions.append({"eid": eid, "date": date_iso, "body": body})
            n += 1
        units.append({
            "ci": ci,
            "subject": item["sample_id"].replace("-", ""),
            "sessions": sessions,
            "questions": [qa["question"] for qa in item["qa"]],
        })
    return units


def lme_units(data_path: Path):
    data = json.loads(data_path.read_text(encoding="utf-8"))
    units = []
    for qi, item in enumerate(data):
        sessions = []
        for si, (sdate, turns_raw) in enumerate(
                zip(item["haystack_dates"], item["haystack_sessions"]), start=1):
            m = re.match(r"(\d{4})/(\d{2})/(\d{2})", sdate or "")
            date_iso = (f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                        if m else "2023-01-01")
            body = "\n".join(f"{t['role'].capitalize()}: {t['content']}"
                             for t in turns_raw)
            sessions.append({"eid": f"session-{si:02d}", "date": date_iso,
                             "body": body})
        units.append({"ci": qi, "subject": "lme", "sessions": sessions,
                      "questions": [item["question"]]})
    return units


def inject_task(args):
    binpath, repo, out_path, question, extra = args
    if out_path.exists() and out_path.stat().st_size > 0:
        return "skip"
    try:
        r = run_bin(binpath, "inject", str(repo), "--profile", "agent",
                    "--max-tokens", "500", "--query", question, *extra)
    except subprocess.TimeoutExpired:
        return "timeout"
    if r.returncode not in (0, 1):
        return f"rc={r.returncode}: {r.stderr[:200]}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(r.stdout, encoding="utf-8")
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--dataset", choices=["locomo", "lme"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--arms", default="base,temporal,session,dual,combined")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-units", type=int, default=0,
                    help="debug: only first N units")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    workdir = Path(args.workdir)
    units = (locomo_units(Path(args.data)) if args.dataset == "locomo"
             else lme_units(Path(args.data)))
    if args.limit_units:
        units = units[: args.limit_units]
    print(f"dataset={args.dataset} units={len(units)} arms={arms}", flush=True)

    variants = sorted({DISTILL_VARIANT[a] for a in arms})
    repos: dict[tuple[int, str], Path] = {}
    t0 = time.time()

    def _build_one(job):
        u, var = job
        root = workdir / "repos" / var / f"conv_{u['ci']}"
        marker = root / ".built"
        if not marker.exists():
            dargs = (ARMS["temporal"]["distill"] if var == "dates" else [])
            build_repo(args.bin, root, u["sessions"], u["subject"], dargs)
            marker.write_text("ok", encoding="utf-8")
        return (u["ci"], var), root

    jobs = [(u, var) for u in units for var in variants]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for key, root in pool.map(_build_one, jobs):
            repos[key] = root
    print(f"repos built in {time.time()-t0:.0f}s", flush=True)

    tasks = []
    for arm in arms:
        var = DISTILL_VARIANT[arm]
        extra = ARMS[arm]["inject"]
        for u in units:
            for qi, q in enumerate(u["questions"]):
                out = (workdir / "inject" / arm / f"conv_{u['ci']}"
                       / f"q{qi:04d}.txt")
                tasks.append((args.bin, repos[(u["ci"], var)], out, q, extra))
    print(f"inject tasks: {len(tasks)}", flush=True)
    t1 = time.time()
    stats: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for st in pool.map(inject_task, tasks, chunksize=4):
            key = st.split(":")[0]
            stats[key] = stats.get(key, 0) + 1
    print(f"inject done in {time.time()-t1:.0f}s stats={stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
