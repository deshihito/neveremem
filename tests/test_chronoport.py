"""Chrono-adapted opt-in flags: --resolve-dates (distill),
--session-saturation / --dual-surprisal (inject).

Contract: every flag defaults to off and off-mode output is byte-identical
to the pre-flag behavior; on-mode produces the documented change on a
fixture. Uses the built Rust binary (NEVEREMEM_BIN or target/release).
"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EPISODE = """---
id: ep-1
type: episode
subject: self
updated: 2023-05-10
salience: 3
status: active
event_date: 2023-05-10
---

[Session 1: 10 May, 2023]
Alice: I went to the lake with Mochi yesterday and we swam for hours.
Alice: I bought a new kayak three days ago for the summer trips.
Bob: That sounds wonderful, tell me more about the lake house plans.
Alice: I plan to visit the cabin again next week with my sister.
"""


def _bin():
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


def _run(*args):
    return subprocess.run([_bin(), *map(str, args)],
                          capture_output=True, text=True)


def _make_repo(dst: Path) -> Path:
    (dst / "entries").mkdir(parents=True)
    (dst / "entries" / "ep-1.md").write_text(EPISODE, encoding="utf-8")
    r = _run("index", dst)
    assert r.returncode == 0, r.stderr
    return dst


def test_distill_resolve_dates_flag(tmp_path):
    off = _make_repo(tmp_path / "off")
    on = _make_repo(tmp_path / "on")
    r_off = _run("distill", off)
    r_on = _run("distill", on, "--resolve-dates")
    assert r_off.returncode == 0, r_off.stderr
    assert r_on.returncode == 0, r_on.stderr
    body_off = (off / "entries" / "ep-1.md").read_text(encoding="utf-8")
    body_on = (on / "entries" / "ep-1.md").read_text(encoding="utf-8")
    # Off: no grounded dates appended (default behavior unchanged).
    assert "[2023-05-09]" not in body_off
    assert "[2023-05-07]" not in body_off
    assert "[2023-05-17]" not in body_off
    # On: yesterday -> 2023-05-09, three days ago -> 2023-05-07,
    # next week -> 2023-05-17, all grounded in the 2023-05-10 session.
    assert "[2023-05-09]" in body_on
    assert "[2023-05-07]" in body_on
    assert "[2023-05-17]" in body_on
    # Original wording preserved (resolution is additive only).
    assert "I went to the lake with Mochi yesterday" in body_on


def test_inject_chrono_flags_accepted_and_deterministic(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    r = _run("distill", repo)
    assert r.returncode == 0, r.stderr
    base_args = ["inject", repo, "--profile", "agent", "--max-tokens", "500",
                 "--query", "When did Alice go to the lake with Mochi?"]
    r_base1 = _run(*base_args)
    r_base2 = _run(*base_args)
    assert r_base1.returncode in (0, 1), r_base1.stderr
    assert r_base1.stdout == r_base2.stdout  # deterministic
    for flags in (["--session-saturation"], ["--dual-surprisal"],
                  ["--session-saturation", "--dual-surprisal"]):
        r_on = _run(*base_args, *flags)
        assert r_on.returncode in (0, 1), (flags, r_on.stderr)
        assert r_on.stdout.strip(), f"empty inject output with {flags}"
