"""End-to-end tests for the neveremem reference scripts (stdlib only).

Run: python3 -m pytest tests/ -q
Each test builds a throwaway memory repo in tmp_path and drives the
scripts as subprocesses, the same way an operator would.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
MINI = ROOT / "examples" / "mini"


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True)


def make_repo(tmp_path):
    repo = tmp_path / "mem"
    (repo / "entries").mkdir(parents=True)
    for src in (MINI / "entries").glob("*.md"):
        shutil.copy(src, repo / "entries" / src.name)
    assert run("build_index.py", repo).returncode == 0
    return repo


def test_validate_mini_passes(tmp_path):
    repo = make_repo(tmp_path)
    r = run("validate.py", repo)
    assert r.returncode == 0, r.stdout
    assert "failures=0" in r.stdout


def test_index_order_and_fields(tmp_path):
    repo = make_repo(tmp_path)
    index = json.loads((repo / "index.json").read_text(encoding="utf-8"))
    entries = index["entries"]
    assert len(entries) == 6
    saliences = [e["salience"] for e in entries]
    assert saliences == sorted(saliences, reverse=True)
    assert entries[0]["id"] == "kyoto-inn-intention"  # salience 4


def test_inject_strips_frontmatter_and_includes_intentions(tmp_path):
    repo = make_repo(tmp_path)
    r = run("inject.py", repo, "京都")
    assert r.returncode == 0
    out = r.stdout
    assert "frontmatter" not in out and "salience" not in out
    assert "id:" not in out and "---" not in out
    # related episode + both active intentions, no labels
    assert "京都旅行の計画を一緒に立てた" in out
    assert "宿の候補を、次に会ったときに3件出すつもりだ" in out
    assert "記憶" not in out


def test_inject_no_keyword_returns_intentions_only(tmp_path):
    repo = make_repo(tmp_path)
    r = run("inject.py", repo)
    assert r.returncode == 0
    assert "出すつもりだ" in r.stdout
    assert "辛い物が好きだ" not in r.stdout


def test_decay_archives_old_episode(tmp_path):
    repo = make_repo(tmp_path)
    r = run("decay.py", repo, "--today", "2026-12-06")
    assert r.returncode == 0, r.stdout
    assert not (repo / "entries" / "old-ramen-episode.md").exists()
    assert (repo / "archive" / "old-ramen-episode.md").exists()
    # facts are never archived and keep salience floor
    assert (repo / "entries" / "counterpart-likes-spicy.md").exists()


def test_validate_detects_dangling_related(tmp_path):
    repo = make_repo(tmp_path)
    target = repo / "entries" / "counterpart-likes-spicy.md"
    text = target.read_text(encoding="utf-8")
    target.write_text(text.replace("kyoto-trip-episode", "no-such-id"),
                      encoding="utf-8")
    r = run("validate.py", repo)
    assert r.returncode == 1
    assert "no-such-id" in r.stdout
