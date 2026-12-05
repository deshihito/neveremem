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


MULTI = ROOT / "examples" / "multi"


def make_multi_repo(tmp_path):
    repo = tmp_path / "mem-multi"
    (repo / "entries").mkdir(parents=True)
    for src in (MULTI / "entries").glob("*.md"):
        shutil.copy(src, repo / "entries" / src.name)
    assert run("build_index.py", repo).returncode == 0
    return repo


def test_multi_no_leak_to_other_user(tmp_path):
    repo = make_multi_repo(tmp_path)
    r = run("inject.py", repo, "--with", "user:bob", "辛い")
    assert r.returncode == 0
    # bob gets neither alice's fact nor the intention directed at alice
    assert "alice は辛い物が好きだ" not in r.stdout
    assert "誕生日が近い" not in r.stdout
    # but the un-targeted self intention is there
    assert "ゲーム会のあとで" in r.stdout


def test_multi_owner_gets_own_entries(tmp_path):
    repo = make_multi_repo(tmp_path)
    r = run("inject.py", repo, "--with", "user:alice", "辛い")
    assert r.returncode == 0
    assert "alice は辛い物が好きだ" in r.stdout
    assert "誕生日が近い" in r.stdout  # for: user:alice intention fires


def test_multi_mention_trigger(tmp_path):
    repo = make_multi_repo(tmp_path)
    r = run("inject.py", repo, "--with", "user:bob", "alice", "辛い")
    assert r.returncode == 0
    # naming alice makes her fact eligible even when talking to bob...
    assert "alice は辛い物が好きだ" in r.stdout
    # ...but the intention directed at alice stays hers alone
    assert "誕生日が近い" not in r.stdout


PERSONA = ROOT / "examples" / "persona"


def make_persona_repo(tmp_path):
    repo = tmp_path / "mem-persona"
    (repo / "entries").mkdir(parents=True)
    for src in (PERSONA / "entries").glob("*.md"):
        shutil.copy(src, repo / "entries" / src.name)
    assert run("build_index.py", repo).returncode == 0
    return repo


def test_core_entries_fused_into_one_paragraph(tmp_path):
    repo = make_persona_repo(tmp_path)
    r = run("inject.py", repo, "--today", "2026-12-06")
    assert r.returncode == 0
    first_block = r.stdout.split("\n\n")[0]
    # both core bodies are in the first block with no separation
    assert "私はこのチャンネルの住人だ" in first_block
    assert "このチャンネルはゲーム好きが集まる場所だ" in first_block
    assert "言う。このチャンネルは" in first_block  # directly fused


def test_ttl_expires_mood(tmp_path):
    repo = make_persona_repo(tmp_path)
    fresh = run("inject.py", repo, "--today", "2026-12-06")
    assert "今日は少し浮かれている" in fresh.stdout
    stale = run("inject.py", repo, "--today", "2026-12-09")
    assert "今日は少し浮かれている" not in stale.stdout
    # pinned grown self-knowledge has no ttl and stays
    assert "辛い食べ物の話になると" in stale.stdout


def test_relations_eligibility(tmp_path):
    repo = make_persona_repo(tmp_path)
    # bob is a party to rel-alice-bob: fires on a game keyword
    r = run("inject.py", repo, "--with", "user:bob",
            "--today", "2026-12-06", "ゲーム")
    assert "alice と bob は仲がいい" in r.stdout
    # rel-self-alice is not bob's business without a mention of alice
    assert "距離が縮まってきている" not in r.stdout
    # naming alice makes both relationship entries eligible
    r2 = run("inject.py", repo, "--with", "user:bob",
             "--today", "2026-12-06", "alice")
    assert "距離が縮まってきている" in r2.stdout
    assert "alice と bob は仲がいい" in r2.stdout


def test_decay_settles_depth_without_touching_salience(tmp_path):
    repo = make_repo(tmp_path)
    r = run("decay.py", repo, "--today", "2027-01-10")
    assert r.returncode == 0, r.stdout
    text = (repo / "entries" / "counterpart-likes-spicy.md").read_text(
        encoding="utf-8")
    assert "depth: settled" in text
    assert "salience: 3" in text  # fact salience decays only per 90 days


def test_decay_never_touches_locked(tmp_path):
    repo = make_persona_repo(tmp_path)
    before = (repo / "entries" / "self-core-stance.md").read_text(
        encoding="utf-8")
    r = run("decay.py", repo, "--today", "2028-01-01")
    assert r.returncode == 0, r.stdout
    after = (repo / "entries" / "self-core-stance.md").read_text(
        encoding="utf-8")
    assert before == after
    assert (repo / "entries" / "self-core-stance.md").exists()


def test_validate_detects_dangling_related(tmp_path):
    repo = make_repo(tmp_path)
    target = repo / "entries" / "counterpart-likes-spicy.md"
    text = target.read_text(encoding="utf-8")
    target.write_text(text.replace("kyoto-trip-episode", "no-such-id"),
                      encoding="utf-8")
    r = run("validate.py", repo)
    assert r.returncode == 1
    assert "no-such-id" in r.stdout
