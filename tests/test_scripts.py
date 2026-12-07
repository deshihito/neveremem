"""End-to-end tests for the neveremem reference scripts (stdlib only).

Run: python3 -m pytest tests/ -q
Each test builds a throwaway memory repo in tmp_path and drives the
scripts as subprocesses, the same way an operator would.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINI = ROOT / "examples" / "mini"

_SCRIPT_TO_CMD = {
    "build_index.py": "index",
    "validate.py": "validate",
    "inject.py": "inject",
    "decay.py": "decay",
    "find_duplicates.py": "duplicates",
    "consolidate_gate.py": "gate",
    "prepare_consolidate.py": "prepare",
}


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


def run(script, *args):
    cmd = _SCRIPT_TO_CMD.get(script, script)
    return subprocess.run(
        [_bin(), cmd, *map(str, args)],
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


def _write_entry(repo, eid, *, etype="fact", subject="counterpart",
                 updated="2026-12-01", salience=3, status="active",
                 related=None, extra=None, body=None):
    related = related or []
    extra = extra or {}
    body = body or ("これは十分な長さのあるテスト用エントリの本文です。" * 2)
    lines = [
        "---",
        f"id: {eid}",
        f"type: {etype}",
        f"subject: {subject}",
        f"updated: {updated}",
        f"salience: {salience}",
        f"status: {status}",
    ]
    for k, v in extra.items():
        lines.append(f"{k}: {v}")
    lines.append("related: [" + ", ".join(related) + "]")
    lines += ["---", "", body, ""]
    (repo / "entries" / f"{eid}.md").write_text(
        "\n".join(lines), encoding="utf-8")


def test_decay_is_idempotent_across_repeated_runs(tmp_path):
    repo = tmp_path / "mem-idem"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "ep1", etype="episode", updated="2026-01-01", salience=4)
    # Day 30: drops 4 -> 3 once
    r1 = run("decay.py", repo, "--today", "2026-01-31")
    assert r1.returncode == 0
    assert "salience 4 -> 3" in r1.stdout
    # Repeated run on day 30, 31, 32 must NOT decay again
    for d in ("2026-01-31", "2026-02-01", "2026-02-02"):
        r = run("decay.py", repo, "--today", d)
        assert r.returncode == 0
        assert "changed=0 archived=0" in r.stdout
    text = (repo / "entries" / "ep1.md").read_text(encoding="utf-8")
    assert "salience: 3" in text
    assert "decayed: 2026-01-31" in text
    # Day 60: drops 3 -> 2
    r2 = run("decay.py", repo, "--today", "2026-03-02")
    assert r2.returncode == 0
    assert "salience 3 -> 2" in r2.stdout


def test_decay_ignores_future_updated_date(tmp_path):
    repo = tmp_path / "mem-future"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "ep-future", etype="episode",
                 updated="2027-01-01", salience=3)
    r = run("decay.py", repo, "--today", "2026-12-06")
    assert r.returncode == 0
    assert "changed=0 archived=0" in r.stdout
    assert "salience: 3" in (
        repo / "entries" / "ep-future.md").read_text(encoding="utf-8")


def test_decay_prunes_related_and_validate_passes(tmp_path):
    repo = tmp_path / "mem-prune"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "old-ep", etype="episode",
                 updated="2026-01-01", salience=1)
    _write_entry(repo, "keep-fact", etype="fact",
                 updated="2026-12-01", salience=3, related=["old-ep"])
    r = run("decay.py", repo, "--today", "2026-12-06")
    assert r.returncode == 0
    assert "distill-candidate: old-ep.md" in r.stdout
    assert "prune-related: keep-fact.md" in r.stdout
    assert not (repo / "entries" / "old-ep.md").exists()
    assert (repo / "archive" / "old-ep.md").exists()
    # Validate passes cleanly after decay
    v = run("validate.py", repo)
    assert v.returncode == 0, v.stdout
    assert "failures=0" in v.stdout


def test_decay_done_intention_ttl_dry_run_and_collision(tmp_path):
    repo = tmp_path / "mem-arch"
    (repo / "entries").mkdir(parents=True)
    (repo / "archive").mkdir(parents=True)
    (repo / "archive" / "done-int.md").write_text("old", encoding="utf-8")
    _write_entry(repo, "done-int", etype="intention",
                 updated="2026-12-05", status="done")
    _write_entry(repo, "short-ttl", etype="fact",
                 updated="2026-12-01", extra={"ttl_days": 2})

    dry = run("decay.py", repo, "--today", "2026-12-06", "--dry-run")
    assert dry.returncode == 0
    assert "archived=2" in dry.stdout
    assert (repo / "entries" / "done-int.md").exists()

    real = run("decay.py", repo, "--today", "2026-12-06")
    assert real.returncode == 0
    assert not (repo / "entries" / "done-int.md").exists()
    assert not (repo / "entries" / "short-ttl.md").exists()
    # Original archive file preserved; colliding file suffixed
    assert (repo / "archive" / "done-int.md").read_text(encoding="utf-8") == "old"
    assert (repo / "archive" / "done-int-2026-12-06.md").exists()


def test_build_index_overflow_sanitizes_subjects_and_cleans_stale(tmp_path):
    repo = tmp_path / "mem-big"
    (repo / "entries").mkdir(parents=True)
    subjects = ["user:alice", "rel:user:alice|user:bob", "../escape"]
    for i in range(65):
        subj = subjects[i % len(subjects)]
        sal = 5 if i < 60 else 1
        _write_entry(repo, f"e-{i:03d}", subject=subj, salience=sal)
    r = run("build_index.py", repo)
    assert r.returncode == 0, r.stderr
    index_md = (repo / "INDEX.md").read_text(encoding="utf-8")
    assert "## Overflow by subject" in index_md
    sub_files = list((repo / "index").glob("*.md"))
    assert len(sub_files) == len(subjects)
    for sf in sub_files:
        assert ":" not in sf.name and "|" not in sf.name and ".." not in sf.name
    assert not (repo / "escape.md").exists()

    # Dropping below 60 cleans up stale sub-index files
    for i in range(60):
        (repo / "entries" / f"e-{i:03d}.md").unlink()
    r2 = run("build_index.py", repo)
    assert r2.returncode == 0
    assert list((repo / "index").glob("*.md")) == []


def test_build_index_handles_malformed_salience(tmp_path):
    repo = tmp_path / "mem-bad-sal"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "bad-sal", salience="high")
    r = run("build_index.py", repo)
    assert r.returncode == 0
    index = json.loads((repo / "index.json").read_text(encoding="utf-8"))
    assert index["entries"][0]["salience"] == 1


def test_validate_error_cases(tmp_path):
    # Missing entries/ dir must fail
    r_missing = run("validate.py", tmp_path / "no-such-repo")
    assert r_missing.returncode == 1

    repo = tmp_path / "mem-err"
    (repo / "entries").mkdir(parents=True)
    (repo / "archive").mkdir(parents=True)
    _write_entry(repo, "self-rel", related=["self-rel"])
    (repo / "entries" / "bad-rel.md").write_text(
        "---\nid: bad-rel\ntype: fact\nsubject: rel:only-one\n"
        "updated: 2026-12-01\nsalience: 3\nstatus: active\n"
        "related: not-a-list\n---\n\n" + ("本文テスト。" * 10) + "\n",
        encoding="utf-8")
    r = run("validate.py", repo)
    assert r.returncode == 1
    assert "references itself" in r.stdout
    assert "related must be a list" in r.stdout
    assert "rel: subject must have 2 parties" in r.stdout


def test_validate_check_locked_detects_edit(tmp_path):
    repo = tmp_path / "mem-git"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "core-1", extra={"locked": "true", "depth": "core"})
    subprocess.run(["git", "-C", str(repo), "init"], check=True,
                   capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True,
                   capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"],
                   check=True, capture_output=True)

    ok = run("validate.py", repo, "--check-locked")
    assert ok.returncode == 0, ok.stdout

    # Mutate locked entry -> --check-locked must fail
    target = repo / "entries" / "core-1.md"
    target.write_text(target.read_text(encoding="utf-8") + "edited\n",
                      encoding="utf-8")
    bad = run("validate.py", repo, "--check-locked")
    assert bad.returncode == 1
    assert "locked entry was modified" in bad.stdout


def test_inject_mention_trigger_and_self_exclusion(tmp_path):
    repo = tmp_path / "mem-mention"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "alice-hobby", subject="user:alice",
                 body="休日はよく写真を撮っている。風景が好きだ。")
    _write_entry(repo, "rel-sa", subject="rel:self|user:alice",
                 body="最近よく話すようになって距離が縮まった。")
    assert run("build_index.py", repo).returncode == 0

    # Mentioning alice matches even though 'alice' is not in the body
    r1 = run("inject.py", repo, "--with", "user:bob", "alice", "写真")
    assert r1.returncode == 0
    assert "写真を撮っている" in r1.stdout

    # Keyword 'self' must NOT leak rel:self|user:alice when talking to bob
    r2 = run("inject.py", repo, "--with", "user:bob", "self")
    assert "距離が縮まった" not in r2.stdout


def test_inject_excludes_dropped_and_spaces_english_core(tmp_path):
    repo = tmp_path / "mem-eng"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "c1", subject="self", salience=5,
                 extra={"depth": "core"},
                 body="I live in this channel.")
    _write_entry(repo, "c2", subject="shared", salience=4,
                 extra={"depth": "core"},
                 body="Everyone here enjoys board games.")
    _write_entry(repo, "dropped-fact", subject="shared", status="dropped",
                 body="This dropped fact mentions games.")
    assert run("build_index.py", repo).returncode == 0

    r = run("inject.py", repo, "games")
    assert r.returncode == 0
    assert "I live in this channel. Everyone here enjoys board games." in r.stdout
    assert "dropped fact" not in r.stdout


def test_inject_surface_before_settled_and_related_expansion(tmp_path):
    repo = tmp_path / "mem-cap"
    (repo / "entries").mkdir(parents=True)
    for i in range(6):
        _write_entry(repo, f"settled-{i}", salience=5,
                     extra={"depth": "settled"},
                     body=f"共通語を含む settled エントリ {i} です。")
    for i in range(6):
        _write_entry(repo, f"surface-{i}", salience=2,
                     extra={"depth": "surface"},
                     body=f"共通語を含む surface エントリ {i} です。")
    assert run("build_index.py", repo).returncode == 0

    r = run("inject.py", repo, "共通語")
    assert r.returncode == 0
    # All 6 surface entries must appear before settled entries at the cap of 10
    for i in range(6):
        assert f"surface エントリ {i}" in r.stdout
    assert len(r.stdout.strip().split("\n\n")) == 10

    # 1-hop related expansion
    repo2 = tmp_path / "mem-rel-exp"
    (repo2 / "entries").mkdir(parents=True)
    _write_entry(repo2, "main-entry", related=["neighbor-entry"],
                 body="京都の宿を探している。駅近がよい。")
    _write_entry(repo2, "neighbor-entry",
                 body="新幹線の時刻表も確認しておくと安心だ。")
    assert run("build_index.py", repo2).returncode == 0
    r2 = run("inject.py", repo2, "京都")
    assert r2.returncode == 0
    assert "新幹線の時刻表" in r2.stdout


def test_find_duplicates(tmp_path):
    repo = tmp_path / "mem-dup"
    (repo / "entries").mkdir(parents=True)
    _write_entry(repo, "a", subject="user:alice",
                 body="alice は辛い物が好きだ。激辛は避けるようにしている。")
    _write_entry(repo, "b", subject="user:alice",
                 body="alice は辛い物が好きだが、激辛は避ける。")
    _write_entry(repo, "c", subject="user:bob",
                 body="bob は朝が早く、夜は22時頃に寝ることが多い。")
    r = run("find_duplicates.py", repo)
    assert r.returncode == 1
    assert "a\tb" in r.stdout
    assert "candidates=1" in r.stdout

    # Distinct entries -> exit 0
    (repo / "entries" / "b.md").unlink()
    r2 = run("find_duplicates.py", repo)
    assert r2.returncode == 0
    assert "candidates=0" in r2.stdout
