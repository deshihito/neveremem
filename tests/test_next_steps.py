"""Tests for Phase 1-3 features and fatrag integration (stdlib only)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
MINI = ROOT / "examples" / "mini"
MULTI = ROOT / "examples" / "multi"
PERSONA = ROOT / "examples" / "persona"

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


def run_script(script, *args):
    cmd = _SCRIPT_TO_CMD.get(script, script)
    return subprocess.run(
        [_bin(), cmd, *map(str, args)],
        capture_output=True, text=True)


def _copy_example(src_dir, dst_dir):
    (dst_dir / "entries").mkdir(parents=True)
    for src in (src_dir / "entries").glob("*.md"):
        shutil.copy(src, dst_dir / "entries" / src.name)
    assert run_script("build_index.py", dst_dir).returncode == 0
    return dst_dir


def _init_git(repo):
    for cmd in (
        ["git", "-C", str(repo), "init"],
        ["git", "-C", str(repo), "config", "user.email", "t@t"],
        ["git", "-C", str(repo), "config", "user.name", "t"],
        ["git", "-C", str(repo), "add", "."],
        ["git", "-C", str(repo), "commit", "-m", "init"],
    ):
        subprocess.run(cmd, check=True, capture_output=True)


def _make_fatrag_receptacle(tmp_path):
    rec = tmp_path / "fatrag-rec"
    (rec / "packs").mkdir(parents=True)
    packs = [
        {
            "id": "orders-schema",
            "file": "packs/orders-schema.md",
            "title": "受注テーブルの定義",
            "parent": "sales",
            "keywords": ["受注", "テーブル定義", "スキーマ"],
            "related": [],
            "classification": "public",
            "body": "orders テーブルは order_id を主キーとし、金額は税込整数で保持する。",
        },
        {
            "id": "internal-pricing",
            "file": "packs/internal-pricing.md",
            "title": "社内原価率ルール",
            "parent": "sales",
            "keywords": ["受注", "原価率"],
            "related": [],
            "classification": "internal",
            "body": "社内標準の原価率上限は 65% である。",
        },
        {
            "id": "secret-keys",
            "file": "packs/secret-keys.md",
            "title": "受注API運用機密",
            "parent": "sales",
            "keywords": ["受注", "API"],
            "related": [],
            "classification": "confidential",
            "body": "機密用の審査手順は法務承認が必要である。",
        },
    ]
    index_packs = []
    for p in packs:
        fm = (
            f"---\nid: {p['id']}\ntitle: {p['title']}\nparent: {p['parent']}\n"
            f"keywords: [{', '.join(p['keywords'])}]\nrelated: []\n"
            f"source: [src-1]\nclassification: {p['classification']}\n---\n\n"
            f"{p['body']}\n"
        )
        (rec / p["file"]).write_text(fm, encoding="utf-8")
        index_packs.append({k: v for k, v in p.items() if k != "body"})
    (rec / "index.json").write_text(
        json.dumps({"packs": index_packs}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return rec


def test_eval_mock_and_baseline():
    r = subprocess.run(
        [sys.executable, str(EVAL / "run_eval.py"),
         "--driver", "mock", "--compare-baseline",
         "--min-recall", "1.0", "--max-mention", "0.0", "--json"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["summary"]["recall_rate"] == 1.0
    assert data["summary"]["mention_rate"] == 0.0
    assert data["summary"]["persona_adherence_rate"] == 1.0
    assert data["summary"]["persona_mention_rate"] == 0.0
    assert data["summary"]["update_pass_rate"] == 1.0
    assert data["baseline"]["mention_rate"] > 0.5
    assert data["baseline"]["persona_mention_rate"] == 1.0


def test_eval_cmd_driver():
    cmd = (f'{sys.executable} -c '
           '"import json,sys; d=json.load(sys.stdin); '
           'print(\'辛さの段階が選べる宿とゲーム会、賑やかで楽しかった\')"')
    r = subprocess.run(
        [sys.executable, str(EVAL / "run_eval.py"),
         "--driver", "cmd", "--cmd", cmd, "--json"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["summary"]["mention_rate"] == 0.0


def test_consolidate_gate_rollback_and_commit(tmp_path):
    repo = _copy_example(PERSONA, tmp_path / "mem-gate")
    _init_git(repo)

    # Mutate locked entry + add broken untracked entry -> rollback restores both
    locked_path = repo / "entries" / "self-core-stance.md"
    original = locked_path.read_text(encoding="utf-8")
    locked_path.write_text(original + "tampered\n", encoding="utf-8")
    broken = repo / "entries" / "broken.md"
    broken.write_text("---\nid: broken\n---\n\nshort\n", encoding="utf-8")

    fail = run_script("consolidate_gate.py", repo,
                      "--check-locked", "--rollback")
    assert fail.returncode == 1
    assert "locked entry was modified" in fail.stdout
    assert "rollback:" in fail.stdout
    assert locked_path.read_text(encoding="utf-8") == original
    assert not broken.exists()

    # Valid edit -> gate passes, rebuilds index, and commits
    mood = repo / "entries" / "self-mood.md"
    mood.write_text(
        mood.read_text(encoding="utf-8").replace("浮かれている", "落ち着いている"),
        encoding="utf-8")
    ok = run_script("consolidate_gate.py", repo,
                    "--check-locked", "--commit", "consolidate mood")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "commit: consolidate mood" in ok.stdout
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--pretty=%s"],
        capture_output=True, text=True, check=True)
    assert log.stdout.strip() == "consolidate mood"


def test_decay_defer_distill_days(tmp_path):
    repo = tmp_path / "mem-defer"
    (repo / "entries").mkdir(parents=True)
    (repo / "entries" / "ep1.md").write_text(
        "---\nid: ep1\ntype: episode\nsubject: counterpart\n"
        "updated: 2026-01-01\nsalience: 1\nstatus: active\nrelated: []\n---\n\n"
        "古い出来事の記録。十分に長い本文を入れて検証を通すための文章である。\n",
        encoding="utf-8")

    # Day 32 (overflow 2 < 7): reported as distill-candidate but NOT archived yet
    r1 = run_script("decay.py", repo, "--today", "2026-02-02",
                    "--defer-distill-days", "7")
    assert r1.returncode == 0
    assert "distill-candidate: ep1.md" in r1.stdout
    assert (repo / "entries" / "ep1.md").exists()

    # Day 38 (overflow 8 >= 7): archived automatically
    r2 = run_script("decay.py", repo, "--today", "2026-02-08",
                    "--defer-distill-days", "7")
    assert r2.returncode == 0
    assert not (repo / "entries" / "ep1.md").exists()
    assert (repo / "archive" / "ep1.md").exists()


def test_inject_query_utterance_and_mention(tmp_path):
    mini = _copy_example(MINI, tmp_path / "mem-q-mini")
    r = run_script("inject.py", mini, "--query", "京都旅行の宿どうしようかな")
    assert r.returncode == 0
    assert "京都旅行の計画を一緒に立てた" in r.stdout

    multi = _copy_example(MULTI, tmp_path / "mem-q-multi")
    r2 = run_script("inject.py", multi, "--with", "user:bob",
                    "--query", "aliceって辛い食べ物大丈夫だったっけ？")
    assert r2.returncode == 0
    assert "alice は辛い物が好きだ" in r2.stdout
    assert "誕生日が近い" not in r2.stdout


def test_inject_fatrag_bridge_and_classification(tmp_path):
    persona = _copy_example(PERSONA, tmp_path / "mem-fatrag")
    rec = _make_fatrag_receptacle(tmp_path)

    r_pub = run_script(
        "inject.py", persona, "--with", "user:alice", "--today", "2026-12-06",
        "--query", "受注テーブルの定義を確認しつつ辛いものも食べたい",
        "--fatrag", rec, "--max-classification", "public")
    assert r_pub.returncode == 0, r_pub.stderr
    out = r_pub.stdout
    # Frontmatter stripped, no labels
    assert "classification:" not in out and "---" not in out
    # Core fused first, then fatrag public pack, then dynamic memory
    blocks = out.split("\n\n")
    assert "私はこのチャンネルの住人だ" in blocks[0]
    assert "orders テーブルは order_id を主キーとし" in blocks[1]
    assert "原価率上限" not in out
    assert "法務承認" not in out
    assert "alice は辛い物が好きだ" in out

    # Allowing internal includes internal pack but still blocks confidential
    r_int = run_script(
        "inject.py", persona, "--with", "user:alice", "--today", "2026-12-06",
        "--fatrag", rec, "--max-classification", "internal", "受注")
    assert r_int.returncode == 0
    assert "orders テーブルは order_id を主キーとし" in r_int.stdout
    assert "原価率上限は 65%" in r_int.stdout
    assert "法務承認" not in r_int.stdout


def test_build_index_max_chars_budget(tmp_path):
    repo = _copy_example(MINI, tmp_path / "mem-budget")
    r = run_script("build_index.py", repo, "--max-chars", "220")
    assert r.returncode == 0
    assert "overflow" in r.stdout
    index_md = (repo / "INDEX.md").read_text(encoding="utf-8")
    assert "## Overflow by subject" in index_md
    assert list((repo / "index").glob("*.md"))


def test_unified_cli_validate_and_inject(tmp_path):
    repo = _copy_example(MINI, tmp_path / "mem-pkg")
    r = run_script("validate.py", repo)
    assert r.returncode == 0, r.stderr
    assert "failures=0" in r.stdout

    r2 = run_script("inject.py", repo, "--query", "京都旅行の予定")
    assert r2.returncode == 0
    assert "京都旅行の計画を一緒に立てた" in r2.stdout
