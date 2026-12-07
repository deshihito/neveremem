"""Differential parity & SPEC.md compliance tests: Python reference vs Rust binary."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "crates" / "neveremem-rs" / "target" / "release" / "neveremem"
DEBUG_BIN = ROOT / "crates" / "neveremem-rs" / "target" / "debug" / "neveremem"


def _rust_bin() -> Path:
    if RUST_BIN.is_file():
        return RUST_BIN
    if DEBUG_BIN.is_file():
        return DEBUG_BIN
    pytest.skip("neveremem Rust binary not built (run cargo build --release)")


def run_py(cmd_args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "neveremem", *cmd_args],
        capture_output=True,
        text=True,
        cwd=str(cwd or ROOT),
    )


def run_rs(cmd_args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(_rust_bin()), *cmd_args],
        capture_output=True,
        text=True,
        cwd=str(cwd or ROOT),
    )


def assert_cli_parity(cmd_args: list[str], *, check_json: bool = False):
    py = run_py(cmd_args)
    rs = run_rs(cmd_args)
    assert rs.returncode == py.returncode, (
        f"exit code mismatch for {cmd_args}: py={py.returncode} rs={rs.returncode}\n"
        f"py stderr={py.stderr}\nrs stderr={rs.stderr}"
    )
    if check_json and py.stdout.strip():
        assert json.loads(rs.stdout) == json.loads(py.stdout), (
            f"JSON mismatch for {cmd_args}\nPY:\n{py.stdout}\nRS:\n{rs.stdout}"
        )
    else:
        assert rs.stdout == py.stdout, (
            f"stdout mismatch for {cmd_args}\n--- PY ---\n{py.stdout}\n--- RS ---\n{rs.stdout}"
        )
    return py, rs


def snapshot_tree(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            out[rel] = p.read_text(encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 1. Bundled examples parity (validate, index, duplicates, ls, search, get, inject, prepare)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("example", ["examples/mini", "examples/multi", "examples/persona"])
def test_examples_validate_and_duplicates_parity(example):
    ex_path = str(ROOT / example)
    assert_cli_parity(["validate", ex_path])
    assert_cli_parity(["duplicates", ex_path])
    assert_cli_parity(["duplicates", ex_path, "--cross-subject"])


@pytest.mark.parametrize("example", ["examples/mini", "examples/multi", "examples/persona"])
def test_examples_index_build_parity(example, tmp_path):
    py_repo = tmp_path / "py"
    rs_repo = tmp_path / "rs"
    shutil.copytree(ROOT / example, py_repo)
    shutil.copytree(ROOT / example, rs_repo)

    py = run_py(["index", str(py_repo)])
    rs = run_rs(["index", str(rs_repo)])
    assert rs.returncode == py.returncode == 0
    assert rs.stdout == py.stdout
    assert snapshot_tree(rs_repo) == snapshot_tree(py_repo)


def test_examples_inject_parity():
    mini = str(ROOT / "examples/mini")
    multi = str(ROOT / "examples/multi")
    persona = str(ROOT / "examples/persona")

    cases = [
        ["inject", mini, "--today", "2026-04-17", "コーヒー"],
        ["inject", mini, "--today", "2026-04-17", "--query", "朝のコーヒーについて教えて"],
        ["inject", mini, "--today", "2026-04-17", "--profile", "agent", "--query", "朝のコーヒーについて教えて"],
        ["inject", mini, "--today", "2026-04-17", "--scoring", "legacy", "--query", "コーヒー"],
        ["inject", mini, "--today", "2026-04-17", "--depth-mode", "hard", "--query", "コーヒー"],
        ["inject", multi, "--today", "2026-04-17", "--with", "person:alice", "--query", "最近どう"],
        ["inject", multi, "--today", "2026-04-17", "--with", "person:bob", "--query", "aliceについて"],
        ["inject", persona, "--today", "2026-04-17"],
        ["inject", persona, "--today", "2026-04-17", "--query", "約束"],
    ]
    for args in cases:
        py, rs = assert_cli_parity(args)
        # SPEC.md invariant: frontmatter must NEVER appear in inject output
        assert "\n---\n" not in rs.stdout
        assert not rs.stdout.startswith("---\n")
        assert "salience:" not in rs.stdout
        assert "status:" not in rs.stdout


def test_examples_browse_and_prepare_parity():
    mini = str(ROOT / "examples/mini")
    assert_cli_parity(["ls", mini])
    assert_cli_parity(["ls", mini, "--json"], check_json=True)
    assert_cli_parity(["search", mini, "コーヒー"])
    assert_cli_parity(["search", mini, "コーヒー", "--json"], check_json=True)
    assert_cli_parity(["prepare", mini, "--text", "朝はブラックコーヒーを飲む"])
    assert_cli_parity(["prepare", mini, "--text", "朝はブラックコーヒーを飲む", "--json"], check_json=True)


# ---------------------------------------------------------------------------
# 2. Rich synthetic repo: hierarchy, keywords, temporal, archive, fatrag, decay, gate
# ---------------------------------------------------------------------------

def _make_rich_repo(repo: Path):
    (repo / "entries").mkdir(parents=True)
    (repo / "archive").mkdir(parents=True)

    entries = {
        "core-id": """---
id: core-id
type: fact
subject: self
depth: core
updated: 2026-04-01
salience: 5
status: active
locked: true
related: []
---
私は落ち着いた研究者だ。""",
        "core-style": """---
id: core-style
type: fact
subject: self
depth: core
updated: 2026-04-01
salience: 4
status: active
related: []
---
簡潔で誠実に話す。""",
        "e-pin": """---
id: e-pin
type: fact
subject: shared
depth: surface
updated: 2026-04-10
salience: 4
status: active
pin: true
related: []
---
重要な前提を常に覚えている。""",
        "e-intent": """---
id: e-intent
type: intention
subject: self
depth: surface
updated: 2026-04-10
salience: 3
status: active
related: []
---
次の週末に京都の美術館へ行くつもりでいる。""",
        "e-expired": """---
id: e-expired
type: episode
subject: shared
depth: surface
updated: 2026-01-01
salience: 5
status: active
ttl_days: 7
related: []
---
期限切れのイベントは絶対に注入されてはいけない。""",
        "e-work-1": """---
id: e-work-1
type: fact
subject: project:apollo
parent: work/apollo
depth: surface
updated: 2026-04-12
event_date: 2026-03-15
salience: 4
status: active
keywords: [telemetry, propulsion]
related: [e-work-2]
---
Apollo telemetry migration completed on 2026-03-15 with Dr. Tanaka.
User: We switched our Apollo telemetry pipeline to Rust last month.
Assistant: That sounds like a solid performance upgrade for Apollo.
User: Yes, latency dropped from 120ms to 8ms immediately.""",
        "e-work-2": """---
id: e-work-2
type: episode
subject: project:apollo
parent: work/apollo
depth: settled
updated: 2026-04-14
event_date: 2026-04-02
salience: 3
status: active
keywords: [benchmark]
related: []
---
Follow-up benchmark for Apollo ran on April 2, 2026 with Dr. Tanaka and confirmed zero regressions.""",
        "e-jp-dialogue": """---
id: e-jp-dialogue
type: episode
subject: user
parent: life/hobby
depth: surface
updated: 2026-04-15
salience: 3
status: active
related: []
---
ユーザー：最近、鎌倉の古民家カフェで焙煎された深煎りコーヒーにハマっているんだ。酸味が少なくて香り高い豆が好き。
アシスタント：素敵ですね！鎌倉には自家焙煎の美味しいお店がたくさんありますよね。他にもおすすめの抽出方法やミルについて長々と解説すると、まず温度は88度くらいが理想的で、蒸らし時間は30秒、お湯は中心から円を描くように注ぎます。さらに豆の挽き目は中細挽きにすると甘みが引き立ちます。
ユーザー：週末はいつもネルドリップで淹れているよ。
アシスタント：ネルドリップは口当たりがまろやかになって最高ですね。
ユーザー：あと来月は京都のイノダコーヒにも行ってみたい。
アシスタント：京都の老舗喫茶店巡りも楽しそうですね。
ユーザー：おすすめの喫茶店があったら教えて。
アシスタント：それなら六曜社珈琲店とフランソア喫茶室がおすすめです。特に六曜社のドーナツとブレンドは名物ですよ。
ユーザー：ありがとう、メモしておくよ！""",
        "e-old-ep": """---
id: e-old-ep
type: episode
subject: shared
depth: surface
updated: 2025-12-01
salience: 2
status: active
related: []
---
Very old episode that should decay.""",
        "e-old-fact": """---
id: e-old-fact
type: fact
subject: shared
depth: surface
updated: 2025-11-01
salience: 3
status: active
related: []
---
Old fact that should decay after 90 days.""",
    }
    for eid, content in entries.items():
        (repo / "entries" / f"{eid}.md").write_text(content + "\n", encoding="utf-8")

    (repo / "archive" / "arch-1.md").write_text("""---
id: arch-1
type: episode
subject: shared
depth: settled
updated: 2025-05-01
event_date: 2025-05-01
salience: 2
status: archived
---
Ancient submarine expedition to Mariana Trench in May 2025.
""", encoding="utf-8")


def test_rich_repo_full_parity(tmp_path):
    py_repo = tmp_path / "py"
    rs_repo = tmp_path / "rs"
    _make_rich_repo(py_repo)
    _make_rich_repo(rs_repo)

    # 1. validate
    assert run_py(["validate", str(py_repo)]).stdout == run_rs(["validate", str(rs_repo)]).stdout

    # 2. index (including hierarchical index/work.md, index/work/apollo.md, index/life.md, index/life/hobby.md)
    py_idx = run_py(["index", str(py_repo)])
    rs_idx = run_rs(["index", str(rs_repo)])
    assert py_idx.returncode == rs_idx.returncode == 0
    assert rs_idx.stdout == py_idx.stdout
    assert snapshot_tree(rs_repo) == snapshot_tree(py_repo)

    # 3. browse: ls, search, get
    for args in [
        ["ls", str(py_repo)],
        ["ls", str(py_repo), "--json"],
        ["ls", str(py_repo), "--parent", "work"],
        ["ls", str(py_repo), "--parent", "work/apollo", "--json"],
        ["search", str(py_repo), "Apollo telemetry", "--json"],
        ["search", str(py_repo), "Apollo telemetry", "--parent", "work", "--prf"],
        ["search", str(py_repo), "Mariana Trench", "--include-archive", "--json"],
        ["get", str(py_repo), "e-work-1", "e-work-2", "--with-related"],
        ["get", str(py_repo), "e-work-1", "--json"],
        ["get", str(py_repo), "archive:arch-1"],
        ["get", str(py_repo), "../secret"],
    ]:
        rs_args = [a.replace(str(py_repo), str(rs_repo)) for a in args]
        py = run_py(args)
        rs = run_rs(rs_args)
        assert rs.returncode == py.returncode, f"rc mismatch {args}"
        if "--json" in args and py.stdout.strip():
            assert json.loads(rs.stdout) == json.loads(py.stdout), f"json mismatch {args}"
        else:
            assert rs.stdout == py.stdout, f"stdout mismatch {args}\nPY:\n{py.stdout}\nRS:\n{rs.stdout}"

    # 4. inject: roleplay, agent, passage packing, Japanese dialogue roles, temporal, archive fallback, submodular
    inject_cases = [
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "agent", "--query", "When did Apollo telemetry migration happen?"],
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "agent", "--submodular", "--query", "Apollo telemetry and benchmark with Dr. Tanaka"],
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "agent", "--max-tokens", "300", "--query", "私が鎌倉でハマっているコーヒーの淹れ方は？"],
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "agent", "--max-tokens", "300", "--query", "前にあなたがおすすめしてくれた京都の喫茶店は？"],
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "agent", "--query", "Mariana Trench submarine"],
        ["inject", "{R}", "--today", "2026-04-17", "--profile", "roleplay", "--query", "telemetri"],  # fuzzy typo
        ["inject", "{R}", "--today", "2026-04-17", "--match", "all", "apollo", "rust"],
        ["inject", "{R}", "--today", "2026-04-17", "--no-prf", "--no-temporal-boost", "--hops", "1", "--query", "Apollo"],
    ]
    for tpl in inject_cases:
        py_args = [a.replace("{R}", str(py_repo)) for a in tpl]
        rs_args = [a.replace("{R}", str(rs_repo)) for a in tpl]
        py = run_py(py_args)
        rs = run_rs(rs_args)
        assert rs.returncode == py.returncode, f"rc mismatch {tpl}"
        assert rs.stdout == py.stdout, f"inject mismatch {tpl}\n--- PY ---\n{py.stdout}\n--- RS ---\n{rs.stdout}"
        # SPEC.md checks
        assert "期限切れのイベントは絶対に注入されてはいけない" not in rs.stdout
        assert "私は落ち着いた研究者だ。簡潔で誠実に話す。" in rs.stdout
        assert "---\n" not in rs.stdout

    # 5. decay dry-run and real run
    py_dry = run_py(["decay", str(py_repo), "--today", "2026-04-17", "--dry-run"])
    rs_dry = run_rs(["decay", str(rs_repo), "--today", "2026-04-17", "--dry-run"])
    assert rs_dry.returncode == py_dry.returncode == 0
    assert rs_dry.stdout == py_dry.stdout

    py_dec = run_py(["decay", str(py_repo), "--today", "2026-04-17"])
    rs_dec = run_rs(["decay", str(rs_repo), "--today", "2026-04-17"])
    assert rs_dec.returncode == py_dec.returncode == 0
    assert rs_dec.stdout == py_dec.stdout
    assert snapshot_tree(rs_repo) == snapshot_tree(py_repo)


def test_gate_auto_link_and_fatrag_parity(tmp_path):
    py_repo = tmp_path / "py"
    rs_repo = tmp_path / "rs"
    _make_rich_repo(py_repo)
    _make_rich_repo(rs_repo)

    # gate with --auto-link-related
    py_g = run_py(["gate", str(py_repo), "--auto-link-related"])
    rs_g = run_rs(["gate", str(rs_repo), "--auto-link-related"])
    assert rs_g.returncode == py_g.returncode == 0
    assert rs_g.stdout == py_g.stdout
    assert snapshot_tree(rs_repo) == snapshot_tree(py_repo)

    # fatrag pack injection + classification filter
    fatrag_dir = tmp_path / "fatrag"
    (fatrag_dir / "packs").mkdir(parents=True)
    (fatrag_dir / "packs" / "pub.md").write_text("---\ntitle: Public Guide\n---\nPublic knowledge body.\n", encoding="utf-8")
    (fatrag_dir / "packs" / "sec.md").write_text("---\ntitle: Secret Guide\n---\nSecret knowledge body.\n", encoding="utf-8")
    (fatrag_dir / "index.json").write_text(json.dumps({
        "packs": [
            {"file": "packs/pub.md", "title": "Public Guide", "keywords": ["apollo"], "classification": "public"},
            {"file": "packs/sec.md", "title": "Secret Guide", "keywords": ["apollo"], "classification": "confidential"},
        ]
    }), encoding="utf-8")

    py_f = run_py(["inject", str(py_repo), "--today", "2026-04-17", "--fatrag", str(fatrag_dir), "--max-classification", "internal", "apollo"])
    rs_f = run_rs(["inject", str(rs_repo), "--today", "2026-04-17", "--fatrag", str(fatrag_dir), "--max-classification", "internal", "apollo"])
    assert rs_f.returncode == py_f.returncode == 0
    assert rs_f.stdout == py_f.stdout
    assert "Public knowledge body." in rs_f.stdout
    assert "Secret knowledge body." not in rs_f.stdout


def test_validate_error_cases_parity(tmp_path):
    bad = tmp_path / "bad_repo"
    (bad / "entries").mkdir(parents=True)
    (bad / "entries" / "wrong-name.md").write_text("""---
id: mismatch-id
type: unknown_type
subject: self
depth: invalid_depth
updated: not-a-date
event_date: 2026-99-99
salience: 9
status: bogus
parent: Bad/Parent!
ttl_days: -5
pin: maybe
related: [mismatch-id, nonexistent-id]
---
""", encoding="utf-8")

    py = run_py(["validate", str(bad)])
    rs = run_rs(["validate", str(bad)])
    assert py.returncode == rs.returncode == 1
    assert "FAIL:" in rs.stdout
    assert rs.stdout == py.stdout


def test_git_gate_locked_and_rollback_parity(tmp_path):
    """Verify validate --check-locked, gate --rollback, and gate --commit match Python."""
    for impl, runner in [("py", run_py), ("rs", run_rs)]:
        repo = tmp_path / impl
        _make_rich_repo(repo)
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

        # Modify locked entry -> --check-locked must fail
        locked_file = repo / "entries" / "core-id.md"
        locked_file.write_text(locked_file.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
        res = runner(["gate", str(repo), "--check-locked", "--rollback"])
        assert res.returncode == 1
        assert "tampered" not in locked_file.read_text(encoding="utf-8")

        # Clean gate --commit succeeds
        res2 = runner(["gate", str(repo), "--check-locked", "--commit", "consolidate"])
        assert res2.returncode == 0
        assert (repo / "index.json").is_file()
        assert (repo / "INDEX.md").is_file()
