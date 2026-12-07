"""Tests for fatrag-inspired structure in neveremem:
- Optional `keywords` OR-boost in BM25 retrieval (frontmatter stripped on inject)
- Optional `parent` 2-level hierarchical sub-indexes in build_index.py
- Progressive agent-mode browsing CLI (`ls / search / get`) and Python API
"""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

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


def run_script(name, *args):
    if name == "browse.py":
        return subprocess.run(
            [_bin(), *map(str, args)],
            capture_output=True, text=True,
        )
    cmd = _SCRIPT_TO_CMD.get(name, name)
    return subprocess.run(
        [_bin(), cmd, *map(str, args)],
        capture_output=True, text=True,
    )


def write_entry(repo, eid, body, *, etype="fact", subject="caroline",
                updated="2026-12-06", salience=3, status="active",
                related=(), parent=None, keywords=None, event_date=None,
                archive=False):
    target_dir = repo / ("archive" if archive else "entries")
    target_dir.mkdir(parents=True, exist_ok=True)
    rel = ", ".join(related)
    lines = [
        "---",
        f"id: {eid}",
        f"type: {etype}",
        f"subject: {subject}",
    ]
    if parent is not None:
        lines.append(f"parent: {parent}")
    lines.append(f"updated: {updated}")
    if event_date is not None:
        lines.append(f"event_date: {event_date}")
    lines += [
        f"salience: {salience}",
        f"status: {status}",
    ]
    if keywords is not None:
        if isinstance(keywords, list):
            lines.append(f"keywords: [{', '.join(keywords)}]")
        else:
            lines.append(f"keywords: {keywords}")
    lines += [
        f"related: [{rel}]",
        "---",
        "",
        body,
        "",
    ]
    (target_dir / f"{eid}.md").write_text("\n".join(lines), encoding="utf-8")


def test_validate_parent_and_keywords(tmp_path):
    write_entry(
        tmp_path, "valid-entry",
        "Caroline spends weekends hiking along alpine ridge trails near Zurich.",
        parent="caroline/hobbies",
        keywords=["outdoor", "nature", "weekend"],
    )
    res = run_script("validate.py", tmp_path)
    assert res.returncode == 0, res.stdout

    write_entry(
        tmp_path, "bad-parent",
        "Entry with an invalid hierarchical parent path containing traversal.",
        parent="../escape",
    )
    res_bad = run_script("validate.py", tmp_path)
    assert res_bad.returncode == 1
    assert "parent '../escape'" in res_bad.stdout
    (tmp_path / "entries" / "bad-parent.md").unlink()

    write_entry(
        tmp_path, "bad-depth",
        "Entry with a three-segment parent path exceeding maximum two levels.",
        parent="a/b/c",
    )
    res_depth = run_script("validate.py", tmp_path)
    assert res_depth.returncode == 1
    assert "parent 'a/b/c'" in res_depth.stdout
    (tmp_path / "entries" / "bad-depth.md").unlink()

    write_entry(
        tmp_path, "bad-kw",
        "Entry whose keywords field is a plain scalar instead of an inline list.",
        keywords="outdoor",
    )
    res_kw = run_script("validate.py", tmp_path)
    assert res_kw.returncode == 1
    assert "keywords must be a list" in res_kw.stdout


def test_build_index_two_level_parent_hierarchy(tmp_path):
    write_entry(
        tmp_path, "caroline-profile",
        "Caroline is a botanist based in Zurich working on alpine ecosystems.",
        parent="caroline",
        keywords=["botany", "zurich"],
    )
    write_entry(
        tmp_path, "caroline-hiking",
        "Caroline spends weekends hiking along mountain trails near Zurich.",
        parent="caroline/hobbies",
        keywords=["outdoor", "nature"],
    )
    write_entry(
        tmp_path, "caroline-ceramic",
        "Caroline throws stoneware bowls at a neighborhood pottery studio.",
        parent="caroline/hobbies",
        keywords=["craft", "pottery"],
    )

    res = run_script("build_index.py", tmp_path)
    assert res.returncode == 0, res.stderr

    index_md = (tmp_path / "INDEX.md").read_text(encoding="utf-8")
    assert "## Hierarchy" in index_md
    assert "[caroline](index/caroline.md)" in index_md

    dom_md = (tmp_path / "index" / "caroline.md").read_text(encoding="utf-8")
    assert "../entries/caroline-profile.md" in dom_md
    assert "[caroline/hobbies](caroline/hobbies.md)" in dom_md

    sub_md = (tmp_path / "index" / "caroline" / "hobbies.md").read_text(encoding="utf-8")
    assert "../../entries/caroline-hiking.md" in sub_md
    assert "../../entries/caroline-ceramic.md" in sub_md

    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in data["entries"]}
    assert by_id["caroline-hiking"]["parent"] == "caroline/hobbies"
    assert by_id["caroline-hiking"]["keywords"] == ["outdoor", "nature"]

    # Removing parent entries cleans stale hierarchical sub-indexes on rebuild
    for p in (tmp_path / "entries").glob("*.md"):
        p.unlink()
    write_entry(
        tmp_path, "plain-entry",
        "A flat entry without any parent field preserves flat INDEX.md output.",
    )
    assert run_script("build_index.py", tmp_path).returncode == 0
    assert "## Hierarchy" not in (tmp_path / "INDEX.md").read_text(encoding="utf-8")
    assert not (tmp_path / "index" / "caroline").exists()


def test_keywords_or_boost_bridges_vocab_gap_without_hurting_body_bm25(tmp_path):
    write_entry(
        tmp_path, "hiking-fact",
        "Caroline spends weekends hiking along steep granite ridges in the Alps.",
        parent="caroline/hobbies",
        keywords=["outdoor", "nature", "recreation"],
    )
    write_entry(
        tmp_path, "violin-fact",
        "Marcus practices baroque violin concertos every Tuesday evening at home.",
        subject="marcus",
        parent="marcus/music",
    )
    assert run_script("build_index.py", tmp_path).returncode == 0

    # Vocabulary gap: query uses "outdoor nature" (not in body) -> rescued by keywords OR-boost
    res_gap = run_script(
        "inject.py", tmp_path, "--profile", "agent",
        "--query", "What outdoor nature recreation does Caroline enjoy?",
    )
    assert res_gap.returncode == 0
    assert "steep granite ridges in the Alps" in res_gap.stdout
    # Frontmatter and keywords must never leak into injected text
    assert "keywords:" not in res_gap.stdout
    assert "parent:" not in res_gap.stdout
    assert "outdoor" not in res_gap.stdout

    # Body-only BM25 without any keywords still matches (never AND substring)
    res_body = run_script(
        "inject.py", tmp_path, "--profile", "agent",
        "--query", "Who plays baroque violin concertos on Tuesday?",
    )
    assert res_body.returncode == 0
    assert "baroque violin concertos" in res_body.stdout


def test_generic_keywords_cannot_hijack_strong_body_bm25_in_tight_token_budget(tmp_path):
    """Generic keywords on distractors must not evict a strong body BM25 hit under agent max_tokens."""
    write_entry(
        tmp_path, "target-telescope",
        "Caroline bought a refractor telescope at the Zurich observatory auction.",
        keywords=["caroline", "zurich"],
    )
    for i in range(4):
        write_entry(
            tmp_path, f"distractor-{i}",
            f"Caroline chatted with friends about weekend weather and coffee shop pastries number {i}.",
            keywords=["caroline", "weekend", "friends", "coffee", "plans", "chat", "auction"],
        )
    assert run_script("build_index.py", tmp_path).returncode == 0

    # Tight budget (~1 entry) in agent profile: strong body match ("refractor telescope observatory auction")
    # must beat distractors that only share generic/noisy keywords.
    res = run_script(
        "inject.py", tmp_path, "--profile", "agent",
        "--max-tokens", "25", "--max-related", "1",
        "--query", "What did Caroline buy at the Zurich observatory auction?",
    )
    assert res.returncode == 0
    assert "refractor telescope" in res.stdout


def test_browse_ls_search_get_cli(tmp_path):
    write_entry(
        tmp_path, "hiking-fact",
        "Caroline spends weekends hiking along steep granite ridges in the Alps.",
        parent="caroline/hobbies",
        keywords=["outdoor", "nature"],
        related=["alps-trip"],
        event_date="2023-07-14",
    )
    write_entry(
        tmp_path, "alps-trip",
        "Caroline climbed Mount Pilatus with her sister in July 2023.",
        etype="episode",
        parent="caroline/trips",
        event_date="2023-07-14",
    )
    write_entry(
        tmp_path, "old-camping",
        "Caroline camped beside Lake Geneva during summer 2021 with college friends.",
        etype="episode",
        parent="caroline/trips",
        keywords=["outdoor", "camping"],
        event_date="2021-08-03",
        archive=True,
    )
    assert run_script("build_index.py", tmp_path).returncode == 0

    # ls (top-level and subtree)
    r = run_script("ls", tmp_path, "--json")
    assert r.returncode == 0
    ls_top = json.loads(r.stdout)
    assert ls_top["total"] == 2
    assert ls_top["domains"] == [{"domain": "caroline", "count": 2}]

    r = run_script("ls", tmp_path, "--parent", "caroline/hobbies", "--json")
    assert r.returncode == 0
    ls_sub = json.loads(r.stdout)
    assert [e["id"] for e in ls_sub["entries"]] == ["hiking-fact"]

    # search with parent filter & keywords OR-boost (returns metadata only, not full body)
    r = run_script("search", tmp_path, "outdoor nature", "--parent", "caroline/hobbies", "--json")
    assert r.returncode == 0
    hits = json.loads(r.stdout)
    assert len(hits) == 1
    assert hits[0]["id"] == "hiking-fact"
    assert "body" not in hits[0]

    # search with archive included
    r = run_script("search", tmp_path, "Lake Geneva camping", "--parent", "caroline/trips", "--include-archive", "--json")
    assert r.returncode == 0
    arch_hits = json.loads(r.stdout)
    assert any(h["id"] == "archive:old-camping" for h in arch_hits)

    # get strips frontmatter completely and supports --with-related
    r = run_script("get", tmp_path, "hiking-fact", "--with-related")
    assert r.returncode == 0
    assert "steep granite ridges in the Alps" in r.stdout
    assert "[related: alps-trip]" in r.stdout
    assert "keywords:" not in r.stdout
    assert "---" not in r.stdout

    # get rejects path traversal
    r_bad = run_script("get", tmp_path, "../index")
    assert r_bad.returncode == 1
    assert "not found" in r_bad.stderr

    # search plain text output
    cli_res = run_script("search", tmp_path, "Pilatus")
    assert cli_res.returncode == 0
    assert "alps-trip" in cli_res.stdout
