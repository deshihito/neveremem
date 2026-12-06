#!/usr/bin/env python3
"""Generate index.json and INDEX.md from entry frontmatter (SPEC.md).

Usage: python3 scripts/build_index.py <memory-repo>

Ordering is deterministic: salience descending, then updated descending,
then id. Entries under archive/ are not indexed. If total entries exceed
TOP_LIMIT (60), the top entries stay in INDEX.md and remaining entries are
spilled into per-subject sub-indexes under index/ (SPEC.md: upper index
stays resident-sized).
Standard library only.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

TOP_LIMIT = 60
DEFAULT_MAX_CHARS = 4000
PARENT_RE = re.compile(r"^[a-z0-9-]+(?:/[a-z0-9-]+)?$")


def _parse_int(val, default):
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_subject_stem(subject, used):
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", subject or "unknown").strip("._")
    if not base or base in (".", ".."):
        base = "subject"
    candidate = base
    if candidate in used and used[candidate] != subject:
        digest = hashlib.sha256(subject.encode("utf-8")).hexdigest()[:6]
        candidate = f"{base}-{digest}"
    used[candidate] = subject
    return candidate


def load_entries(root):
    entries = []
    entries_dir = root / "entries"
    if not entries_dir.is_dir():
        return entries
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        first_line = body.splitlines()[0] if body.splitlines() else ""
        related = fm.get("related", [])
        if not isinstance(related, list):
            related = []
        keywords = fm.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []
        parent_raw = fm.get("parent", "")
        parent = parent_raw if isinstance(parent_raw, str) else ""
        ttl_raw = fm.get("ttl_days")
        ttl_val = _parse_int(ttl_raw, None) if ttl_raw not in (None, "") else None
        if ttl_val is not None and ttl_val <= 0:
            ttl_val = None
        entries.append({
            "id": fm.get("id", path.stem),
            "file": f"entries/{path.name}",
            "type": fm.get("type", ""),
            "subject": fm.get("subject", ""),
            "parent": parent,
            "for": fm.get("for", ""),
            "depth": fm.get("depth", "surface"),
            "pin": str(fm.get("pin", "")).lower() == "true",
            "ttl_days": ttl_val,
            "locked": str(fm.get("locked", "")).lower() == "true",
            "updated": fm.get("updated", ""),
            "event_date": fm.get("event_date", ""),
            "salience": _parse_int(fm.get("salience"), 1),
            "status": fm.get("status", "active"),
            "keywords": keywords,
            "related": related,
            "summary": first_line[:60],
        })
    entries.sort(key=lambda e: (-e["salience"], _rev(e["updated"]), e["id"]))
    return entries


def _rev(date_str):
    # Sort updated descending via string reversal trick on ISO dates:
    # negate by mapping each char; simpler: return tuple of negative ords.
    return tuple(-ord(c) for c in date_str)


def entry_line(e, prefix=""):
    return (f"- [{e['summary']}]({prefix}{e['file']})"
            f" — {e['type']} / {e['subject']} / salience {e['salience']}")


def _clean_subindexes(index_dir):
    if index_dir.is_dir():
        for child in index_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            elif child.suffix == ".md":
                child.unlink()


def _write_hierarchy_indexes(index_dir, entries):
    """Write up to 2-level hierarchical sub-indexes for entries with `parent`."""
    domains = {}
    for e in entries:
        parent = e.get("parent", "")
        if not parent or not PARENT_RE.fullmatch(parent):
            continue
        parts = parent.split("/", 1)
        dom = parts[0]
        sub = parts[1] if len(parts) == 2 else None
        bucket = domains.setdefault(dom, {"direct": [], "subs": {}})
        if sub is None:
            bucket["direct"].append(e)
        else:
            bucket["subs"].setdefault(sub, []).append(e)

    if not domains:
        return [], set()

    index_dir.mkdir(exist_ok=True)
    top_links = []
    for dom in sorted(domains):
        bucket = domains[dom]
        direct = bucket["direct"]
        subs = bucket["subs"]
        total = len(direct) + sum(len(v) for v in subs.values())
        sub_note = f" ({len(subs)} sub)" if subs else ""
        top_links.append(
            f"- [{dom}](index/{dom}.md) — {total} entries{sub_note}")

        dlines = [f"# INDEX: {dom}", ""]
        if direct:
            dlines += [entry_line(e, prefix="../") for e in direct]
        if subs:
            if direct:
                dlines.append("")
            dlines += ["## Subdomains", ""]
            sub_dir = index_dir / dom
            sub_dir.mkdir(exist_ok=True)
            for sub in sorted(subs):
                members = subs[sub]
                dlines.append(
                    f"- [{dom}/{sub}]({dom}/{sub}.md) — {len(members)} entries")
                slines = [f"# INDEX: {dom}/{sub}", ""]
                slines += [entry_line(e, prefix="../../") for e in members]
                slines.append("")
                (sub_dir / f"{sub}.md").write_text(
                    "\n".join(slines), encoding="utf-8")
        dlines.append("")
        (index_dir / f"{dom}.md").write_text(
            "\n".join(dlines), encoding="utf-8")

    return top_links, set(domains)


def main():
    parser = argparse.ArgumentParser(
        description="Generate index.json and INDEX.md (SPEC.md).")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--top-limit", type=int, default=TOP_LIMIT,
                        help="Max entries directly in INDEX.md (default: 60)")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                        help="Char budget for top INDEX.md lines (default: 4000)")
    args = parser.parse_args()

    root = Path(args.repo)
    entries = load_entries(root)
    index_dir = root / "index"

    (root / "index.json").write_text(
        json.dumps({"entries": entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    _clean_subindexes(index_dir)
    hierarchy_links, reserved_domains = _write_hierarchy_indexes(
        index_dir, entries)

    top_entries, overflow = [], []
    used_chars = 0
    for e in entries:
        line = entry_line(e)
        within_count = len(top_entries) < args.top_limit
        within_budget = (not top_entries) or (used_chars + len(line) + 1 <= args.max_chars)
        if within_count and within_budget and not overflow:
            top_entries.append(e)
            used_chars += len(line) + 1
        else:
            overflow.append(e)

    if not overflow:
        lines = ["# INDEX", ""]
        lines += [entry_line(e) for e in top_entries]
        if hierarchy_links:
            lines += ["", "## Hierarchy", ""] + hierarchy_links
        lines.append("")
        (root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
        suffix = f" + {len(reserved_domains)} domains" if reserved_domains else ""
        print(f"indexed {len(entries)} entries, flat{suffix}")
        return 0

    groups = {}
    for e in overflow:
        if e.get("parent") and PARENT_RE.fullmatch(e["parent"]):
            continue
        groups.setdefault(e["subject"], []).append(e)

    index_dir.mkdir(exist_ok=True)
    used_stems = {d: f"__domain__:{d}" for d in reserved_domains}
    lines = ["# INDEX", ""]
    lines += [entry_line(e) for e in top_entries]
    if hierarchy_links:
        lines += ["", "## Hierarchy", ""] + hierarchy_links
    if groups:
        lines += ["", "## Overflow by subject", ""]
        for subject in sorted(groups):
            members = groups[subject]
            stem = _safe_subject_stem(subject, used_stems)
            lines.append(
                f"- [{subject}](index/{stem}.md)"
                f" — {len(members)} entries")
            glines = [f"# INDEX: {subject}", ""]
            glines += [entry_line(e, prefix="../") for e in members]
            glines.append("")
            (index_dir / f"{stem}.md").write_text(
                "\n".join(glines), encoding="utf-8")
    lines.append("")
    (root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"indexed {len(entries)} entries, top {len(top_entries)} + "
          f"{len(groups)} overflow subjects"
          + (f" + {len(reserved_domains)} domains" if reserved_domains else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
