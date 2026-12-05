#!/usr/bin/env python3
"""Generate index.json and INDEX.md from entry frontmatter (SPEC.md).

Usage: python3 scripts/build_index.py <memory-repo>

Ordering is deterministic: salience descending, then updated descending,
then id. Entries under archive/ are not indexed. If a subject has entries
and the total exceeds 60, per-subject sub-indexes are written to index/
and the top index links to them (SPEC.md: upper index stays resident-sized).
Standard library only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

TOP_LIMIT = 60


def load_entries(root):
    entries = []
    entries_dir = root / "entries"
    if not entries_dir.is_dir():
        return entries
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        first_line = body.splitlines()[0] if body.splitlines() else ""
        entries.append({
            "id": fm.get("id", path.stem),
            "file": f"entries/{path.name}",
            "type": fm.get("type", ""),
            "subject": fm.get("subject", ""),
            "for": fm.get("for", ""),
            "depth": fm.get("depth", "surface"),
            "pin": str(fm.get("pin", "")).lower() == "true",
            "ttl_days": int(fm["ttl_days"]) if str(
                fm.get("ttl_days", "")).isdigit() else None,
            "locked": str(fm.get("locked", "")).lower() == "true",
            "updated": fm.get("updated", ""),
            "salience": int(fm.get("salience", 1) or 1),
            "status": fm.get("status", "active"),
            "related": fm.get("related", []),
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


def main():
    if len(sys.argv) != 2:
        print("usage: build_index.py <memory-repo>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    entries = load_entries(root)

    (root / "index.json").write_text(
        json.dumps({"entries": entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    if len(entries) <= TOP_LIMIT:
        lines = ["# INDEX", ""]
        lines += [entry_line(e) for e in entries]
        lines.append("")
        (root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"indexed {len(entries)} entries, flat")
        return 0

    groups = {}
    for e in entries:
        groups.setdefault(e["subject"], []).append(e)
    lines = ["# INDEX", ""]
    for subject in sorted(groups):
        members = groups[subject]
        lines.append(
            f"- [{subject}](index/{subject}.md)"
            f" — {len(members)} entries")
    lines.append("")
    (root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")

    (root / "index").mkdir(exist_ok=True)
    for subject, members in sorted(groups.items()):
        glines = [f"# INDEX: {subject}", ""]
        glines += [entry_line(e, prefix="../") for e in members]
        glines.append("")
        (root / "index" / f"{subject}.md").write_text(
            "\n".join(glines), encoding="utf-8")
    print(f"indexed {len(entries)} entries, {len(groups)} subjects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
