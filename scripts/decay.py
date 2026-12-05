#!/usr/bin/env python3
"""Apply decay and archival rules (SPEC.md: 減衰と退避). Deterministic.

Usage: python3 scripts/decay.py <memory-repo> [--today YYYY-MM-DD]
           [--dry-run]

Rules (days since `updated`, untouched entries only - this script is the
only writer here, so age is measured from `updated`):
- any type: ttl_days passed -> move to archive/.
- episode: salience -1 per full 30 days; at 0 or below, move to archive/.
- fact: salience -1 per full 90 days, floor 1. Facts are never archived
  by age alone.
- intention: status done/dropped -> move to archive/ immediately.
- depth: fact/episode at surface depth settle after 30 days untouched
  (depth -> settled; salience, i.e. how strongly it acts, is unchanged -
  only how readily it surfaces drops).
- locked entries are never touched.
Archived files keep their file names. After a real run, re-run
build_index.py to refresh the index.

Exit codes: 0 = ok, 2 = usage error.
Standard library only.
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry, dump_entry


def main():
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    today = date.today()
    if "--today" in args:
        i = args.index("--today")
        try:
            today = date.fromisoformat(args[i + 1])
        except (IndexError, ValueError):
            print("error: --today needs YYYY-MM-DD", file=sys.stderr)
            return 2
        args = args[:i] + args[i + 2:]
    if len(args) != 1:
        print("usage: decay.py <memory-repo> [--today D] [--dry-run]",
              file=sys.stderr)
        return 2
    root = Path(args[0])
    entries_dir = root / "entries"
    archive_dir = root / "archive"

    changed, archived, kept = [], [], 0
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        if str(fm.get("locked", "")).lower() == "true":
            kept += 1
            continue
        etype = fm.get("type", "")
        status = fm.get("status", "active")
        try:
            updated = date.fromisoformat(str(fm.get("updated", "")))
            salience = int(fm.get("salience", 1))
        except ValueError:
            print(f"skip (bad frontmatter): {path.name}")
            continue
        age = (today - updated).days

        move = False
        new_salience = salience
        ttl = fm.get("ttl_days")
        if ttl is not None and str(ttl).isdigit() and age > int(ttl):
            move = True
        elif etype == "intention" and status in ("done", "dropped"):
            move = True
        elif etype == "episode":
            new_salience = salience - age // 30
            if new_salience <= 0:
                move = True
        elif etype == "fact":
            new_salience = max(1, salience - age // 90)

        depth = fm.get("depth", "surface")
        new_depth = depth
        if (not move and etype in ("fact", "episode")
                and depth == "surface" and age >= 30):
            new_depth = "settled"

        if move:
            archived.append(path.name)
            if not dry_run:
                archive_dir.mkdir(exist_ok=True)
                path.rename(archive_dir / path.name)
        elif new_salience != salience or new_depth != depth:
            notes = []
            if new_salience != salience:
                notes.append(f"salience {salience} -> {new_salience}")
            if new_depth != depth:
                notes.append(f"depth {depth} -> {new_depth}")
            changed.append(f"{path.name}: " + ", ".join(notes))
            if not dry_run:
                fm["salience"] = new_salience
                fm["depth"] = new_depth
                path.write_text(dump_entry(fm, body), encoding="utf-8")
        else:
            kept += 1

    for line in changed:
        print(f"decay: {line}")
    for name in archived:
        print(f"archive: {name}")
    print(f"changed={len(changed)} archived={len(archived)} kept={kept}"
          + (" (dry-run)" if dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
