#!/usr/bin/env python3
"""Apply decay and archival rules (SPEC.md: 減衰と退避). Deterministic.

Usage: python3 scripts/decay.py <memory-repo> [--today YYYY-MM-DD]
           [--dry-run]

Rules (idempotent across repeated runs; `decayed` records the date up to
which salience decay has been applied, reset whenever `updated` advances):
- any type: ttl_days passed since `updated` -> move to archive/.
- episode: salience -1 per full 30 days since max(updated, decayed);
  at 0 or below, report as distillation candidate and move to archive/.
- fact: salience -1 per full 90 days since max(updated, decayed), floor 1.
  Facts are never archived by age alone.
- intention: status done/dropped -> move to archive/ immediately.
- depth: fact/episode at surface depth settle after 30 days untouched
  (depth -> settled; salience is unchanged).
- locked entries are never touched.
When entries are archived, dangling references to them are pruned from
remaining unlocked entries' `related` lists. Archived files keep their
file names (suffixed with date on collision). After a real run, re-run
build_index.py to refresh the index.

Exit codes: 0 = ok, 2 = usage error.
Standard library only.
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry, dump_entry


def _parse_iso(val):
    try:
        return date.fromisoformat(str(val))
    except ValueError:
        return None


def _unique_archive_dest(archive_dir, name, today):
    dest = archive_dir / name
    if not dest.exists():
        return dest
    stem = Path(name).stem
    suffix = Path(name).suffix
    candidate = archive_dir / f"{stem}-{today.isoformat()}{suffix}"
    n = 2
    while candidate.exists():
        candidate = archive_dir / f"{stem}-{today.isoformat()}-{n}{suffix}"
        n += 1
    return candidate


def _prune_related(entries_dir, archived_ids, dry_run):
    pruned = []
    if not archived_ids:
        return pruned
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        if str(fm.get("locked", "")).lower() == "true":
            continue
        rel = fm.get("related")
        if not isinstance(rel, list):
            continue
        new_rel = [r for r in rel if r not in archived_ids]
        if len(new_rel) != len(rel):
            pruned.append(path.name)
            if not dry_run:
                fm["related"] = new_rel
                path.write_text(dump_entry(fm, body), encoding="utf-8")
    return pruned


def main():
    parser = argparse.ArgumentParser(
        description="Apply decay and archival rules (SPEC.md).")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--today", help="Reference date YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without modifying files")
    parser.add_argument(
        "--defer-distill-days", type=int, default=0,
        help="Grace days to keep decayed episodes as distill-candidates "
             "before archiving (default: 0, archive immediately)")
    args = parser.parse_args()

    today = date.today()
    if args.today:
        parsed = _parse_iso(args.today)
        if parsed is None:
            print("error: --today needs YYYY-MM-DD", file=sys.stderr)
            return 2
        today = parsed

    root = Path(args.repo)
    entries_dir = root / "entries"
    archive_dir = root / "archive"
    if not entries_dir.is_dir():
        print(f"error: entries directory not found: {entries_dir}",
              file=sys.stderr)
        return 2

    dry_run = args.dry_run
    changed, archived, distill, kept = [], [], [], 0
    archived_ids = set()

    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        if str(fm.get("locked", "")).lower() == "true":
            kept += 1
            continue
        etype = fm.get("type", "")
        status = fm.get("status", "active")
        updated = _parse_iso(fm.get("updated", ""))
        try:
            salience = int(fm.get("salience", 1))
        except (TypeError, ValueError):
            updated = None
        if updated is None:
            print(f"skip (bad frontmatter): {path.name}")
            continue

        decayed_dt = _parse_iso(fm.get("decayed", "")) if fm.get("decayed") else None
        decay_base = max(updated, decayed_dt) if decayed_dt else updated
        age = max(0, (today - updated).days)
        decay_age = max(0, (today - decay_base).days)

        move = False
        new_salience = salience
        new_decayed = None
        ttl = fm.get("ttl_days")
        if ttl is not None and str(ttl).isdigit() and int(ttl) > 0 and age > int(ttl):
            move = True
        elif etype == "intention" and status in ("done", "dropped"):
            move = True
        elif etype == "episode":
            steps = decay_age // 30
            if steps > 0:
                new_salience = salience - steps
                new_decayed = (decay_base + timedelta(days=steps * 30)).isoformat()
                if new_salience <= 0:
                    distill.append(path.name)
                    overflow_days = decay_age - salience * 30
                    if args.defer_distill_days > 0 and overflow_days < args.defer_distill_days:
                        new_salience = salience
                        new_decayed = None
                    else:
                        move = True
        elif etype == "fact":
            steps = decay_age // 90
            if steps > 0:
                new_salience = max(1, salience - steps)
                if new_salience != salience:
                    new_decayed = (decay_base + timedelta(days=steps * 90)).isoformat()

        depth = fm.get("depth", "surface")
        new_depth = depth
        if (not move and etype in ("fact", "episode")
                and depth == "surface" and age >= 30):
            new_depth = "settled"

        if move:
            archived.append(path.name)
            archived_ids.add(fm.get("id", path.stem))
            if not dry_run:
                archive_dir.mkdir(exist_ok=True)
                dest = _unique_archive_dest(archive_dir, path.name, today)
                path.rename(dest)
        elif new_salience != salience or new_depth != depth:
            notes = []
            if new_salience != salience:
                notes.append(f"salience {salience} -> {new_salience}")
            if new_depth != depth:
                notes.append(f"depth {depth} -> {new_depth}")
            changed.append(f"{path.name}: " + ", ".join(notes))
            if not dry_run:
                fm["salience"] = new_salience
                if new_depth != depth:
                    fm["depth"] = new_depth
                if new_decayed:
                    fm["decayed"] = new_decayed
                path.write_text(dump_entry(fm, body), encoding="utf-8")
        else:
            kept += 1

    pruned = _prune_related(entries_dir, archived_ids, dry_run)

    for line in changed:
        print(f"decay: {line}")
    for name in distill:
        print(f"distill-candidate: {name}")
    for name in archived:
        print(f"archive: {name}")
    for name in pruned:
        print(f"prune-related: {name}")
    print(f"changed={len(changed)} archived={len(archived)} kept={kept}"
          + (" (dry-run)" if dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
