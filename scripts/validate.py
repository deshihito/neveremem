#!/usr/bin/env python3
"""Validate a neveremem memory repo against SPEC.md.

Usage: python3 scripts/validate.py <memory-repo> [--check-locked]

Failures: missing entries/ dir, missing/invalid required frontmatter,
unknown type/status/depth, salience outside 1-5, bad ISO date, duplicate
ids, dangling or non-list related, self-referencing related, entry file
name != id, invalid rel: subject, or (with --check-locked) edits/deletions
of locked: true entries compared to git HEAD.
Warnings: body outside 50-500 chars, related pointing to an archived entry,
or active id colliding with archive/.
Exit codes: 0 = pass (warnings allowed), 1 = failures, 2 = usage error.
Standard library only.
"""
import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

REQUIRED = ["id", "type", "subject", "updated", "salience", "status",
            "related"]
TYPES = {"fact", "episode", "intention"}
STATUSES = {"active", "done", "dropped"}
DEPTHS = {"surface", "settled", "core"}
PARENT_RE = re.compile(r"^[a-z0-9-]+(?:/[a-z0-9-]+)?$")


def _validate_iso_date(label, field, value, failures):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        failures.append(f"{label}: {field} '{value}' is not ISO date")
        return
    try:
        date.fromisoformat(str(value))
    except ValueError:
        failures.append(f"{label}: {field} '{value}' is invalid")


def _validate_event_date(label, value, failures):
    s = str(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            date.fromisoformat(s)
        except ValueError:
            failures.append(f"{label}: event_date '{s}' is invalid")
        return
    if re.fullmatch(r"\d{4}-\d{2}", s):
        month = int(s[5:7])
        if not 1 <= month <= 12:
            failures.append(f"{label}: event_date '{s}' is invalid")
        return
    if re.fullmatch(r"\d{4}", s):
        return
    failures.append(
        f"{label}: event_date '{s}' must be YYYY, YYYY-MM, or YYYY-MM-DD")


def _check_locked_git(root, failures):
    """Fail if any locked: true entry in git HEAD was modified or deleted."""
    root = root.resolve()
    top = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True, text=True)
    if top.returncode != 0:
        failures.append("--check-locked requires a git repository")
        return
    repo_root = Path(top.stdout.strip()).resolve()
    try:
        rel_entries = (root / "entries").relative_to(repo_root).as_posix()
    except ValueError:
        failures.append("--check-locked: entries/ is outside git repository")
        return

    ls = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only",
         "HEAD", rel_entries],
        capture_output=True, text=True)
    if ls.returncode != 0:
        return
    for rel_path in ls.stdout.splitlines():
        if not rel_path.endswith(".md"):
            continue
        show = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"HEAD:{rel_path}"],
            capture_output=True, text=True)
        if show.returncode != 0:
            continue
        head_text = show.stdout
        head_fm, _ = parse_entry(head_text)
        if str(head_fm.get("locked", "")).lower() != "true":
            continue
        cur_path = repo_root / rel_path
        label = cur_path.name
        if not cur_path.exists():
            failures.append(f"{label}: locked entry was deleted")
        elif cur_path.read_text(encoding="utf-8") != head_text:
            failures.append(f"{label}: locked entry was modified")


def main():
    parser = argparse.ArgumentParser(
        description="Validate a neveremem memory repo against SPEC.md.")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument(
        "--check-locked", action="store_true",
        help="Fail if any locked: true entry in git HEAD was modified/deleted")
    args = parser.parse_args()

    root = Path(args.repo)
    entries_dir = root / "entries"
    archive_dir = root / "archive"
    warnings, failures = [], []
    seen_ids = {}
    pending_related = []

    if not entries_dir.is_dir():
        failures.append(f"entries directory not found: {entries_dir}")
        for f in failures:
            print(f"FAIL: {f}")
        print(f"entries=0 warnings=0 failures={len(failures)}")
        return 1

    archived_ids = set()
    if archive_dir.is_dir():
        for apath in sorted(archive_dir.glob("*.md")):
            afm, _ = parse_entry(apath.read_text(encoding="utf-8"))
            archived_ids.add(afm.get("id", apath.stem))

    paths = sorted(entries_dir.glob("*.md"))
    for path in paths:
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        label = path.name
        for field in REQUIRED:
            if field not in fm or fm[field] in ("", None):
                if field == "related" and fm.get("related") == []:
                    continue
                failures.append(f"{label}: missing field '{field}'")
        eid = fm.get("id")
        if eid:
            if "/" in str(eid) or "\\" in str(eid) or ".." in str(eid):
                failures.append(f"{label}: invalid id '{eid}'")
            if eid in seen_ids:
                failures.append(f"{label}: duplicate id '{eid}'")
            seen_ids[eid] = label
            if path.stem != eid:
                failures.append(
                    f"{label}: file name does not match id '{eid}'")
            if eid in archived_ids:
                warnings.append(
                    f"{label}: id '{eid}' also exists in archive/")
        if fm.get("type") and fm["type"] not in TYPES:
            failures.append(f"{label}: unknown type '{fm['type']}'")
        if fm.get("status") and fm["status"] not in STATUSES:
            failures.append(f"{label}: unknown status '{fm['status']}'")
        subj = fm.get("subject", "")
        if isinstance(subj, str) and subj.startswith("rel:"):
            parties = [p.strip() for p in subj[4:].split("|")]
            if len(parties) != 2 or not all(parties):
                failures.append(
                    f"{label}: rel: subject must have 2 parties '{subj}'")
        sal = fm.get("salience")
        if sal is not None:
            try:
                if not 1 <= int(sal) <= 5:
                    failures.append(f"{label}: salience {sal} outside 1-5")
            except (TypeError, ValueError):
                failures.append(f"{label}: salience '{sal}' is not an int")
        upd = fm.get("updated")
        if upd:
            _validate_iso_date(label, "updated", upd, failures)
        evd = fm.get("event_date")
        if evd:
            _validate_event_date(label, evd, failures)
        dec = fm.get("decayed")
        if dec:
            _validate_iso_date(label, "decayed", dec, failures)
        if fm.get("depth") and fm["depth"] not in DEPTHS:
            failures.append(f"{label}: unknown depth '{fm['depth']}'")
        parent = fm.get("parent")
        if parent:
            if not isinstance(parent, str) or not PARENT_RE.fullmatch(parent):
                failures.append(
                    f"{label}: parent '{parent}' must be <domain> or <domain>/<sub> "
                    "(lowercase letters, digits, hyphens)")
        kw_val = fm.get("keywords")
        if kw_val is not None and not isinstance(kw_val, list):
            failures.append(
                f"{label}: keywords must be a list like [kw1, kw2]")
        if fm.get("ttl_days") is not None:
            try:
                if int(fm["ttl_days"]) <= 0:
                    failures.append(f"{label}: ttl_days must be positive")
            except (TypeError, ValueError):
                failures.append(
                    f"{label}: ttl_days '{fm['ttl_days']}' is not an int")
        for flag in ("pin", "locked"):
            if flag in fm and str(fm[flag]).lower() not in ("true",
                                                            "false"):
                failures.append(f"{label}: {flag} must be true/false")
        rel_val = fm.get("related")
        if rel_val is not None:
            if not isinstance(rel_val, list):
                failures.append(
                    f"{label}: related must be a list like [id1, id2]")
            else:
                for rel in rel_val:
                    if eid and rel == eid:
                        failures.append(
                            f"{label}: related references itself '{rel}'")
                    else:
                        pending_related.append((label, rel))
        if not 50 <= len(body) <= 500:
            warnings.append(
                f"{label}: body {len(body)} chars outside 50-500")

    for label, rel in pending_related:
        if rel not in seen_ids:
            if rel in archived_ids:
                warnings.append(
                    f"{label}: related '{rel}' is in archive/")
            else:
                failures.append(f"{label}: related '{rel}' not found")

    if args.check_locked:
        _check_locked_git(root, failures)

    for w in warnings:
        print(f"WARN: {w}")
    for f in failures:
        print(f"FAIL: {f}")
    print(f"entries={len(paths)} warnings={len(warnings)} "
          f"failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
