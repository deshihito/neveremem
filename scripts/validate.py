#!/usr/bin/env python3
"""Validate a neveremem memory repo against SPEC.md.

Usage: python3 scripts/validate.py <memory-repo>

Failures: missing/invalid required frontmatter, unknown type/status,
salience outside 1-5, bad ISO date, duplicate ids, dangling related,
entry file name != id. Warnings: body outside 50-500 chars.
Exit codes: 0 = pass (warnings allowed), 1 = failures, 2 = usage error.
Standard library only.
"""
import re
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


def main():
    if len(sys.argv) != 2:
        print("usage: validate.py <memory-repo>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    entries_dir = root / "entries"
    warnings, failures = [], []
    seen_ids = {}
    pending_related = []

    paths = sorted(entries_dir.glob("*.md")) if entries_dir.is_dir() else []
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
            if eid in seen_ids:
                failures.append(f"{label}: duplicate id '{eid}'")
            seen_ids[eid] = label
            if path.stem != eid:
                failures.append(
                    f"{label}: file name does not match id '{eid}'")
        if fm.get("type") and fm["type"] not in TYPES:
            failures.append(f"{label}: unknown type '{fm['type']}'")
        if fm.get("status") and fm["status"] not in STATUSES:
            failures.append(f"{label}: unknown status '{fm['status']}'")
        sal = fm.get("salience")
        if sal is not None:
            try:
                if not 1 <= int(sal) <= 5:
                    failures.append(f"{label}: salience {sal} outside 1-5")
            except (TypeError, ValueError):
                failures.append(f"{label}: salience '{sal}' is not an int")
        upd = fm.get("updated")
        if upd:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(upd)):
                failures.append(f"{label}: updated '{upd}' is not ISO date")
            else:
                try:
                    date.fromisoformat(str(upd))
                except ValueError:
                    failures.append(f"{label}: updated '{upd}' is invalid")
        if fm.get("depth") and fm["depth"] not in DEPTHS:
            failures.append(f"{label}: unknown depth '{fm['depth']}'")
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
        for rel in fm.get("related", []) or []:
            pending_related.append((label, rel))
        if not 50 <= len(body) <= 500:
            warnings.append(
                f"{label}: body {len(body)} chars outside 50-500")

    for label, rel in pending_related:
        if rel not in seen_ids:
            failures.append(f"{label}: related '{rel}' not found")

    for w in warnings:
        print(f"WARN: {w}")
    for f in failures:
        print(f"FAIL: {f}")
    print(f"entries={len(paths)} warnings={len(warnings)} "
          f"failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
