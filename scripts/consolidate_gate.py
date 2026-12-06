#!/usr/bin/env python3
"""Post-consolidation verification and index-rebuild gate (SPEC.md).

Usage:
    python3 scripts/consolidate_gate.py <memory-repo>
        [--check-locked] [--rollback] [--commit "<msg>"]
        [--dup-threshold 0.35] [--fail-on-duplicates]

Runs deterministically right after the model edits entries/:
1. validate.py [--check-locked]
   - On failure with --rollback (git repo): restores entries/ to HEAD and
     removes untracked files under entries/.
2. build_index.py
3. find_duplicates.py (informational by default; fails with --fail-on-duplicates)
4. Optional git commit of memory repo artifacts (--commit).

Exit codes: 0 = gate passed, 1 = validation/duplicate failure, 2 = usage error.
Standard library only.
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def _run_script(script, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True)


def _git_context(root):
    root_res = root.resolve()
    top = subprocess.run(
        ["git", "-C", str(root_res), "rev-parse", "--show-toplevel"],
        capture_output=True, text=True)
    if top.returncode != 0:
        return None, None
    repo_root = Path(top.stdout.strip()).resolve()
    try:
        rel_root = root_res.relative_to(repo_root)
    except ValueError:
        return None, None
    return repo_root, rel_root


def _rollback_entries(root):
    repo_root, rel_root = _git_context(root)
    if repo_root is None:
        print("rollback skipped: not a git repository", file=sys.stderr)
        return False
    rel_entries = (rel_root / "entries").as_posix()
    subprocess.run(
        ["git", "-C", str(repo_root), "checkout", "HEAD", "--", rel_entries],
        capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo_root), "clean", "-fd", "--", rel_entries],
        capture_output=True, text=True)
    print(f"rollback: restored {rel_entries} to HEAD")
    return True


def _git_commit(root, message):
    repo_root, rel_root = _git_context(root)
    if repo_root is None:
        print("error: --commit requires a git repository", file=sys.stderr)
        return False
    targets = []
    for name in ("entries", "INDEX.md", "index.json", "index", "archive"):
        p = root / name
        if p.exists():
            targets.append((rel_root / name).as_posix())
    if not targets:
        return True
    add = subprocess.run(
        ["git", "-C", str(repo_root), "add", "-A", "--", *targets],
        capture_output=True, text=True)
    if add.returncode != 0:
        print(f"error: git add failed: {add.stderr.strip()}", file=sys.stderr)
        return False
    diff = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--cached", "--quiet"])
    if diff.returncode == 0:
        print("commit: no changes to commit")
        return True
    commit = subprocess.run(
        ["git", "-C", str(repo_root), "commit", "-m", message],
        capture_output=True, text=True)
    if commit.returncode != 0:
        print(f"error: git commit failed: {commit.stderr.strip()}",
              file=sys.stderr)
        return False
    print(f"commit: {message}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Post-consolidation gate for a neveremem memory repo.")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--check-locked", action="store_true",
                        help="Fail if locked: true entries were modified")
    parser.add_argument("--rollback", action="store_true",
                        help="Rollback entries/ to git HEAD on validation fail")
    parser.add_argument("--commit", default=None,
                        help="Commit updated memory repo with this message")
    parser.add_argument("--dup-threshold", type=float, default=0.35,
                        help="Duplicate candidate Jaccard threshold")
    parser.add_argument("--fail-on-duplicates", action="store_true",
                        help="Exit 1 if duplicate candidates are detected")
    args = parser.parse_args()

    root = Path(args.repo)
    val_args = [str(root)]
    if args.check_locked:
        val_args.append("--check-locked")
    val = _run_script("validate.py", *val_args)
    if val.stdout:
        sys.stdout.write(val.stdout)
    if val.stderr:
        sys.stderr.write(val.stderr)
    if val.returncode != 0:
        if args.rollback:
            _rollback_entries(root)
        return 1

    idx = _run_script("build_index.py", str(root))
    if idx.stdout:
        sys.stdout.write(idx.stdout)
    if idx.returncode != 0:
        if idx.stderr:
            sys.stderr.write(idx.stderr)
        return 1

    dup = _run_script(
        "find_duplicates.py", str(root),
        "--threshold", str(args.dup_threshold))
    if dup.stdout:
        sys.stdout.write(dup.stdout)
    if args.fail_on_duplicates and dup.returncode != 0:
        return 1

    if args.commit:
        if not _git_commit(root, args.commit):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
