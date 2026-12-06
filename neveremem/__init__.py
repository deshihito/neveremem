"""Thin Python API wrapper over neveremem's deterministic reference scripts.

Allows host applications (e.g., Discord bots, agent runners) to invoke
neveremem in-process without shelling out to subprocesses. Standard library only.
"""
import contextlib
import io
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import browse as _browse_mod
import build_index as _build_index_mod
import consolidate_gate as _consolidate_gate_mod
import decay as _decay_mod
import find_duplicates as _find_duplicates_mod
import frontmatter as _frontmatter_mod
import inject as _inject_mod
import prepare_consolidate as _prepare_consolidate_mod
import validate as _validate_mod

parse_entry = _frontmatter_mod.parse_entry
dump_entry = _frontmatter_mod.dump_entry


def _invoke(mod, argv):
    buf_out, buf_err = io.StringIO(), io.StringIO()
    old_argv = sys.argv
    try:
        sys.argv = [mod.__name__, *map(str, argv)]
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            try:
                rc = mod.main()
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
    finally:
        sys.argv = old_argv
    return rc, buf_out.getvalue(), buf_err.getvalue()


def build_index(repo, *, top_limit=60, max_chars=4000):
    return _invoke(_build_index_mod, [
        repo, "--top-limit", top_limit, "--max-chars", max_chars,
    ])


def validate(repo, *, check_locked=False):
    args = [repo]
    if check_locked:
        args.append("--check-locked")
    return _invoke(_validate_mod, args)


def inject(repo, *, interlocutor=None, today=None, match="any",
           query=None, profile="roleplay", scoring=None, depth_mode=None,
           prf=None, temporal_boost=None, archive_fallback=None, hops=None,
           min_score=None, max_tokens=None, max_related=None,
           fatrag=None, max_classification=None,
           fatrag_max=3, keywords=()):
    args = [repo, "--match", match, "--profile", profile,
            "--fatrag-max", fatrag_max]
    if interlocutor:
        args += ["--with", interlocutor]
    if today:
        args += ["--today", today]
    if query:
        args += ["--query", query]
    if scoring:
        args += ["--scoring", scoring]
    if depth_mode:
        args += ["--depth-mode", depth_mode]
    if prf is True:
        args.append("--prf")
    elif prf is False:
        args.append("--no-prf")
    if temporal_boost is True:
        args.append("--temporal-boost")
    elif temporal_boost is False:
        args.append("--no-temporal-boost")
    if archive_fallback is True:
        args.append("--archive-fallback")
    elif archive_fallback is False:
        args.append("--no-archive-fallback")
    if hops is not None:
        args += ["--hops", hops]
    if min_score is not None:
        args += ["--min-score", min_score]
    if max_tokens is not None:
        args += ["--max-tokens", max_tokens]
    if max_related is not None:
        args += ["--max-related", max_related]
    if max_classification:
        args += ["--max-classification", max_classification]
    for fdir in (fatrag or []):
        args += ["--fatrag", fdir]
    args += list(keywords)
    return _invoke(_inject_mod, args)


def decay(repo, *, today=None, dry_run=False, defer_distill_days=0):
    args = [repo]
    if today:
        args += ["--today", today]
    if dry_run:
        args.append("--dry-run")
    if defer_distill_days:
        args += ["--defer-distill-days", defer_distill_days]
    return _invoke(_decay_mod, args)


def find_duplicates(repo, *, threshold=0.35):
    return _invoke(_find_duplicates_mod, [repo, "--threshold", threshold])


def consolidate_gate(repo, *, check_locked=False, rollback=False,
                     commit=None, dup_threshold=0.35,
                     fail_on_duplicates=False, auto_link_related=False,
                     max_auto_links=4):
    args = [repo, "--dup-threshold", dup_threshold]
    if check_locked:
        args.append("--check-locked")
    if rollback:
        args.append("--rollback")
    if commit:
        args += ["--commit", commit]
    if fail_on_duplicates:
        args.append("--fail-on-duplicates")
    if auto_link_related:
        args += ["--auto-link-related", "--max-auto-links", max_auto_links]
    return _invoke(_consolidate_gate_mod, args)


def prepare_consolidate(repo, *, text=None, file=None, top_k=15, as_json=False):
    args = [repo, "--top-k", top_k]
    if file:
        args += ["--file", file]
    else:
        args += ["--text", text or ""]
    if as_json:
        args.append("--json")
    return _invoke(_prepare_consolidate_mod, args)


def browse_ls(repo, *, parent=None, as_json=False):
    args = ["ls", repo]
    if parent:
        args += ["--parent", parent]
    if as_json:
        args.append("--json")
    return _invoke(_browse_mod, args)


def browse_search(repo, query, *, parent=None, subject=None, entry_type=None,
                  top_k=10, prf=False, include_archive=False, as_json=False):
    args = ["search", repo, query, "--top-k", top_k]
    if parent:
        args += ["--parent", parent]
    if subject:
        args += ["--subject", subject]
    if entry_type:
        args += ["--type", entry_type]
    if prf:
        args.append("--prf")
    if include_archive:
        args.append("--include-archive")
    if as_json:
        args.append("--json")
    return _invoke(_browse_mod, args)


def browse_get(repo, ids, *, with_related=False, include_archive=False,
               as_json=False):
    args = ["get", repo, *ids]
    if with_related:
        args.append("--with-related")
    if include_archive:
        args.append("--include-archive")
    if as_json:
        args.append("--json")
    return _invoke(_browse_mod, args)
