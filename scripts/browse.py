#!/usr/bin/env python3
"""Progressive on-demand browsing CLI for agent-mode neveremem repos.

Inspired by fatrag's staged `ls / search / get` workflow, while preserving
neveremem's SPEC invariants:
- `ls`: inspect top-level INDEX.md or a `parent` hierarchy subtree.
- `search`: rank entries with multilingual BM25 + `keywords` OR-boost and
  optional `--parent` / `--subject` / `--type` filters; returns metadata
  only (no full bodies) to keep agent token usage minimal.
- `get`: fetch selected entry bodies with frontmatter completely stripped.

Usage:
  python3 scripts/browse.py ls <repo> [--parent <domain|domain/sub>] [--json]
  python3 scripts/browse.py search <repo> <query> [--parent <prefix>]
      [--subject <subj>] [--type <type>] [--top-k 10] [--include-archive] [--json]
  python3 scripts/browse.py get <repo> <id> [id...] [--with-related]
      [--include-archive] [--json]

Standard library only.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry
from inject import _score_by_query_bm25
from text_search import normalize

PARENT_RE = re.compile(r"^[a-z0-9-]+(?:/[a-z0-9-]+)?$")


def _load_index(root):
    index_path = root / "index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    return data.get("entries", [])


def _parent_matches(entry_parent, prefix):
    if not prefix:
        return True
    if not entry_parent:
        return False
    return entry_parent == prefix or entry_parent.startswith(prefix + "/")


def cmd_ls(args):
    root = Path(args.repo)
    try:
        entries = _load_index(root)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read index.json: {exc}", file=sys.stderr)
        return 2

    parent = args.parent
    if parent:
        if not PARENT_RE.fullmatch(parent):
            print(f"error: invalid --parent '{parent}'", file=sys.stderr)
            return 2
        matched = [e for e in entries if _parent_matches(e.get("parent", ""), parent)]
        sub_index = root / "index" / f"{parent}.md"
        if args.json:
            print(json.dumps({
                "parent": parent,
                "count": len(matched),
                "entries": [
                    {
                        "id": e["id"],
                        "type": e.get("type", ""),
                        "subject": e.get("subject", ""),
                        "parent": e.get("parent", ""),
                        "event_date": e.get("event_date", ""),
                        "summary": e.get("summary", ""),
                    }
                    for e in matched
                ],
            }, ensure_ascii=False, indent=2))
            return 0
        if sub_index.is_file():
            print(sub_index.read_text(encoding="utf-8").rstrip())
            return 0
        if not matched:
            print(f"(no entries under parent '{parent}')")
            return 1
        for e in matched:
            print(f"- {e['id']} [{e.get('type','')}/{e.get('subject','')}] {e.get('summary','')}")
        return 0

    if args.json:
        domains = {}
        for e in entries:
            p = e.get("parent", "")
            if p:
                dom = p.split("/", 1)[0]
                domains[dom] = domains.get(dom, 0) + 1
        print(json.dumps({
            "total": len(entries),
            "domains": [
                {"domain": d, "count": domains[d]} for d in sorted(domains)
            ],
            "entries": [
                {
                    "id": e["id"],
                    "type": e.get("type", ""),
                    "subject": e.get("subject", ""),
                    "parent": e.get("parent", ""),
                    "summary": e.get("summary", ""),
                }
                for e in entries
            ],
        }, ensure_ascii=False, indent=2))
        return 0

    index_md = root / "INDEX.md"
    if index_md.is_file():
        print(index_md.read_text(encoding="utf-8").rstrip())
        return 0
    for e in entries:
        print(f"- {e['id']} [{e.get('type','')}/{e.get('subject','')}] {e.get('summary','')}")
    return 0


def cmd_search(args):
    root = Path(args.repo)
    try:
        entries = _load_index(root)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read index.json: {exc}", file=sys.stderr)
        return 2

    if args.parent and not PARENT_RE.fullmatch(args.parent):
        print(f"error: invalid --parent '{args.parent}'", file=sys.stderr)
        return 2

    pool = []
    bodies = {}
    for e in entries:
        if e.get("status", "active") != "active":
            continue
        if args.parent and not _parent_matches(e.get("parent", ""), args.parent):
            continue
        if args.subject and e.get("subject") != args.subject:
            continue
        if args.type and e.get("type") != args.type:
            continue
        path = root / e["file"]
        try:
            _, body = parse_entry(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if not body:
            continue
        pool.append(e)
        bodies[e["id"]] = body

    if args.include_archive and (root / "archive").is_dir():
        for apath in sorted((root / "archive").glob("*.md")):
            try:
                fm, body = parse_entry(apath.read_text(encoding="utf-8"))
            except OSError:
                continue
            if not body:
                continue
            entry = {
                "id": f"archive:{fm.get('id', apath.stem)}",
                "type": fm.get("type", "episode"),
                "subject": fm.get("subject", ""),
                "parent": fm.get("parent", "") if isinstance(fm.get("parent"), str) else "",
                "event_date": fm.get("event_date", ""),
                "keywords": fm.get("keywords", []) if isinstance(fm.get("keywords"), list) else [],
                "related": fm.get("related", []) if isinstance(fm.get("related"), list) else [],
                "summary": body.splitlines()[0][:60] if body.splitlines() else "",
            }
            if args.parent and not _parent_matches(entry["parent"], args.parent):
                continue
            if args.subject and entry["subject"] != args.subject:
                continue
            if args.type and entry["type"] != args.type:
                continue
            pool.append(entry)
            bodies[entry["id"]] = body

    if not pool:
        if args.json:
            print("[]")
        return 1

    query_norm = normalize(args.query)
    scores, _ = _score_by_query_bm25(
        pool, bodies, args.query, query_norm,
        use_prf=args.prf, use_temporal=True)

    ranked = sorted(
        [(scores[e["id"]], e) for e in pool if scores.get(e["id"], 0.0) > 0.0],
        key=lambda item: (-item[0], item[1]["id"]),
    )[:args.top_k]

    results = [
        {
            "id": e["id"],
            "score": round(sc, 4),
            "type": e.get("type", ""),
            "subject": e.get("subject", ""),
            "parent": e.get("parent", ""),
            "event_date": e.get("event_date", ""),
            "related": e.get("related", []),
            "summary": e.get("summary", ""),
        }
        for sc, e in ranked
    ]

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for r in results:
            extra = []
            if r["parent"]:
                extra.append(f"parent={r['parent']}")
            if r["event_date"]:
                extra.append(f"event_date={r['event_date']}")
            meta_str = f" ({', '.join(extra)})" if extra else ""
            print(f"{r['id']} [{r['score']:.2f}]{meta_str} — {r['summary']}")

    return 0 if results else 1


def _resolve_entry_path(root, raw_id, include_archive):
    if raw_id.startswith("archive:"):
        stem = raw_id[len("archive:"):]
        if "/" in stem or "\\" in stem or ".." in stem:
            return None
        cand = (root / "archive" / f"{stem}.md").resolve()
        if cand.is_relative_to((root / "archive").resolve()) and cand.is_file():
            return cand
        return None

    if "/" in raw_id or "\\" in raw_id or ".." in raw_id:
        return None
    cand = (root / "entries" / f"{raw_id}.md").resolve()
    if cand.is_relative_to((root / "entries").resolve()) and cand.is_file():
        return cand
    if include_archive:
        arch = (root / "archive" / f"{raw_id}.md").resolve()
        if arch.is_relative_to((root / "archive").resolve()) and arch.is_file():
            return arch
    return None


def cmd_get(args):
    root = Path(args.repo)
    fetched = []
    missing = []
    for raw_id in args.ids:
        path = _resolve_entry_path(root, raw_id, args.include_archive)
        if path is None:
            missing.append(raw_id)
            continue
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        item = {"id": raw_id, "body": body}
        if args.with_related:
            rel = fm.get("related", [])
            item["related"] = rel if isinstance(rel, list) else []
        fetched.append(item)

    if missing:
        print(f"error: entry not found: {', '.join(missing)}", file=sys.stderr)
        if not fetched:
            return 1

    if args.json:
        print(json.dumps(fetched, ensure_ascii=False, indent=2))
    else:
        blocks = []
        for item in fetched:
            if args.with_related and item.get("related"):
                blocks.append(
                    f"{item['body']}\n[related: {', '.join(item['related'])}]")
            else:
                blocks.append(item["body"])
        if blocks:
            print("\n\n".join(blocks))
    return 0 if not missing else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Progressive agent-mode browsing CLI (ls / search / get).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("ls", help="List INDEX.md or a parent hierarchy subtree")
    p_ls.add_argument("repo", help="Path to memory repository")
    p_ls.add_argument("--parent", default=None, help="Parent hierarchy path (<domain> or <domain>/<sub>)")
    p_ls.add_argument("--json", action="store_true", help="Output JSON")
    p_ls.set_defaults(func=cmd_ls)

    p_search = sub.add_parser("search", help="BM25 + keywords metadata search (no bodies)")
    p_search.add_argument("repo", help="Path to memory repository")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--parent", default=None, help="Filter by parent prefix")
    p_search.add_argument("--subject", default=None, help="Filter by subject")
    p_search.add_argument("--type", default=None, choices=("fact", "episode", "intention"))
    p_search.add_argument("--top-k", type=int, default=10, help="Max results (default: 10)")
    p_search.add_argument("--prf", action="store_true", help="Enable 2-stage PRF expansion")
    p_search.add_argument("--include-archive", action="store_true", help="Also search archive/")
    p_search.add_argument("--json", action="store_true", help="Output JSON")
    p_search.set_defaults(func=cmd_search)

    p_get = sub.add_parser("get", help="Fetch entry bodies (frontmatter stripped)")
    p_get.add_argument("repo", help="Path to memory repository")
    p_get.add_argument("ids", nargs="+", help="Entry ID(s) to fetch")
    p_get.add_argument("--with-related", action="store_true", help="Include related IDs")
    p_get.add_argument("--include-archive", action="store_true", help="Fallback to archive/")
    p_get.add_argument("--json", action="store_true", help="Output JSON")
    p_get.set_defaults(func=cmd_get)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
