#!/usr/bin/env python3
"""Build the injection text for a conversation (SPEC.md: 注入).

Usage: python3 scripts/inject.py <memory-repo> [keyword...]

Selection is deterministic: a keyword hits an entry when its normalized
form (NFKC + casefold) is a substring of the entry body. With no keyword,
only active intentions are injected. Active intentions (type intention,
status active) are always included, up to 5 by salience order; related
entries are capped at 10. Output is entry bodies only - no frontmatter,
no labels, no headings - separated by blank lines, related first and
intentions after (PROMPT.md). Archived entries are never injected.

Exit codes: 0 = something injected, 1 = nothing selected,
2 = usage error or index unreadable.
Standard library only.
"""
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

MAX_RELATED = 10
MAX_INTENTIONS = 5


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def main():
    if len(sys.argv) < 2:
        print("usage: inject.py <memory-repo> [keyword...]",
              file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    terms = [normalize(k) for k in sys.argv[2:]]
    terms = [t for t in terms if t]

    index_path = root / "index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        meta = {e["id"]: e for e in index["entries"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"error: cannot read {index_path}: {e}", file=sys.stderr)
        return 2

    bodies = {}
    for eid, e in meta.items():
        path = root / e["file"]
        try:
            _, body = parse_entry(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        bodies[eid] = body

    ordered = list(meta.values())  # index.json order: salience desc

    intentions = [
        e for e in ordered
        if e["type"] == "intention" and e["status"] == "active"
    ][:MAX_INTENTIONS]
    intention_ids = {e["id"] for e in intentions}

    related = []
    if terms:
        for e in ordered:
            if e["id"] in intention_ids:
                continue
            body = bodies.get(e["id"], "")
            if body and all(t in normalize(body) for t in terms):
                related.append(e)
            if len(related) >= MAX_RELATED:
                break

    selected = related + intentions
    out = [bodies[e["id"]] for e in selected if bodies.get(e["id"])]
    if out:
        print("\n\n".join(out))
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
