#!/usr/bin/env python3
"""List duplicate/contradiction candidate entry pairs (README.md / SPEC.md).

Usage: python3 scripts/find_duplicates.py <memory-repo> [--threshold 0.35]

Compares active entries sharing the same (type, subject) using deterministic
multilingual token Jaccard similarity (CJK 2-grams + English content stems,
standard library only). Decisions on merging or rewriting remain with the model.

Exit codes: 0 = no candidates above threshold, 1 = candidates found,
2 = usage error.
Standard library only.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry
from text_search import tokenize


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    parser = argparse.ArgumentParser(
        description="List duplicate candidate pairs in a neveremem repo.")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Minimum Jaccard similarity (default: 0.35)")
    args = parser.parse_args()

    entries_dir = Path(args.repo) / "entries"
    if not entries_dir.is_dir():
        print(f"error: entries directory not found: {entries_dir}",
              file=sys.stderr)
        return 2

    items = []
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        if fm.get("status", "active") != "active":
            continue
        items.append({
            "id": fm.get("id", path.stem),
            "type": fm.get("type", ""),
            "subject": fm.get("subject", ""),
            "tokens": set(tokenize(body)),
        })

    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a["type"] != b["type"] or a["subject"] != b["subject"]:
                continue
            score = jaccard(a["tokens"], b["tokens"])
            if score >= args.threshold:
                pairs.append((score, a["id"], b["id"], a["type"], a["subject"]))

    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    for score, id_a, id_b, etype, subj in pairs:
        print(f"{score:.2f}\t{id_a}\t{id_b}\t({etype} / {subj})")
    print(f"candidates={len(pairs)}")
    return 1 if pairs else 0


if __name__ == "__main__":
    sys.exit(main())
