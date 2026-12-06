#!/usr/bin/env python3
"""Surface existing candidate entries before consolidation (SPEC.md).

Usage:
    python3 scripts/prepare_consolidate.py <memory-repo>
        (--text "<conversation>" | --file <path>)
        [--top-k 15] [--json]

Solves INDEX.md overflow (60 entries / 4000 chars) deterministically without
any internal LLM or embeddings: scores all active entries against the finished
conversation using multilingual BM25 + entity overlap and lists the closest
existing entries so the consolidating model can update/link them instead of
creating duplicates. Never saves conversation logs.

Exit codes: 0 = ok, 2 = usage error or unreadable repo.
Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry
from text_search import bm25_scores, extract_entities, normalize, tokenize


def find_candidates(root, conversation_text, top_k=15):
    entries_dir = root / "entries"
    if not entries_dir.is_dir():
        raise RuntimeError(f"entries directory not found: {entries_dir}")

    entries = []
    bodies = {}
    doc_tokens = {}
    for path in sorted(entries_dir.glob("*.md")):
        fm, body = parse_entry(path.read_text(encoding="utf-8"))
        if fm.get("status", "active") != "active" or not body:
            continue
        eid = fm.get("id", path.stem)
        kws = fm.get("keywords", [])
        if isinstance(kws, str):
            kws = [kws] if kws else []
        entries.append({
            "id": eid,
            "file": f"entries/{path.name}",
            "type": fm.get("type", ""),
            "subject": fm.get("subject", ""),
            "parent": fm.get("parent", ""),
            "keywords": kws,
            "updated": fm.get("updated", ""),
            "event_date": fm.get("event_date", ""),
            "salience": fm.get("salience", ""),
            "related": fm.get("related", []),
        })
        bodies[eid] = body
        kw_text = " ".join(str(k) for k in kws)
        doc_tokens[eid] = tokenize(
            f"{body} {fm.get('subject', '')} {fm.get('parent', '')} "
            f"{kw_text} {fm.get('event_date', '')}"
        )

    if not entries:
        return []

    q_tokens = tokenize(conversation_text)
    q_set = set(q_tokens)
    scores = bm25_scores(q_tokens, doc_tokens)
    q_entities = extract_entities(conversation_text)

    for e in entries:
        eid = e["id"]
        body_norm = normalize(bodies[eid])
        ent_hits = sum(1 for ent in q_entities if ent in body_norm)
        if ent_hits:
            scores[eid] = scores.get(eid, 0.0) + ent_hits * 1.2

    ranked = [
        (scores[e["id"]], e) for e in entries if scores.get(e["id"], 0.0) > 0.0
    ]
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))

    results = []
    for sc, e in ranked[:top_k]:
        item = dict(e)
        item["score"] = round(sc, 4)
        e_set = set(doc_tokens[e["id"]])
        overlap = len(q_set & e_set) / max(1, len(e_set)) if e_set else 0.0
        item["overlap"] = round(overlap, 4)
        item["hint"] = (
            "update_or_supersede_candidate"
            if overlap >= 0.25 and e.get("type") in ("fact", "preference", "state", "relation", "intention")
            else "related_link_candidate"
        )
        item["summary"] = bodies[e["id"]].splitlines()[0][:100]
        results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Find existing candidate entries relevant to a conversation.")
    parser.add_argument("repo", help="Path to memory repository")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", default=None, help="Conversation text")
    src.add_argument("--file", default=None, help="Path to conversation text file")
    parser.add_argument("--top-k", type=int, default=15,
                        help="Max candidate entries to list (default: 15)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="Output JSON")
    args = parser.parse_args()

    if args.file:
        try:
            conv = Path(args.file).read_text(encoding="utf-8")
        except OSError as e:
            print(f"error: cannot read {args.file}: {e}", file=sys.stderr)
            return 2
    else:
        conv = args.text or ""

    try:
        candidates = find_candidates(Path(args.repo), conv, top_k=args.top_k)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps({"candidates": candidates}, ensure_ascii=False, indent=2))
    else:
        for c in candidates:
            evd = f" / event:{c['event_date']}" if c["event_date"] else ""
            print(f"- [{c['id']}]({c['file']}) — {c['type']} / {c['subject']}"
                  f"{evd} (score {c['score']:.2f}): {c['summary']}")
        print(f"candidates={len(candidates)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
