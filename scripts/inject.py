#!/usr/bin/env python3
"""Build the injection text for a conversation (SPEC.md: 注入).

Usage: python3 scripts/inject.py <memory-repo> [--with <subject-id>]
           [--today YYYY-MM-DD] [--match any|all] [keyword...]

Selection is deterministic: a keyword hits an entry when its normalized
form (NFKC + casefold) is a substring of the entry body or its named
subject/relationship parties. Output groups, in order (SPEC.md):
1. core-depth entries, always included and fused into a single paragraph
   (no separation - no quotable units);
2. keyword-matched entries (plus 1-hop `related` neighbors if room
   remains; surface before settled at the cap of 10);
3. pinned entries and active intentions, always included (cap 5 each).
Output is entry bodies only - no frontmatter, no labels, no headings.
Entries whose status != active or whose ttl_days has passed since
`updated` are never injected. Archived entries are never injected.

With --with (multi-party profile, multi.md), audience filtering applies:
entries about the current interlocutor, about `shared`, and about `self`
are eligible; `self` entries carrying a `for` are eligible only for that
subject; entries about other people - including rel: relationship
entries - become eligible only when a keyword names them (mention
trigger) or they are a party to the relationship. Without --with, no
filtering is applied.

Exit codes: 0 = something injected, 1 = nothing selected,
2 = usage error or index unreadable.
Standard library only.
"""
import argparse
import json
import sys
import unicodedata
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frontmatter import parse_entry

MAX_RELATED = 10
MAX_INTENTIONS = 5
MAX_PINNED = 5
MAX_CORE = 10
DEPTH_RANK = {"surface": 0, "settled": 1, "core": 2}
CJK_END_PUNCT = ("。", "！", "？", "」", "』", "）", "、")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _subject_tokens(subject):
    """Normalized tokens for named subjects/parties (excluding self/shared)."""
    if not subject or subject in ("self", "shared", "counterpart"):
        return set()
    if subject.startswith("rel:"):
        tokens = set()
        for party in subject[4:].split("|"):
            if party and party != "self":
                tokens.add(normalize(party))
                tokens.add(normalize(party.split(":", 1)[-1]))
        return tokens
    return {normalize(subject), normalize(subject.split(":", 1)[-1])}


def eligible(entry, interlocutor, terms):
    """Audience filter for the multi-party profile (multi.md)."""
    if interlocutor is None:
        return True
    subject = entry.get("subject", "")
    if subject in (interlocutor, "shared"):
        return True
    if subject == "self":
        target = entry.get("for", "")
        return not target or target == interlocutor
    if subject.startswith("rel:"):
        parties = subject[4:].split("|")
        if interlocutor in parties:
            return True
        tokens = _subject_tokens(subject)
        return any(t in tokens for t in terms)
    # About someone else: only when a keyword names them (mention trigger).
    tokens = _subject_tokens(subject)
    return any(t in tokens for t in terms)


def expired(entry, today):
    ttl = entry.get("ttl_days")
    if ttl is None:
        return False
    try:
        updated = date.fromisoformat(str(entry.get("updated", "")))
    except ValueError:
        return False
    return (today - updated).days > ttl


def _fuse_core(texts):
    if not texts:
        return ""
    out = texts[0]
    for part in texts[1:]:
        if out.endswith(CJK_END_PUNCT):
            out += part
        else:
            out += " " + part
    return out


def _term_hits(entry, body, terms):
    norm_body = normalize(body)
    subj_tokens = _subject_tokens(entry.get("subject", ""))
    return sum(1 for t in terms if t in norm_body or t in subj_tokens)


def main():
    parser = argparse.ArgumentParser(
        description="Build the injection text for a conversation (SPEC.md).")
    parser.add_argument("repo", help="Path to memory repository")
    parser.add_argument("--with", dest="interlocutor", default=None,
                        help="Current interlocutor subject id (multi.md)")
    parser.add_argument("--today", default=None,
                        help="Reference date YYYY-MM-DD")
    parser.add_argument("--match", choices=("any", "all"), default="any",
                        help="Keyword matching mode (default: any)")
    parser.add_argument("keywords", nargs="*", help="Conversation keywords")
    args = parser.parse_args()

    today = date.today()
    if args.today:
        try:
            today = date.fromisoformat(args.today)
        except ValueError:
            print("error: --today needs YYYY-MM-DD", file=sys.stderr)
            return 2

    root = Path(args.repo)
    interlocutor = args.interlocutor
    terms = [normalize(k) for k in args.keywords]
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
    live = [e for e in ordered
            if e.get("status", "active") == "active"
            and not expired(e, today)
            and eligible(e, interlocutor, terms)
            and bodies.get(e["id"])]
    live_by_id = {e["id"]: e for e in live}
    order_pos = {e["id"]: idx for idx, e in enumerate(live)}

    core = [e for e in live if e.get("depth") == "core"][:MAX_CORE]
    core_ids = {e["id"] for e in core}

    intentions = [
        e for e in live
        if e["type"] == "intention" and e["status"] == "active"
        and e["id"] not in core_ids
    ][:MAX_INTENTIONS]
    intention_ids = {e["id"] for e in intentions}

    pinned = [
        e for e in live
        if e.get("pin") and e["type"] != "intention"
        and e["id"] not in core_ids
    ][:MAX_PINNED]
    pinned_ids = {e["id"] for e in pinned}

    excluded = core_ids | intention_ids | pinned_ids
    related = []
    if terms:
        scored = []
        for e in live:
            if e["id"] in excluded:
                continue
            hits = _term_hits(e, bodies[e["id"]], terms)
            if args.match == "all" and hits < len(terms):
                continue
            if hits > 0:
                scored.append((hits, e))
        scored.sort(key=lambda pair: (
            DEPTH_RANK.get(pair[1].get("depth", "surface"), 0),
            -pair[0],
            order_pos[pair[1]["id"]],
        ))
        direct = [e for _, e in scored]
        direct_ids = {e["id"] for e in direct}

        # 1-hop related expansion for remaining slots under MAX_RELATED.
        neighbors = []
        seen_neighbors = set()
        for e in direct[:MAX_RELATED]:
            for rid in e.get("related", []) or []:
                if (rid in live_by_id and rid not in excluded
                        and rid not in direct_ids and rid not in seen_neighbors):
                    seen_neighbors.add(rid)
                    neighbors.append(live_by_id[rid])
        neighbors.sort(key=lambda e: (
            DEPTH_RANK.get(e.get("depth", "surface"), 0),
            order_pos[e["id"]],
        ))
        related = (direct + neighbors)[:MAX_RELATED]

    blocks = []
    if core:
        blocks.append(_fuse_core([bodies[e["id"]] for e in core]))
    blocks += [bodies[e["id"]] for e in related + pinned + intentions]
    if blocks:
        print("\n\n".join(blocks))
    return 0 if blocks else 1


if __name__ == "__main__":
    sys.exit(main())
