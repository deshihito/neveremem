#!/usr/bin/env python3
"""Build the injection text for a conversation (SPEC.md: 注入).

Usage: python3 scripts/inject.py <memory-repo> [--with <subject-id>]
           [--today YYYY-MM-DD] [keyword...]

Selection is deterministic: a keyword hits an entry when its normalized
form (NFKC + casefold) is a substring of the entry body. Output groups,
in order (SPEC.md):
1. core-depth entries, always included and fused into a single paragraph
   (bodies concatenated with no separation - no quotable units);
2. keyword-matched entries (surface before settled at the cap of 10);
3. pinned entries and active intentions, always included (cap 5 each).
Output is entry bodies only - no frontmatter, no labels, no headings.
Entries whose ttl_days has passed since `updated` are never injected.
Archived entries are never injected.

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


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _names(term_subject_pairs, terms):
    return any(t in pair for t in terms for pair in term_subject_pairs)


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
        pairs = [(normalize(p), normalize(p.split(":", 1)[-1]))
                 for p in parties]
        return _names(pairs, terms)
    # About someone else: only when a keyword names them (mention trigger).
    local = subject.split(":", 1)[-1]
    return any(t in (normalize(subject), normalize(local)) for t in terms)


def expired(entry, today):
    ttl = entry.get("ttl_days")
    if ttl is None:
        return False
    try:
        updated = date.fromisoformat(str(entry.get("updated", "")))
    except ValueError:
        return False
    return (today - updated).days > ttl


def main():
    argv = sys.argv[1:]
    interlocutor = None
    if "--with" in argv:
        i = argv.index("--with")
        if i + 1 >= len(argv):
            print("error: --with needs a subject id", file=sys.stderr)
            return 2
        interlocutor = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    today = date.today()
    if "--today" in argv:
        i = argv.index("--today")
        try:
            today = date.fromisoformat(argv[i + 1])
        except (IndexError, ValueError):
            print("error: --today needs YYYY-MM-DD", file=sys.stderr)
            return 2
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        print("usage: inject.py <memory-repo> [--with <id>] "
              "[--today D] [keyword...]", file=sys.stderr)
        return 2
    root = Path(argv[0])
    terms = [normalize(k) for k in argv[1:]]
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
            if not expired(e, today)
            and eligible(e, interlocutor, terms)
            and bodies.get(e["id"])]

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

    related = []
    if terms:
        candidates = [
            e for e in live
            if e["id"] not in core_ids | intention_ids | pinned_ids
            and all(t in normalize(bodies[e["id"]]) for t in terms)
        ]
        candidates.sort(key=lambda e: DEPTH_RANK.get(
            e.get("depth", "surface"), 0))
        related = candidates[:MAX_RELATED]

    blocks = []
    if core:
        blocks.append("".join(bodies[e["id"]] for e in core))
    blocks += [bodies[e["id"]] for e in related + pinned + intentions]
    if blocks:
        print("\n\n".join(blocks))
    return 0 if blocks else 1


if __name__ == "__main__":
    sys.exit(main())
