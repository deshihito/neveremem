#!/usr/bin/env python3
"""Deterministic mechanical fidelity gate for neveremem write-side atomic facts.

Checks that every number, date/temporal anchor, and named entity present in a
source conversation turn survives into the atomic fact(s) linked to that turn,
and lists violations per conversation.

Stdlib only — zero external dependencies, 100% deterministic.

Usage:
    python3 scripts/fidelity_gate.py --conversations <locomo_or_convs.json> \
        [--facts <facts_by_conv.json>] [--baseline-observations] [--json] [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
)
WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
)
MONTH_RE = re.compile(r"\b(" + "|".join(MONTHS) + r")\b", re.IGNORECASE)
WEEKDAY_RE = re.compile(r"\b(" + "|".join(WEEKDAYS) + r")\b", re.IGNORECASE)

# Explicit & relative temporal anchors
DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\.?,?\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"\b(?:" + "|".join(MONTHS) + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"\b(?:" + "|".join(MONTHS) + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(
        r"\b(?:yesterday|tomorrow|tonight|last\s+(?:week|month|year|night|weekend|summer|winter|spring|fall|autumn|"
        + "|".join(WEEKDAYS)
        + r")|next\s+(?:week|month|year|weekend|"
        + "|".join(WEEKDAYS)
        + r")|this\s+(?:morning|afternoon|evening|week|month|year|weekend|"
        + "|".join(WEEKDAYS)
        + r")|\d+\s+(?:days?|weeks?|months?|years?)\s+ago|(?:a\s+few|couple(?:\s+of)?|several|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?|years?)\s+ago)\b",
        re.IGNORECASE,
    ),
]

# Numbers: digits, currency, ordinals, and spelled-out numbers followed by a unit
NUMBER_RE = re.compile(
    r"(?:\$\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th|%|am|pm)?\b)",
    re.IGNORECASE,
)
SPELLED_NUM_UNIT_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|fifty|hundred)\s+"
    r"(days?|weeks?|months?|years?|hours?|minutes?|times?|kids?|children|dogs?|cats?|books?|paintings?|miles?|kilometers?|dollars?|bucks?|friends?|people|months|years)\b",
    re.IGNORECASE,
)

# Quoted titles / named works (double quotes or title-cased single quotes)
QUOTED_TITLE_RE = re.compile(r'"([^"]{2,60})"')

# All-caps acronyms (2+ letters, optional +)
ACRONYM_RE = re.compile(r"\b([A-Z]{2,}(?:\+|s)?)\b")

# Multi-word or single capitalized proper nouns
PROPER_NOUN_RE = re.compile(
    r"\b([A-Z][a-z]+(?:'s)?(?:\s+(?:of|the|and|for|in|on|at|to)?\s*[A-Z][a-z]+(?:'s)?)*)\b"
)

# Common non-entity capitalized words (sentence starters, pronouns, interjections, months/days)
NON_ENTITY_WORDS = {
    "i", "i'm", "i've", "i'll", "i'd", "we", "we're", "we've", "we'll", "you", "you're", "you've",
    "you'll", "he", "he's", "she", "she's", "they", "they're", "it", "it's", "my", "our", "your",
    "his", "her", "their", "its", "this", "that", "that's", "these", "those", "there", "there's",
    "here", "here's", "what", "what's", "when", "where", "who", "whom", "whose", "which", "why",
    "how", "the", "a", "an", "and", "but", "or", "so", "for", "nor", "yet", "if", "because",
    "although", "though", "while", "until", "unless", "since", "after", "before", "during", "with",
    "without", "from", "into", "about", "over", "under", "above", "below", "between", "through",
    "just", "also", "too", "very", "really", "actually", "even", "still", "now", "then", "once",
    "always", "never", "sometimes", "often", "usually", "maybe", "perhaps", "probably", "definitely",
    "honestly", "totally", "super", "pretty", "quite", "almost", "already", "finally", "recently",
    "hey", "hi", "hello", "oh", "wow", "aww", "aw", "haha", "hahaha", "lol", "omg", "ok", "okay",
    "yes", "yeah", "yep", "yup", "nah", "nope", "no", "well", "sure", "right", "true", "cool",
    "nice", "good", "great", "awesome", "amazing", "wonderful", "fantastic", "lovely", "sweet",
    "thanks", "thank", "please", "sorry", "congrats", "congratulations", "welcome", "cheers",
    "bye", "goodbye", "goodnight", "morning", "afternoon", "evening", "night", "today", "yesterday",
    "tomorrow", "tonight", "last", "next", "all", "both", "each", "every", "some", "any", "many",
    "much", "most", "more", "other", "another", "such", "own", "same", "only", "not", "don't",
    "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "let's", "let", "do", "does", "did",
    "have", "has", "had", "is", "are", "was", "were", "be", "been", "being", "will", "would",
    "could", "should", "may", "might", "must", "can", "going", "gonna", "wanna", "gotta",
    "thinking", "looking", "making", "getting", "taking", "seeing", "hearing", "feeling",
    "sounds", "looks", "seems", "means", "makes", "takes", "gives", "keeps", "helps", "shows",
    "love", "loved", "like", "liked", "hope", "wish", "glad", "happy", "proud", "excited",
    "sorry", "sad", "hard", "easy", "best", "better", "big", "little", "small", "long", "short",
    "new", "old", "first", "second", "third", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "time", "times", "way", "things", "thing", "stuff", "lot",
    "lots", "kind", "sort", "part", "place", "life", "day", "days", "week", "weeks", "month",
    "months", "year", "years", "work", "home", "family", "friends", "kids", "people", "person",
    "everyone", "someone", "anyone", "nothing", "something", "anything", "everything",
    "painting", "running", "camping", "swimming", "reading", "writing", "cooking", "baking",
    "dancing", "hiking", "pottery", "music", "books", "book", "art", "nature", "photo", "pic",
    "picture", "image", "check", "look", "see", "tell", "say", "said", "know", "think", "feel",
    "want", "need", "try", "trying", "keep", "stay", "take", "get", "got", "go", "went", "come",
    "came", "came", "being", "having", "doing", "remember", "sounds", "talking", "speaking",
    "definitely", "absolutely", "exactly", "seriously", "literally", "especially", "mostly",
    "glad", "lucky", "grateful", "thankful", "inspired", "inspiring", "amazing", "incredible",
    "beautiful", "gorgeous", "adorable", "cute", "funny", "fun", "interesting", "important",
    "special", "proud", "happy", "excited", "stoked", "thrilled", "bummed", "tired", "busy",
    "free", "ready", "safe", "healthy", "strong", "brave", "kind", "sweet", "warm", "bright",
    "dark", "full", "open", "close", "far", "near", "early", "late", "soon", "ago",
    "btw", "fyi", "imo", "imho", "idk", "tbh", "smh", "irl", "asap", "dm",
    *MONTHS,
    *WEEKDAYS,
}

NON_ENTITY_ACRONYMS = {"OK", "OMG", "LOL", "LMAO", "ROFL", "BTW", "FYI", "IMO", "IDK", "TBH", "SMH", "IRL", "ASAP", "DM", "AM", "PM"}

SPELLED_TO_DIGIT = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "twenty": "20", "thirty": "30", "fifty": "50", "hundred": "100",
}

MONTH_ABBREV = {
    "january": "jan", "february": "feb", "march": "mar", "april": "apr",
    "may": "may", "june": "jun", "july": "jul", "august": "aug",
    "september": "sep", "october": "oct", "november": "nov", "december": "dec",
}


@dataclass
class FidelityItem:
    kind: str  # "number" | "date" | "entity"
    value: str


@dataclass
class Violation:
    dia_id: str
    kind: str  # "number" | "date" | "entity"
    missing_item: str
    turn_snippet: str
    linked_fact_count: int


@dataclass
class ConversationReport:
    conv_id: str
    turns_checked: int = 0
    omitted_turns: int = 0
    turns_with_violations: int = 0
    number_violations: int = 0
    date_violations: int = 0
    entity_violations: int = 0
    violations: list[Violation] = field(default_factory=list)

    @property
    def total_violations(self) -> int:
        return self.number_violations + self.date_violations + self.entity_violations

    def to_dict(self, include_violations: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "conv_id": self.conv_id,
            "turns_checked": self.turns_checked,
            "omitted_turns": self.omitted_turns,
            "turns_with_violations": self.turns_with_violations,
            "total_violations": self.total_violations,
            "by_kind": {
                "number": self.number_violations,
                "date": self.date_violations,
                "entity": self.entity_violations,
            },
        }
        if include_violations:
            d["violations"] = [
                {
                    "dia_id": v.dia_id,
                    "kind": v.kind,
                    "missing_item": v.missing_item,
                    "turn_snippet": v.turn_snippet,
                    "linked_fact_count": v.linked_fact_count,
                }
                for v in self.violations
            ]
        return d


def _is_sentence_start(text: str, pos: int) -> bool:
    """Return True if char offset `pos` is at the start of text or after sentence punctuation."""
    i = pos - 1
    while i >= 0 and text[i] in " \t\n\"'([{-":
        i -= 1
    if i < 0:
        return True
    return text[i] in ".!?:;\n"


def extract_fidelity_items(text: str, speaker_names: set[str] | None = None) -> list[FidelityItem]:
    """Deterministically extract numbers, dates/temporal anchors, and named entities from a turn."""
    if not text or not text.strip():
        return []
    spk_low = {s.lower() for s in (speaker_names or set()) if s}
    items: list[FidelityItem] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, val: str) -> None:
        v = " ".join(val.strip().split())
        if not v:
            return
        key = (kind, v.lower())
        if key not in seen:
            seen.add(key)
            items.append(FidelityItem(kind=kind, value=v))

    # 1. Dates / temporal expressions
    date_spans: list[tuple[int, int]] = []
    for pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip(".,;:")
            # Avoid duplicate sub-matches already covered by a wider date span
            s, e = m.start(), m.end()
            if any(ds <= s and e <= de for ds, de in date_spans):
                continue
            date_spans.append((s, e))
            add("date", val)

    # Also standalone months and weekdays not already inside a date span
    for pat in (MONTH_RE, WEEKDAY_RE):
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            if any(ds <= s and e <= de for ds, de in date_spans):
                continue
            # "may" lowercase is usually the modal verb, only treat capitalized "May" as a month
            if m.group(0).lower() == "may" and not m.group(0)[0].isupper():
                continue
            if m.group(0).lower() == "may" and _is_sentence_start(text, s):
                continue
            add("date", m.group(0))

    # 2. Numbers (digits + spelled-out quantities with units)
    for m in NUMBER_RE.finditer(text):
        s, e = m.start(), m.end()
        # Skip numbers already captured inside a date span (e.g., 2023 in "8 May, 2023")
        if any(ds <= s and e <= de for ds, de in date_spans):
            continue
        add("number", m.group(0))
    for m in SPELLED_NUM_UNIT_RE.finditer(text):
        s, e = m.start(), m.end()
        if any(ds <= s and e <= de for ds, de in date_spans):
            continue
        add("number", m.group(0))

    # 3. Named entities: quoted titles, acronyms, capitalized proper nouns
    for m in QUOTED_TITLE_RE.finditer(text):
        inner = m.group(1).strip()
        if len(inner) >= 2 and any(c.isalpha() for c in inner):
            # Only treat as a named entity/title if it starts with uppercase or is short (<= 6 words)
            if inner[0].isupper() and len(inner.split()) <= 6:
                add("entity", inner)

    for m in ACRONYM_RE.finditer(text):
        tok = m.group(1)
        if tok in NON_ENTITY_ACRONYMS or tok.lower() in spk_low:
            continue
        add("entity", tok)

    for m in PROPER_NOUN_RE.finditer(text):
        raw = m.group(1).strip()
        clean = raw[:-2] if raw.endswith("'s") else raw
        words = clean.split()
        low = clean.lower()
        if low in spk_low or low in NON_ENTITY_WORDS:
            continue
        # Single-word capitalized token at sentence start is usually just a regular capitalized word
        if len(words) == 1 and _is_sentence_start(text, m.start()):
            continue
        # Multi-word phrase starting at sentence start: strip leading non-entity word if needed
        if len(words) > 1 and _is_sentence_start(text, m.start()) and words[0].lower() in NON_ENTITY_WORDS:
            rest = " ".join(words[1:])
            if not rest or rest.lower() in NON_ENTITY_WORDS or rest.lower() in spk_low:
                continue
            clean = rest
            low = clean.lower()
        if all(w.lower() in NON_ENTITY_WORDS or w.lower() in spk_low for w in clean.split()):
            continue
        # Skip if already captured as a date or inside a quoted title
        if any(it.kind in ("date", "entity") and low in it.value.lower() for it in items):
            continue
        add("entity", clean)

    return items


def _item_survives(item: FidelityItem, combined_facts_lower: str) -> bool:
    """Return True if `item` survives in the combined text of linked fact(s)."""
    if not combined_facts_lower:
        return False
    val_low = item.value.lower()

    if item.kind == "number":
        # Require non-digit boundaries so "5" does not match inside "15"
        if re.search(rf"(?<![0-9]){re.escape(val_low)}(?![0-9])", combined_facts_lower):
            return True
        # Check digit equivalence for spelled-out numbers (e.g. "four months" <-> "4 months")
        parts = val_low.split()
        if len(parts) == 2 and parts[0] in SPELLED_TO_DIGIT:
            alt = f"{SPELLED_TO_DIGIT[parts[0]]} {parts[1]}"
            if re.search(rf"(?<![0-9]){re.escape(alt)}(?![a-z0-9])", combined_facts_lower):
                return True
        # Check comma-stripped digits (e.g., "1,000" <-> "1000")
        nodelim = val_low.replace(",", "").lstrip("$")
        if nodelim and re.search(rf"(?<![0-9]){re.escape(nodelim)}(?![0-9])", combined_facts_lower):
            return True
        return False

    if item.kind == "date":
        if re.search(rf"(?<![a-z0-9]){re.escape(val_low)}(?![a-z0-9])", combined_facts_lower):
            return True
        # Accept abbreviated month forms (e.g. "August" <-> "Aug")
        for full_m, abbr_m in MONTH_ABBREV.items():
            if full_m in val_low:
                alt = val_low.replace(full_m, abbr_m)
                if re.search(rf"(?<![a-z0-9]){re.escape(alt)}(?![a-z0-9])", combined_facts_lower):
                    return True
        # Accept reordered/abbreviated/ordinal date forms (e.g. "July 4, 2023" <-> "4th Jul 2023",
        # "May 5" <-> "May 5th", "Aug 5" <-> "August 5") when all significant normalized tokens
        # appear with exact word boundaries inside a compact <= 4-word span.
        abbr_to_full = {v: k for k, v in MONTH_ABBREV.items()}
        abbr_to_full["sept"] = "september"

        def _norm_date_tok(t: str) -> str:
            t = re.sub(r"^(\d{1,2})(?:st|nd|rd|th)$", r"\1", t)
            return abbr_to_full.get(t, t)

        toks = [
            _norm_date_tok(t)
            for t in re.findall(r"[a-z0-9]+", val_low)
            if t not in {"a", "the", "of", "on"}
        ]
        if toks:
            fact_words = [_norm_date_tok(t) for t in re.findall(r"[a-z0-9]+", combined_facts_lower)]
            win_len = max(len(toks) + 2, 4)
            tok_set = set(toks)
            for i in range(max(1, len(fact_words) - win_len + 1)):
                if tok_set.issubset(fact_words[i : i + win_len]):
                    return True
        return False

    if item.kind == "entity":
        if val_low in combined_facts_lower:
            return True
        # Strip punctuation/possessive differences
        norm_val = re.sub(r"[^a-z0-9\s+]", "", val_low).strip()
        norm_facts = re.sub(r"[^a-z0-9\s+]", "", combined_facts_lower)
        if norm_val and norm_val in norm_facts:
            return True
        return False

    return val_low in combined_facts_lower


def check_conversation(
    conv_id: str,
    turns: list[dict[str, Any]],
    dia_to_facts: dict[str, list[str]],
    speaker_names: set[str] | None = None,
) -> ConversationReport:
    """Run the mechanical fidelity gate on a single conversation."""
    report = ConversationReport(conv_id=conv_id)
    for t in turns:
        dia_id = t["dia_id"]
        text = t.get("text", "")
        blip = t.get("blip_caption", "")
        full_turn = f"{text} {blip}".strip() if blip else text
        items = extract_fidelity_items(full_turn, speaker_names=speaker_names)
        report.turns_checked += 1

        linked = dia_to_facts.get(dia_id, [])
        if not linked:
            report.omitted_turns += 1
        combined_lower = " ".join(linked).lower()

        turn_has_viol = False
        snippet = full_turn[:120]
        for it in items:
            if not _item_survives(it, combined_lower):
                turn_has_viol = True
                if it.kind == "number":
                    report.number_violations += 1
                elif it.kind == "date":
                    report.date_violations += 1
                else:
                    report.entity_violations += 1
                report.violations.append(
                    Violation(
                        dia_id=dia_id,
                        kind=it.kind,
                        missing_item=it.value,
                        turn_snippet=snippet,
                        linked_fact_count=len(linked),
                    )
                )
        if turn_has_viol:
            report.turns_with_violations += 1
    return report


def parse_obs_dia_ids(raw_did: Any, strict_step3_bug: bool = False) -> list[str]:
    """Parse observation dia_id links.

    When `strict_step3_bug=True`, reproduces the Step 2B/3 baseline parser
    (which failed to parse list-typed dia_id values).
    """
    if strict_step3_bug:
        return [d.strip() for d in str(raw_did).replace(",", ";").split(";") if d.strip()]
    if isinstance(raw_did, list):
        out: list[str] = []
        for x in raw_did:
            out.extend(parse_obs_dia_ids(x, strict_step3_bug=False))
        return out
    return [d.strip() for d in re.findall(r"D\d+:\d+", str(raw_did))]


def check_locomo_dataset(
    data: list[dict[str, Any]],
    facts_by_conv: dict[str, list[dict[str, Any]]] | None = None,
    use_baseline_observations: bool = False,
) -> dict[str, Any]:
    """Run the fidelity gate across all conversations in a LoCoMo-format dataset."""
    reports: list[ConversationReport] = []
    for ci, conv in enumerate(data):
        conv_id = str(conv.get("sample_id") or f"conv_{ci}")
        conv_obj = conv["conversation"]
        spk_names = {
            str(conv_obj.get("speaker_a", "")),
            str(conv_obj.get("speaker_b", "")),
        }
        snums = sorted(
            int(m.group(1))
            for k in conv_obj
            if (m := re.match(r"^session_(\d+)$", k)) and isinstance(conv_obj[k], list)
        )
        turns: list[dict[str, Any]] = []
        for sn in snums:
            for t in conv_obj[f"session_{sn}"]:
                turns.append(t)

        dia_to_facts: dict[str, list[str]] = defaultdict(list)
        if use_baseline_observations:
            for s_obs in conv.get("observation", {}).values():
                for items in s_obs.values():
                    for item in items:
                        if isinstance(item, list) and len(item) >= 2 and isinstance(item[0], str):
                            txt = item[0].strip()
                            for did in parse_obs_dia_ids(item[1], strict_step3_bug=True):
                                dia_to_facts[did].append(txt)
        elif facts_by_conv is not None:
            conv_facts = facts_by_conv.get(conv_id) or facts_by_conv.get(f"conv_{ci}") or []
            for fobj in conv_facts:
                parts = [fobj.get("fact", ""), fobj.get("verbatim", ""), fobj.get("event_date", "")]
                rendered = " ".join(p for p in parts if p).strip()
                for did in fobj.get("source_turns", []):
                    dia_to_facts[did].append(rendered)

        reports.append(check_conversation(conv_id, turns, dia_to_facts, speaker_names=spk_names))

    totals = {
        "conversations": len(reports),
        "turns_checked": sum(r.turns_checked for r in reports),
        "omitted_turns": sum(r.omitted_turns for r in reports),
        "turns_with_violations": sum(r.turns_with_violations for r in reports),
        "total_violations": sum(r.total_violations for r in reports),
        "by_kind": {
            "number": sum(r.number_violations for r in reports),
            "date": sum(r.date_violations for r in reports),
            "entity": sum(r.entity_violations for r in reports),
        },
    }
    return {
        "totals": totals,
        "per_conversation": [r.to_dict(include_violations=True) for r in reports],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Mechanical fidelity gate for neveremem atomic facts")
    ap.add_argument("--conversations", required=True, help="Path to LoCoMo-format conversations JSON")
    ap.add_argument("--facts", help="Path to extracted atomic facts JSON (keyed by conv_id or conv_N)")
    ap.add_argument("--baseline-observations", action="store_true", help="Check LoCoMo built-in observations")
    ap.add_argument("--json", action="store_true", help="Output full JSON report")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any violations exist")
    args = ap.parse_args()

    with open(args.conversations, encoding="utf-8") as fh:
        data = json.load(fh)

    facts_by_conv = None
    if args.facts:
        with open(args.facts, encoding="utf-8") as fh:
            facts_by_conv = json.load(fh)

    res = check_locomo_dataset(
        data,
        facts_by_conv=facts_by_conv,
        use_baseline_observations=args.baseline_observations,
    )

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        t = res["totals"]
        print(
            f"Fidelity Gate: {t['total_violations']} violations "
            f"(num={t['by_kind']['number']}, date={t['by_kind']['date']}, entity={t['by_kind']['entity']}) "
            f"across {t['turns_with_violations']}/{t['turns_checked']} turns "
            f"({t['omitted_turns']} omitted turns)"
        )
        for c in res["per_conversation"]:
            bk = c["by_kind"]
            print(
                f"  {c['conv_id']:14s}: {c['total_violations']:4d} violations "
                f"(num={bk['number']:3d}, date={bk['date']:3d}, ent={bk['entity']:3d}) | "
                f"omitted_turns={c['omitted_turns']:3d}/{c['turns_checked']:3d}"
            )

    if args.check and res["totals"]["total_violations"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
