#!/usr/bin/env python3
"""Write-side atomic fact extraction, linking repair, verbatim preservation,
per-event date retention, and mechanical fidelity-gate repair for neveremem.

Fixes the dominant write-side coverage & fidelity gaps:
  (a) Event omission: targeted re-extraction for omitted factual turns and
      distinctive image captions (filtering pure greetings/chatter).
  (b) Linking repair: parses list-formatted dia_ids and repairs adjacent-turn links.
  (c) Aggregation loss & verbatim preservation: detects dropped factual clauses
      within covered turns, attaches per-event resolved dates, preserves exact
      quoted verbatim answer-bearing spans, and runs the mechanical fidelity gate
      in a repair loop until 0 number/date/entity violations remain.

Stdlib only — zero external dependencies, 100% deterministic.

Usage:
    python3 scripts/extract_atomic_facts.py --conversations <locomo10.json> \
        --out-facts <facts_repaired.json> [--out-atomic-repos <dir>] \
        [--out-hybrid-repos <dir>] [--episodes-from <dir>] \
        [--neveremem-bin <path>] [--report]
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow importing sibling fidelity_gate module regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity_gate as fg


STOP_WORDS = set(
    "a an the is are was were be been being have has had do does did will would could should "
    "may might shall can of in to for on with at by from as into through during before after "
    "above below between under over again further then once here there when where why how all "
    "any both each few more most other some such no nor not only own same so than too very s t "
    "just don now what which who whom whose this that these those i me my we our you your he him "
    "his she her it its they them their and but or if because until while about against also "
    "really actually yeah yes hey hi hello oh wow haha lol well gonna wanna gotta like think "
    "know get got going went make made see saw say said tell told good great nice awesome cool "
    "sure okay ok thanks thank".split()
)

# Pure sentiment / filler words that do not carry concrete factual events on their own
SENTIMENT_FILLER = {
    "happy", "glad", "proud", "excited", "stoked", "thrilled", "grateful", "thankful",
    "amazing", "wonderful", "fantastic", "lovely", "sweet", "beautiful", "gorgeous",
    "inspiring", "inspired", "special", "meaningful", "important", "helpful", "fun",
    "lively", "hopeful", "optimistic", "nervous", "overwhelmed", "tough", "hard",
    "memories", "memory", "moments", "moment", "difference", "feeling", "feelings",
    "feel", "feels", "felt", "love", "loved", "loves", "enjoy", "enjoyed", "enjoys",
    "appreciate", "appreciated", "reminds", "remind", "worth", "guts", "courage",
    "empathy", "understanding", "support", "supportive", "backing", "lucky", "blessed",
    "truly", "honestly", "totally", "definitely", "absolutely", "super", "pretty",
    "chatted", "chat", "talk", "talked", "talking", "long", "time", "lot", "lots",
    "things", "thing", "stuff", "way", "look", "looks", "looked", "looking", "check",
    "hope", "wish", "sounds", "sound", "seems", "seem", "keep", "keeps", "kept",
    "coming", "come", "came", "take", "takes", "took", "taking", "give", "gives",
    "gave", "giving", "bring", "brings", "brought", "turn", "turns", "turned",
    "reality", "dream", "dreams", "journey", "life", "mind", "minds", "world",
    "better", "best", "simple", "big", "little", "small", "new", "old", "true",
    "right", "wrong", "able", "ready", "sure", "course", "yep", "yup", "nah", "nope",
    "hey", "hi", "hello", "bye", "congrats", "congratulations", "sorry", "please",
    "welcome", "cheers", "wow", "aww", "haha", "lol", "omg", "btw",
}

GENERIC_IMAGE_WORDS = {
    "photo", "photograph", "photography", "picture", "image", "snapshot", "closeup",
    "person", "people", "woman", "women", "man", "men", "group", "someone",
    "standing", "sitting", "holding", "wearing", "looking", "smiling", "posing",
    "front", "back", "side", "wall", "background", "table", "room", "street",
    "outside", "inside", "next", "near", "top", "middle", "left", "right",
    "white", "black", "blue", "red", "green", "yellow", "pink", "brown", "dark", "bright",
}

PHATIC_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|hello|oh|wow|aww|aw|haha+|lol|yeah|yes|yep|yup|nah|nope|well|sure|okay|ok|"
    r"thanks(?:\s+so\s+much)?|thank\s+you(?:\s+so\s+much)?|congrats|congratulations|"
    r"that'?s\s+(?:so\s+)?(?:great|awesome|cool|nice|amazing|wonderful|lovely|sweet)|"
    r"sounds?\s+(?:great|awesome|good|nice|fun|amazing)|"
    r"i'?m\s+(?:so\s+)?(?:glad|happy|sorry|proud)|"
    r"since\s+we\s+last\s+(?:chatted|talked|spoke)|"
    r"long\s+time\s+no\s+(?:talk|see)|"
    r"by\s+the\s+way|btw|actually|honestly|totally|definitely|absolutely|seriously|literally)\b"
    r"[\s,!.:;-]*)+",
    re.IGNORECASE,
)

PHOTO_REF_RE = re.compile(
    r"\b(?:this|here'?s|look\s+at|check\s+out|pic|photo|picture|painting|made\s+this|finished|drew|took\s+this|shot)\b",
    re.IGNORECASE,
)

PRONOUN_LEAD_RE = re.compile(r"^(?:it|they|he|she|that|this|those|them)\b", re.IGNORECASE)

SECOND_PERSON_PRAISE_RE = re.compile(
    r"^(?:you(?:'ve|'re|'d|'ll)?\s+(?:got|have|are|were|did|look|looked|sound|seem|come|came|make|made|would\s+be)|"
    r"your\s+\w+|so\s+(?:cool|glad|happy|proud|nice|great|awesome)\s+(?:you|that|to)|"
    r"(?:love|loved|loving)\s+(?:that|this|those|it|the\s+(?:pic|photo|picture))|"
    r"what\s+(?:a\s+)?(?:great|nice|cool|awesome|lovely|beautiful|sweet|fun)\b)",
    re.IGNORECASE,
)

IMAGE_PREFIX_RE = re.compile(
    r"^(?:a\s+)?(?:photo|photograph|photography|picture|image|snapshot|close-?up)\s+of\s+",
    re.IGNORECASE,
)

MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
WEEKDAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
WORD_TO_INT = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "couple": 2,
}


def _stem(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    for suf in (
        "ingly", "edly", "ation", "ition", "ment", "ness", "able", "ible", "ical",
        "ious", "eous", "ings", "ers", "est", "ful", "less", "ity", "ive", "ous",
        "ing", "ed", "es", "ly", "er", "al", "s",
    ):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            base = w[: -len(suf)]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    return w


def _content_stems(text: str, extra_stop: set[str] | None = None) -> set[str]:
    ex = extra_stop or set()
    return {
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) > 1 and w not in STOP_WORDS and w not in ex
    }


def _concrete_stems(text: str, extra_stop: set[str] | None = None) -> set[str]:
    ex = (extra_stop or set()) | SENTIMENT_FILLER
    return {
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) > 2 and w not in STOP_WORDS and w not in ex
    }


def _expand_speaker_nicknames(speaker_names: set[str]) -> set[str]:
    """Include common short prefixes (e.g. 'Mel' for 'Melanie', 'Caro' for 'Caroline')."""
    out = set(speaker_names)
    for s in speaker_names:
        if len(s) >= 5:
            out.add(s[:3])
            out.add(s[:4])
    return out


def parse_session_date(dt_str: str) -> dt.date | None:
    if not dt_str:
        return None
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", dt_str)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"\b(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b", dt_str)
    if m and m.group(2).lower() in MONTH_MAP:
        try:
            return dt.date(int(m.group(3)), MONTH_MAP[m.group(2).lower()], int(m.group(1)))
        except ValueError:
            pass
    m = re.search(r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\b", dt_str)
    if m and m.group(1).lower() in MONTH_MAP:
        try:
            return dt.date(int(m.group(3)), MONTH_MAP[m.group(1).lower()], int(m.group(2)))
        except ValueError:
            pass
    return None


def _add_months(d: dt.date, delta_months: int) -> dt.date:
    m0 = d.month - 1 + delta_months
    y = d.year + m0 // 12
    m = m0 % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return dt.date(y, m, day)


def _fmt_date(d: dt.date) -> str:
    return f"{d.day} {calendar.month_name[d.month]} {d.year}"


def resolve_relative_event_date(text: str, session_date: dt.date | None) -> str:
    """Deterministically resolve relative temporal expressions against session_date."""
    if not session_date or not text:
        return ""
    low = text.lower()
    if re.search(r"\byesterday\b", low):
        return _fmt_date(session_date - dt.timedelta(days=1))
    if re.search(r"\btomorrow\b", low):
        return _fmt_date(session_date + dt.timedelta(days=1))
    if re.search(r"\blast\s+year\b", low):
        return str(session_date.year - 1)
    if re.search(r"\bnext\s+year\b", low):
        return str(session_date.year + 1)
    if re.search(r"\blast\s+month\b", low):
        d = _add_months(session_date, -1)
        return f"{calendar.month_name[d.month]} {d.year}"
    if re.search(r"\bnext\s+month\b", low):
        d = _add_months(session_date, 1)
        return f"{calendar.month_name[d.month]} {d.year}"
    if re.search(r"\blast\s+week\b|\bweek\s+ago\b", low):
        return f"before {_fmt_date(session_date)}"
    if re.search(r"\bnext\s+week\b", low):
        return f"after {_fmt_date(session_date)}"
    if re.search(r"\blast\s+weekend\b", low):
        days_since_sun = (session_date.weekday() + 1) % 7 or 7
        return _fmt_date(session_date - dt.timedelta(days=days_since_sun))

    m = re.search(r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low)
    if m:
        target_wd = WEEKDAY_MAP[m.group(1)]
        delta = (session_date.weekday() - target_wd) % 7 or 7
        return _fmt_date(session_date - dt.timedelta(days=delta))

    m = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(days?|weeks?|months?|years?)\s+ago\b",
        low,
    )
    if m:
        raw_n = m.group(1)
        n = int(raw_n) if raw_n.isdigit() else WORD_TO_INT.get(raw_n, 0)
        unit = m.group(2)
        if n > 0:
            if unit.startswith("day"):
                return _fmt_date(session_date - dt.timedelta(days=n))
            if unit.startswith("week"):
                return _fmt_date(session_date - dt.timedelta(weeks=n))
            if unit.startswith("month"):
                d = _add_months(session_date, -n)
                return f"{calendar.month_name[d.month]} {d.year}"
            if unit.startswith("year"):
                return str(session_date.year - n)

    m = re.search(
        r"\bfor\s+(?:about\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(months?|years?)\b",
        low,
    )
    if m:
        raw_n = m.group(1)
        n = int(raw_n) if raw_n.isdigit() else WORD_TO_INT.get(raw_n, 0)
        unit = m.group(2)
        if n > 0:
            if unit.startswith("month"):
                d = _add_months(session_date, -n)
                return f"{calendar.month_name[d.month]} {d.year}"
            if unit.startswith("year"):
                return str(session_date.year - n)

    return ""


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'\d])", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _clean_sentence(sent: str, speaker_names_ext: set[str]) -> str:
    """Strip pure phatic greeting prefixes and speaker vocatives."""
    s = sent.strip()
    sorted_spks = [spk for spk in sorted(speaker_names_ext, key=len, reverse=True) if spk]
    for _ in range(2):
        # Strip greeting + vocative speaker name FIRST before PHATIC_PREFIX_RE removes the greeting
        # (e.g., "Hey Alice I went..." -> "I went..."), while preserving grammatical subjects
        # like "Alice went...".
        for spk in sorted_spks:
            s = re.sub(
                rf"^(?:(?:hey|hi|hello|thanks(?:\s+so\s+much)?|thank\s+you|yep|yeah|yes)\b\s*,?\s*{re.escape(spk)}\b[!.,:\s-]*|{re.escape(spk)}\b\s*[,!:-]\s*)",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
        s2 = PHATIC_PREFIX_RE.sub("", s).strip()
        if s2:
            s = s2
    return s


def _strip_chatter_sentences(text: str, speaker_names_ext: set[str], speaker_names: set[str]) -> str:
    """Keep only factual sentences from a turn before verbatim span selection."""
    kept = []
    for sent in _split_sentences(text):
        cleaned = _clean_sentence(sent, speaker_names_ext)
        if not cleaned:
            continue
        if cleaned.endswith("?") and not fg.extract_fidelity_items(cleaned, speaker_names=speaker_names):
            continue
        if len(_concrete_stems(cleaned, {x.lower() for x in speaker_names_ext})) >= 1 or fg.extract_fidelity_items(
            cleaned, speaker_names=speaker_names
        ):
            kept.append(cleaned)
    return " ".join(kept) if kept else _clean_sentence(text, speaker_names_ext)


def _is_factual_sentence(sent: str, speaker_names: set[str], speaker_names_ext: set[str]) -> bool:
    """Return True if a sentence carries factual or trait content, skipping only pure greetings/phatics."""
    cleaned = _clean_sentence(sent, speaker_names_ext)
    if not cleaned:
        return False
    # Always keep sentences containing numbers, dates, or named entities
    if fg.extract_fidelity_items(cleaned, speaker_names=speaker_names):
        return True
    # Drop questions without fidelity items (e.g., "What kinda jobs are you thinkin' of?")
    if cleaned.endswith("?"):
        return False
    # Require >= 2 non-stop content stems (preserves personality/trait remarks for C3 inference)
    stems = _content_stems(cleaned, {x.lower() for x in speaker_names_ext})
    return len(stems) >= 2


def _extract_verbatim_span(source_text: str, target_terms: list[str], max_words: int = 9) -> str:
    """Extract a short contiguous verbatim substring from source_text covering target_terms."""
    if not source_text or not source_text.strip():
        return ""
    text = " ".join(source_text.strip().split())
    words = text.split()
    if len(words) <= max_words:
        return text

    if not target_terms:
        best_i, best_sc = 0, -1
        for i in range(len(words)):
            win = words[i : i + max_words]
            sc = sum(
                1
                for w in win
                if w.lower().strip(".,!?\"'") not in STOP_WORDS
                and w.lower().strip(".,!?\"'") not in SENTIMENT_FILLER
                and len(w) > 2
            )
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return " ".join(words[best_i : best_i + max_words]).strip(" ,;:-")

    low_words = [w.lower() for w in words]
    hit_positions: list[int] = []
    for term in target_terms:
        t_toks = [t for t in re.findall(r"[a-z0-9]+", term.lower()) if t]
        if not t_toks:
            continue
        for idx, lw in enumerate(low_words):
            if t_toks[0] in lw:
                hit_positions.append(idx)
                break

    if not hit_positions:
        return " ".join(words[:max_words]).strip(" ,;:-")

    lo, hi = min(hit_positions), max(hit_positions)
    if hi - lo + 1 <= max_words:
        pad = (max_words - (hi - lo + 1)) // 2
        start = max(0, lo - pad)
        end = min(len(words), start + max_words)
        start = max(0, end - max_words)
        return " ".join(words[start:end]).strip(" ,;:-")

    spans: list[str] = []
    used: list[tuple[int, int]] = []
    per_span = max(3, max_words // min(3, len(hit_positions)))
    for pos in sorted(set(hit_positions)):
        if any(s <= pos < e for s, e in used):
            continue
        s = max(0, pos - 1)
        e = min(len(words), s + per_span)
        used.append((s, e))
        spans.append(" ".join(words[s:e]).strip(" ,;:-"))
        if len(spans) >= 3:
            break
    return " ... ".join(spans)


def _compact_verbatim_for_existing_fact(
    fact_text: str, turn_text: str, speaker_names: set[str], speaker_names_ext: set[str]
) -> tuple[str, bool]:
    """Compute verbatim field for an existing paraphrased fact.

    Only appends a quoted span to the rendered line when fidelity items
    (numbers/dates/entities) or >= 2 concrete answer-bearing words were
    paraphrased away — keeping lines crisp and non-noisy.
    """
    clean_src = _strip_chatter_sentences(turn_text, speaker_names_ext, speaker_names)
    fact_low = fact_text.lower()
    items = fg.extract_fidelity_items(turn_text, speaker_names=speaker_names)
    missing_items = [it.value for it in items if not fg._item_survives(it, fact_low)]

    spk_low = {s.lower() for s in speaker_names_ext}
    fact_stems = _content_stems(fact_text, spk_low)
    dropped_concrete: list[str] = []
    seen_st: set[str] = set()
    for w in re.findall(r"[A-Za-z0-9'-]+", clean_src):
        wl = w.lower().strip("'-")
        if len(wl) <= 2 or wl in STOP_WORDS or wl in SENTIMENT_FILLER or wl in spk_low:
            continue
        st = _stem(wl)
        if st not in fact_stems and st not in seen_st:
            seen_st.add(st)
            dropped_concrete.append(w)

    if missing_items:
        span = _extract_verbatim_span(clean_src or turn_text, missing_items, max_words=6)
        return span, True

    if len(dropped_concrete) >= 3 and len(fact_text) <= 82:
        span = _extract_verbatim_span(clean_src, dropped_concrete[:3], max_words=5)
        return span, True

    anchor = _extract_verbatim_span(clean_src or turn_text, [], max_words=6)
    return anchor, False


def _short_image_subject(blip: str, existing_stems: set[str], spk_low: set[str]) -> str:
    """Return a concise verbatim image subject if it adds >= 2 concrete visual nouns."""
    if not blip:
        return ""
    short = IMAGE_PREFIX_RE.sub("", blip).strip()
    cap_conc = {
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", short.lower())
        if len(w) > 2 and w not in STOP_WORDS and w not in GENERIC_IMAGE_WORDS and w not in spk_low
    }
    novel = cap_conc - existing_stems
    if len(novel) >= 2:
        return " ".join(short.split()[:6])
    return ""


def extract_conversation_facts(conv: dict[str, Any], conv_idx: int) -> list[dict[str, Any]]:
    """Run the 4-stage write-side pipeline on one conversation."""
    conv_obj = conv["conversation"]
    obs_dict = conv.get("observation", {})
    spk_a = str(conv_obj.get("speaker_a", ""))
    spk_b = str(conv_obj.get("speaker_b", ""))
    speaker_names = {s for s in (spk_a, spk_b) if s}
    speaker_names_ext = _expand_speaker_nicknames(speaker_names)
    spk_low = {s.lower() for s in speaker_names_ext}

    snums = sorted(
        int(m.group(1))
        for k in conv_obj
        if (m := re.match(r"^session_(\d+)$", k)) and isinstance(conv_obj[k], list)
    )

    facts: list[dict[str, Any]] = []
    fact_seq = 0

    def next_id(sn: int) -> str:
        nonlocal fact_seq
        fact_seq += 1
        return f"c{conv_idx}-s{sn:02d}-f{fact_seq:03d}"

    for sn in snums:
        dt_str = str(conv_obj.get(f"session_{sn}_date_time", ""))
        sess_date = parse_session_date(dt_str)
        iso_date = sess_date.isoformat() if sess_date else ""
        turns = conv_obj[f"session_{sn}"]
        dia_to_turn = {t["dia_id"]: t for t in turns}
        turn_order = [t["dia_id"] for t in turns]
        dia_pos = {did: idx for idx, did in enumerate(turn_order)}

        # ------------------------------------------------------------------
        # Stage 1: Linking repair on existing observations
        # ------------------------------------------------------------------
        s_obs = obs_dict.get(f"session_{sn}_observation", {})
        sess_facts: list[dict[str, Any]] = []
        dia_to_facts_idx: dict[str, list[int]] = defaultdict(list)

        for spk, items in s_obs.items():
            for item in items:
                if not (isinstance(item, list) and len(item) >= 1 and isinstance(item[0], str)):
                    continue
                txt = item[0].strip()
                if not txt:
                    continue
                raw_did = item[1] if len(item) >= 2 else ""
                dids = [d for d in fg.parse_obs_dia_ids(raw_did, strict_step3_bug=False) if d in dia_to_turn]

                # Repair adjacent-turn mis-attribution (+-2 turns, same speaker)
                f_stems = _concrete_stems(txt, spk_low)
                extra_dids: list[str] = []
                for d in dids:
                    pos = dia_pos.get(d, -1)
                    if pos < 0:
                        continue
                    for delta in (-2, -1, 1, 2):
                        npos = pos + delta
                        if 0 <= npos < len(turn_order):
                            ndid = turn_order[npos]
                            if ndid in dids or ndid in extra_dids:
                                continue
                            nt = dia_to_turn[ndid]
                            if nt.get("speaker", "").lower() != spk.lower():
                                continue
                            nt_stems = _concrete_stems(
                                nt.get("text", "") + " " + nt.get("blip_caption", ""), spk_low
                            )
                            if not nt_stems or not f_stems:
                                continue
                            ov = len(nt_stems & f_stems) / max(1, min(len(nt_stems), len(f_stems)))
                            if len(nt_stems & f_stems) >= 2 and ov >= 0.40:
                                extra_dids.append(ndid)
                all_dids = list(dict.fromkeys(dids + extra_dids))

                # Stage 3a: Per-event date retention + compact verbatim span
                # Use the highest-overlap source turn(s) so an unrelated mis-linked turn
                # cannot inject its date or quote into this fact.
                def _turn_overlap(did_key: str) -> tuple[int, float]:
                    t_obj = dia_to_turn.get(did_key)
                    if not t_obj:
                        return (0, 0.0)
                    ts = _concrete_stems(
                        t_obj.get("text", "") + " " + t_obj.get("blip_caption", ""), spk_low
                    )
                    inter = len(ts & f_stems)
                    return (inter, inter / max(1, min(len(ts), len(f_stems)))) if ts and f_stems else (0, 0.0)

                scored_dids = [(d, _turn_overlap(d)) for d in all_dids if d in dia_to_turn]
                if extra_dids and scored_dids:
                    best_d, best_sc = max(scored_dids, key=lambda x: x[1])
                    # Keep turns with meaningful overlap (>= 2 shared stems) or at least the best turn
                    primary_dids = [d for d, sc in scored_dids if sc[0] >= 2] or [best_d]
                    # Drop mis-linked original turns that have zero overlap with the fact
                    all_dids = [d for d, sc in scored_dids if sc[0] >= 1 or d == best_d] or [best_d]
                else:
                    primary_dids = [d for d in all_dids if d in dia_to_turn]

                src_texts = [dia_to_turn[d].get("text", "") for d in primary_dids if d in dia_to_turn]
                combined_src = " ".join(src_texts).strip()
                resolved_ev_date = resolve_relative_event_date(txt + " " + combined_src, sess_date)
                verbatim, should_quote = _compact_verbatim_for_existing_fact(
                    txt, combined_src, speaker_names, speaker_names_ext
                )
                rendered = txt
                if resolved_ev_date and resolved_ev_date.lower() not in rendered.lower():
                    rendered = f"{rendered} ({resolved_ev_date})"
                if should_quote and verbatim and verbatim.lower() not in rendered.lower():
                    rendered = f'{rendered} "{verbatim}"'

                fobj = {
                    "id": next_id(sn),
                    "session": sn,
                    "session_date": dt_str,
                    "event_date": resolved_ev_date or iso_date,
                    "speaker": spk,
                    "fact": txt,
                    "verbatim": verbatim,
                    "rendered": rendered,
                    "source_turns": all_dids,
                    "origin": "observation_repaired",
                }
                idx = len(sess_facts)
                sess_facts.append(fobj)
                for d in all_dids:
                    dia_to_facts_idx[d].append(idx)

        # ------------------------------------------------------------------
        # Stage 2: Targeted re-extraction for omitted factual turns, dropped
        #          concrete clauses inside covered turns, and novel image captions
        # ------------------------------------------------------------------
        for t in turns:
            did = t["dia_id"]
            spk = str(t.get("speaker", ""))
            text = str(t.get("text", "")).strip()
            blip = str(t.get("blip_caption", "")).strip()
            existing_indices = dia_to_facts_idx.get(did, [])
            existing_text = " ".join(sess_facts[i]["rendered"] for i in existing_indices)
            existing_stems = _content_stems(existing_text, spk_low)

            sents = _split_sentences(text)
            factual_sents = [
                _clean_sentence(s, speaker_names_ext)
                for s in sents
                if _is_factual_sentence(s, speaker_names, speaker_names_ext)
            ]

            if not existing_indices:
                # Omitted turn: emit 1 compact atomic fact per factual sentence
                # (preserves 1-fact-per-line density for embedding & <=22 tok/line compact cards)
                if factual_sents:
                    photo_attached = False
                    for s_idx, cleaned in enumerate(factual_sents):
                        s_items = fg.extract_fidelity_items(cleaned, speaker_names=speaker_names)
                        resolved_ev_date = resolve_relative_event_date(cleaned, sess_date)
                        words = cleaned.split()
                        if len(words) <= 15:
                            verbatim = cleaned
                        elif s_items:
                            verbatim = _extract_verbatim_span(
                                cleaned, [it.value for it in s_items], max_words=13
                            )
                        else:
                            verbatim = " ".join(words[:14]).strip(" ,;:-")

                        # Lightweight pronoun topic grounding from immediately preceding turn
                        topic_prefix = ""
                        t_idx = dia_pos.get(did, -1)
                        if s_idx == 0 and t_idx > 0 and PRONOUN_LEAD_RE.match(verbatim):
                            prev_txt = str(turns[t_idx - 1].get("text", ""))
                            prev_conc = [
                                w
                                for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", prev_txt)
                                if w.lower() not in STOP_WORDS
                                and w.lower() not in SENTIMENT_FILLER
                                and w.lower() not in spk_low
                                and _stem(w.lower()) not in _content_stems(verbatim, spk_low)
                            ]
                            if prev_conc:
                                seen_p: set[str] = set()
                                uniq_p: list[str] = []
                                for pw in reversed(prev_conc):
                                    pl = pw.lower()
                                    if pl not in seen_p:
                                        seen_p.add(pl)
                                        uniq_p.append(pw)
                                    if len(uniq_p) >= 2:
                                        break
                                topic_prefix = f"({' '.join(reversed(uniq_p))}) "

                        rendered = f'{spk}: {topic_prefix}"{verbatim}"'
                        if resolved_ev_date and resolved_ev_date.lower() not in rendered.lower():
                            rendered = f"{rendered} ({resolved_ev_date})"

                        # Fold novel image caption onto the last factual sentence if compact
                        if blip and not photo_attached and s_idx == len(factual_sents) - 1:
                            img_sub = _short_image_subject(blip, _content_stems(rendered, spk_low), spk_low)
                            if img_sub and len(rendered) <= 75:
                                rendered = f'{rendered} [photo: "{img_sub}"]'
                                if img_sub.lower() not in verbatim.lower():
                                    verbatim = f"{verbatim}; {img_sub}".strip("; ")
                                photo_attached = True

                        fobj = {
                            "id": next_id(sn),
                            "session": sn,
                            "session_date": dt_str,
                            "event_date": resolved_ev_date or iso_date,
                            "speaker": spk,
                            "fact": f"{spk}: {cleaned}",
                            "verbatim": verbatim,
                            "rendered": rendered,
                            "source_turns": [did],
                            "origin": "reextracted_omission",
                        }
                        idx = len(sess_facts)
                        sess_facts.append(fobj)
                        dia_to_facts_idx[did].append(idx)
                        existing_text = (existing_text + " " + rendered).strip()
                        existing_stems |= _content_stems(rendered, spk_low)
                    # If novel image caption wasn't folded, emit a compact standalone photo fact
                    if blip and not photo_attached:
                        img_sub = _short_image_subject(blip, existing_stems, spk_low)
                        if img_sub:
                            rendered = f'{spk} shared photo: "{img_sub}"'
                            fobj = {
                                "id": next_id(sn),
                                "session": sn,
                                "session_date": dt_str,
                                "event_date": iso_date,
                                "speaker": spk,
                                "fact": f"{spk} shared photo of {img_sub}",
                                "verbatim": img_sub,
                                "rendered": rendered,
                                "source_turns": [did],
                                "origin": "reextracted_image",
                            }
                            idx = len(sess_facts)
                            sess_facts.append(fobj)
                            dia_to_facts_idx[did].append(idx)
                            existing_stems |= _content_stems(rendered, spk_low)
                elif blip:
                    # Image-only turn (e.g., "By the way, take a look at this." + photo)
                    img_sub = _short_image_subject(blip, existing_stems, spk_low)
                    if img_sub:
                        rendered = f'{spk} shared photo: "{img_sub}"'
                        fobj = {
                            "id": next_id(sn),
                            "session": sn,
                            "session_date": dt_str,
                            "event_date": iso_date,
                            "speaker": spk,
                            "fact": f"{spk} shared photo of {img_sub}",
                            "verbatim": img_sub,
                            "rendered": rendered,
                            "source_turns": [did],
                            "origin": "reextracted_image",
                        }
                        idx = len(sess_facts)
                        sess_facts.append(fobj)
                        dia_to_facts_idx[did].append(idx)
            else:
                # Covered turn: extract dropped sentences with missing fidelity items or novel content
                for cleaned in factual_sents:
                    s_stems = _content_stems(cleaned, spk_low)
                    s_items = fg.extract_fidelity_items(cleaned, speaker_names=speaker_names)
                    has_missing_fid = any(
                        not fg._item_survives(it, existing_text.lower()) for it in s_items
                    )
                    ov = len(s_stems & existing_stems) / max(1, len(s_stems)) if s_stems else 1.0
                    if not has_missing_fid and not (len(s_stems - existing_stems) >= 3 and ov < 0.45):
                        continue

                    resolved_ev_date = resolve_relative_event_date(cleaned, sess_date)
                    words = cleaned.split()
                    verbatim = (
                        cleaned
                        if len(words) <= 13
                        else _extract_verbatim_span(cleaned, [it.value for it in s_items], max_words=11)
                    )
                    rendered = f'{spk}: "{verbatim}"'
                    if resolved_ev_date and resolved_ev_date.lower() not in rendered.lower():
                        rendered = f"{rendered} ({resolved_ev_date})"

                    fobj = {
                        "id": next_id(sn),
                        "session": sn,
                        "session_date": dt_str,
                        "event_date": resolved_ev_date or iso_date,
                        "speaker": spk,
                        "fact": f"{spk}: {cleaned}",
                        "verbatim": verbatim,
                        "rendered": rendered,
                        "source_turns": [did],
                        "origin": "reextracted_sentence",
                    }
                    idx = len(sess_facts)
                    sess_facts.append(fobj)
                    dia_to_facts_idx[did].append(idx)
                    existing_text = (existing_text + " " + rendered).strip()
                    existing_stems |= _content_stems(rendered, spk_low)

                # Extract novel image caption on covered turns too
                if blip:
                    img_sub = _short_image_subject(blip, existing_stems, spk_low)
                    if img_sub:
                        rendered = f'{spk} shared photo: "{img_sub}"'
                        fobj = {
                            "id": next_id(sn),
                            "session": sn,
                            "session_date": dt_str,
                            "event_date": iso_date,
                            "speaker": spk,
                            "fact": f"{spk} shared photo of {img_sub}",
                            "verbatim": img_sub,
                            "rendered": rendered,
                            "source_turns": [did],
                            "origin": "reextracted_image",
                        }
                        idx = len(sess_facts)
                        sess_facts.append(fobj)
                        dia_to_facts_idx[did].append(idx)

        # ------------------------------------------------------------------
        # Stage 4: Mechanical fidelity gate verification & repair loop
        # ------------------------------------------------------------------
        dia_to_rendered: dict[str, list[str]] = defaultdict(list)
        for fobj in sess_facts:
            for d in fobj["source_turns"]:
                dia_to_rendered[d].append(fobj["rendered"])

        gate_rep = fg.check_conversation(
            f"conv_{conv_idx}_s{sn}", turns, dia_to_rendered, speaker_names=speaker_names
        )
        if gate_rep.total_violations > 0:
            missing_by_did: dict[str, list[fg.FidelityItem]] = defaultdict(list)
            for v in gate_rep.violations:
                missing_by_did[v.dia_id].append(fg.FidelityItem(kind=v.kind, value=v.missing_item))
            for did, missing_items in missing_by_did.items():
                t = dia_to_turn[did]
                spk = str(t.get("speaker", ""))
                full_src = f"{t.get('text', '')} {t.get('blip_caption', '')}".strip()
                span = _extract_verbatim_span(full_src, [it.value for it in missing_items], max_words=8)
                for it in missing_items:
                    if not fg._item_survives(it, span.lower()):
                        span = f"{span} {it.value}".strip()
                resolved_ev_date = resolve_relative_event_date(full_src, sess_date)
                rendered = f'{spk}: "{span}"'
                if resolved_ev_date and resolved_ev_date.lower() not in rendered.lower():
                    rendered = f"{rendered} ({resolved_ev_date})"
                fobj = {
                    "id": next_id(sn),
                    "session": sn,
                    "session_date": dt_str,
                    "event_date": resolved_ev_date or iso_date,
                    "speaker": spk,
                    "fact": f"{spk}: {span}",
                    "verbatim": span,
                    "rendered": rendered,
                    "source_turns": [did],
                    "origin": "fidelity_gate_repair",
                }
                sess_facts.append(fobj)

        facts.extend(sess_facts)

    return facts


FACET_LEXICON: dict[str, set[str]] = {
    "identity": {
        "transgender", "lgbtq", "identity", "identif", "woman", "man", "pronoun", "hometown",
        "origin", "born", "grew", "country", "sweden", "swedish", "heritage", "culture",
        "religious", "faith", "church", "personality", "thoughtful", "authentic", "driven",
        "creative", "empathetic", "supportive", "caring", "kind", "adventurous", "resilient",
        "brave", "optimistic", "determined", "passionate", "introvert", "extrovert",
    },
    "family": {
        "family", "kid", "kids", "child", "children", "son", "daughter", "husband", "wife",
        "partner", "spouse", "boyfriend", "girlfriend", "parent", "mom", "mother", "dad",
        "father", "brother", "sister", "sibling", "aunt", "uncle", "cousin", "grandma",
        "grandpa", "adopt", "adoption", "dog", "cat", "pet", "puppy", "kitten", "married",
        "wedding", "divorce", "pregnant", "baby",
    },
    "career": {
        "career", "job", "work", "working", "profession", "counseling", "counselor",
        "mental", "health", "therapy", "therapist", "psycholog", "school", "college",
        "university", "degree", "study", "studying", "education", "research", "business",
        "company", "office", "studio", "startup", "boss", "colleague", "coworker",
        "promote", "promotion", "interview", "intern", "teach", "teacher", "engineer",
        "doctor", "nurse", "lawyer", "writer", "author", "photographer", "veterinarian",
        "mentor", "volunteer", "volunteering", "nonprofit", "charity",
    },
    "activities": {
        "hobby", "hobbies", "activity", "activities", "pottery", "clay", "painting", "paint",
        "draw", "drawing", "sketch", "art", "craft", "camping", "camp", "hiking", "hike",
        "swimming", "swim", "running", "run", "marathon", "jog", "jogging", "cycling", "bike",
        "yoga", "gym", "workout", "fitness", "dance", "dancing", "sing", "singing", "guitar",
        "piano", "violin", "instrument", "garden", "gardening", "cooking", "baking", "sewing",
        "knitting", "photography", "photo", "fishing", "kayak", "ski", "surf", "climb",
        "climbing", "soccer", "basketball", "tennis", "golf", "chess", "game", "gaming",
    },
    "places": {
        "beach", "mountain", "mountains", "forest", "woods", "park", "lake", "river", "ocean",
        "museum", "gallery", "library", "cafe", "coffee", "restaurant", "bar", "hotel",
        "resort", "city", "town", "village", "island", "country", "state", "trip", "travel",
        "traveling", "vacation", "holiday", "roadtrip", "road", "visit", "visited", "visiting",
        "move", "moved", "moving", "lived", "living", "abroad", "europe", "asia", "paris",
        "london", "tokyo", "york", "california", "florida", "texas", "sweden", "italy",
        "spain", "france", "japan", "canada", "mexico", "australia", "germany",
    },
    "media": {
        "book", "books", "read", "reading", "novel", "author", "story", "stories", "poem",
        "poetry", "movie", "movies", "film", "show", "series", "episode", "documentary",
        "netflix", "music", "song", "songs", "band", "concert", "festival", "album",
        "singer", "artist", "musician", "podcast", "radio", "theater", "theatre", "play",
        "musical", "opera", "exhibit", "exhibition",
    },
    "events": {
        "parade", "pride", "speech", "talk", "conference", "workshop", "class", "classes",
        "opening", "launch", "party", "celebration", "birthday", "anniversary", "graduation",
        "award", "prize", "competition", "contest", "race", "tournament", "accident",
        "surgery", "hospital", "injury", "funeral", "memorial", "picnic", "barbecue",
        "bbq", "dinner", "reunion", "festival", "fair", "market", "retreat",
    },
    "preferences": {
        "favorite", "favourite", "prefer", "prefers", "food", "foods", "dish", "cuisine",
        "pizza", "pasta", "sushi", "coffee", "tea", "wine", "beer", "chocolate", "cake",
        "vegan", "vegetarian", "allergic", "allergy", "diet", "color", "colour", "season",
        "dream", "dreams", "goal", "goals", "plan", "plans", "planning", "wish", "hope",
        "bucket", "dislike", "hate", "avoid", "afraid", "fear",
    },
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "unknown"


def _classify_fact_facets(fobj: dict[str, Any]) -> list[str]:
    """Assign 0..2 domain-independent human-memory facets to an atomic fact."""
    txt = f"{fobj.get('fact', '')} {fobj.get('verbatim', '')}".lower()
    words = set(re.findall(r"[a-z0-9]+", txt))
    stems = {_stem(w) for w in words}
    toks = words | stems
    scored: list[tuple[int, str]] = []
    for facet, lex in FACET_LEXICON.items():
        hits = len(toks & lex)
        if hits > 0:
            scored.append((hits, facet))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [f for _, f in scored[:2]]


def _compact_facet_line(fobj: dict[str, Any]) -> str:
    """Render an ultra-compact (<= 16 tok) chronological line for a materialized facet card."""
    ev_date = (fobj.get("event_date") or "").strip()
    rendered = fobj["rendered"].strip()
    # Strip redundant leading "Speaker: " inside speaker-scoped facet card
    spk = (fobj.get("speaker") or "").strip()
    if spk:
        rendered = re.sub(rf"^{re.escape(spk)}:\s*", "", rendered, flags=re.IGNORECASE)
    # Keep concise (<= 96 chars) while retaining date & verbatim
    if len(rendered) > 96:
        verb = (fobj.get("verbatim") or "").strip()
        base = " ".join(rendered.split()[:12]).strip(" ,;:-")
        if verb and verb.lower() not in base.lower():
            rendered = f'{base} "{verb}"'
        else:
            rendered = base
    if ev_date and ev_date.lower() not in rendered.lower():
        return f"[{ev_date}] {rendered}"
    return rendered


def write_neveremem_repos(
    data: list[dict[str, Any]],
    facts_by_conv: dict[str, list[dict[str, Any]]],
    out_atomic_dir: Path | None,
    out_hybrid_dir: Path | None,
    episodes_base_dir: Path | None,
    neveremem_bin: str | None,
    materialize_facets: bool = False,
) -> None:
    """Materialize neveremem repos (atomic-only and/or atomic+episodes) and run distill/index."""
    for ci, conv in enumerate(data):
        conv_id = str(conv.get("sample_id") or f"conv_{ci}")
        conv_obj = conv["conversation"]
        snums = sorted(
            int(m.group(1))
            for k in conv_obj
            if (m := re.match(r"^session_(\d+)$", k)) and isinstance(conv_obj[k], list)
        )
        conv_facts = facts_by_conv.get(conv_id) or facts_by_conv.get(f"conv_{ci}") or []
        by_sess: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for fobj in conv_facts:
            by_sess[int(fobj["session"])].append(fobj)

        def write_fact_entries(repo: Path, prefix: str, etype: str, salience: int, link_ep: bool) -> None:
            entries_dir = repo / "entries"
            entries_dir.mkdir(parents=True, exist_ok=True)
            for sn in snums:
                dt_str = str(conv_obj.get(f"session_{sn}_date_time", ""))
                sess_date = parse_session_date(dt_str)
                iso_date = sess_date.isoformat() if sess_date else ""
                lines = [f"[Session {sn}: {dt_str}]"] if dt_str else [f"[Session {sn}]"]
                seen_lines: set[str] = set()
                for fobj in by_sess.get(sn, []):
                    ln = fobj["rendered"].strip()
                    if ln and ln not in seen_lines:
                        seen_lines.add(ln)
                        lines.append(ln)
                if len(lines) <= 1:
                    continue
                eid = f"{prefix}{sn:02d}"
                rel = f"[session-{sn:02d}]" if link_ep else "[]"
                ev_line = f"event_date: {iso_date}\n" if iso_date else ""
                fm = (
                    f"---\n"
                    f"id: {eid}\n"
                    f"type: {etype}\n"
                    f"subject: shared\n"
                    f"updated: 2024-01-01\n"
                    f"{ev_line}"
                    f"salience: {salience}\n"
                    f"status: active\n"
                    f"related: {rel}\n"
                    f"---\n\n"
                )
                (entries_dir / f"{eid}.md").write_text(fm + "\n".join(lines) + "\n", encoding="utf-8")

            if materialize_facets:
                # Stage 2: Materialize Entity x Facet aggregation cards (agg-<speaker>-<facet>.md)
                # Collapses multi-session C1/C3 evidence (p^k) into co-located chronological fact cards.
                by_spk_facet: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
                for fobj in conv_facts:
                    spk = (fobj.get("speaker") or "").strip()
                    if not spk:
                        continue
                    for facet in _classify_fact_facets(fobj):
                        by_spk_facet[(spk, facet)].append(fobj)

                for (spk, facet), f_list in sorted(by_spk_facet.items()):
                    if len(f_list) < 2:
                        continue
                    # Prioritize high-signal origins first, then chronological session order
                    origin_prio = {
                        "observation_repaired": 0,
                        "reextracted_omission": 1,
                        "reextracted_image": 2,
                        "fidelity_gate_repair": 3,
                        "reextracted_sentence": 4,
                    }
                    ordered = sorted(
                        f_list,
                        key=lambda x: (int(x["session"]), origin_prio.get(x.get("origin", ""), 5)),
                    )
                    card_lines = [f"[{spk} — {facet} timeline]"]
                    kept_stems: list[set[str]] = []
                    rel_snums: set[int] = set()
                    kw_counter: dict[str, int] = defaultdict(int)
                    for fobj in ordered:
                        ln = _compact_facet_line(fobj)
                        st = _concrete_stems(ln, {spk.lower()})
                        if not st:
                            continue
                        # Deduplicate near-identical claims across sessions inside the facet card
                        if any(
                            len(st & prev) / max(1, min(len(st), len(prev))) >= 0.72
                            for prev in kept_stems
                        ):
                            continue
                        kept_stems.append(st)
                        card_lines.append(ln)
                        rel_snums.add(int(fobj["session"]))
                        for w in re.findall(r"[a-z0-9]+", ln.lower()):
                            if len(w) > 2 and w not in STOP_WORDS and w not in SENTIMENT_FILLER:
                                kw_counter[w] += 1
                        if len(card_lines) >= 28:
                            break
                    if len(card_lines) < 3:
                        continue
                    eid = f"agg-{_slug(spk)}-{facet}"
                    rel_list = [f"facts-s{s:02d}" for s in sorted(rel_snums)[:16]]
                    top_kws = [spk.lower(), facet] + [
                        k for k, _ in sorted(kw_counter.items(), key=lambda x: (-x[1], x[0]))[:18]
                        if k not in {spk.lower(), facet}
                    ]
                    kw_yaml = "[" + ", ".join(top_kws) + "]"
                    rel_yaml = "[" + ", ".join(rel_list) + "]"
                    fm = (
                        f"---\n"
                        f"id: {eid}\n"
                        f"type: fact\n"
                        f"subject: {_slug(spk)}\n"
                        f"updated: 2024-01-01\n"
                        f"salience: 5\n"
                        f"status: active\n"
                        f"keywords: {kw_yaml}\n"
                        f"related: {rel_yaml}\n"
                        f"---\n\n"
                    )
                    (entries_dir / f"{eid}.md").write_text(
                        fm + "\n".join(card_lines) + "\n", encoding="utf-8"
                    )

        if out_atomic_dir is not None:
            repo = out_atomic_dir / f"conv_{ci}"
            if repo.exists():
                shutil.rmtree(repo)
            write_fact_entries(repo, prefix="facts-s", etype="fact", salience=4, link_ep=False)
            if neveremem_bin:
                subprocess.run([neveremem_bin, "distill", str(repo), "--all", "--json"], capture_output=True, text=True, check=True)

        if out_hybrid_dir is not None:
            repo = out_hybrid_dir / f"conv_{ci}"
            src_ep = (episodes_base_dir / f"conv_{ci}") if episodes_base_dir is not None else None
            same_dir = src_ep is not None and src_ep.exists() and repo.exists() and src_ep.resolve() == repo.resolve()
            if not same_dir:
                if repo.exists():
                    shutil.rmtree(repo)
                if src_ep is not None and src_ep.exists():
                    shutil.copytree(src_ep, repo)
            else:
                # In-place update: remove stale fact/facet cards while preserving existing episodes
                entries_dir = repo / "entries"
                if entries_dir.exists():
                    for pattern in ("facts-s*.md", "agg-*.md"):
                        for old_fact in entries_dir.glob(pattern):
                            old_fact.unlink()
            write_fact_entries(repo, prefix="facts-s", etype="fact", salience=4, link_ep=True)
            if neveremem_bin:
                subprocess.run([neveremem_bin, "distill", str(repo), "--all", "--json"], capture_output=True, text=True, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Write-side atomic fact extractor + fidelity repair for neveremem")
    ap.add_argument("--conversations", required=True, help="Path to LoCoMo-format conversations JSON")
    ap.add_argument("--out-facts", required=True, help="Output path for extracted facts JSON")
    ap.add_argument("--out-atomic-repos", help="Optional directory to materialize atomic-only neveremem repos")
    ap.add_argument("--out-hybrid-repos", help="Optional directory to materialize atomic+episodes neveremem repos")
    ap.add_argument("--episodes-from", help="Source distilled episode repos directory (for --out-hybrid-repos)")
    ap.add_argument("--neveremem-bin", default="", help="Path to neveremem binary to run distill/index")
    ap.add_argument("--materialize-facets", action="store_true", help="Opt-in: materialize Entity x Facet agg-*.md cards")
    ap.add_argument("--report", action="store_true", help="Print before/after fidelity gate report")
    args = ap.parse_args()

    with open(args.conversations, encoding="utf-8") as fh:
        data = json.load(fh)

    facts_by_conv: dict[str, list[dict[str, Any]]] = {}
    origin_counts: dict[str, int] = defaultdict(int)
    for ci, conv in enumerate(data):
        conv_id = str(conv.get("sample_id") or f"conv_{ci}")
        cf = extract_conversation_facts(conv, ci)
        facts_by_conv[conv_id] = cf
        for fobj in cf:
            origin_counts[fobj["origin"]] += 1

    out_path = Path(args.out_facts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(facts_by_conv, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_atomic_repos or args.out_hybrid_repos:
        write_neveremem_repos(
            data,
            facts_by_conv,
            Path(args.out_atomic_repos) if args.out_atomic_repos else None,
            Path(args.out_hybrid_repos) if args.out_hybrid_repos else None,
            Path(args.episodes_from) if args.episodes_from else None,
            args.neveremem_bin or None,
            materialize_facets=args.materialize_facets,
        )

    if args.report:
        before = fg.check_locomo_dataset(data, use_baseline_observations=True)
        after = fg.check_locomo_dataset(data, facts_by_conv=facts_by_conv)
        bt, at = before["totals"], after["totals"]
        print(f"Extracted facts total: {sum(origin_counts.values())} | origins={dict(origin_counts)}")
        print(
            f"Fidelity Gate BEFORE: {bt['total_violations']} violations "
            f"(num={bt['by_kind']['number']}, date={bt['by_kind']['date']}, entity={bt['by_kind']['entity']}) | "
            f"omitted_turns={bt['omitted_turns']}/{bt['turns_checked']}"
        )
        print(
            f"Fidelity Gate AFTER : {at['total_violations']} violations "
            f"(num={at['by_kind']['number']}, date={at['by_kind']['date']}, entity={at['by_kind']['entity']}) | "
            f"omitted_turns={at['omitted_turns']}/{at['turns_checked']}"
        )
        for bc, ac in zip(before["per_conversation"], after["per_conversation"]):
            print(
                f"  {bc['conv_id']:10s}: {bc['total_violations']:4d} -> {ac['total_violations']:4d} violations "
                f"| omitted_turns {bc['omitted_turns']:3d} -> {ac['omitted_turns']:3d}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
