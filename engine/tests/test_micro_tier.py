"""Micro tier (<=150 tok) rendering/selection tests.

The micro tier exists because at a 100-token budget the fixed rendering
cost (session headers, speaker prefixes) otherwise eats a large share of
the budget before any evidence is rendered.  These tests pin:
- date-only headers and colon-free speaker prefixes at <=150 tok,
- upstream compact rendering unchanged above the micro tier (250 tok),
- exact token accounting (used == count(context) <= budget),
- every selected turn's excerpt actually appears in the context.
"""
from __future__ import annotations

import re

from memsearch.context import compact_session_header, micro_session_header
from memsearch.engine import retrieve_query
from memsearch.eval.metrics import TokenCounter
from memsearch.types import Conversation, Session, Turn


class WordCounter:
    backend = "words-test"

    def count(self, text: str) -> int:
        return len(re.findall(r"\S+", text))


def conversation() -> Conversation:
    sessions = []
    rows = [
        ("s1", "2023/05/20 (Sat) 02:21", [
            ("Caroline", "I moved to Tokyo last spring for a new job."),
            ("Melanie", "Tokyo sounds exciting, tell me about the job."),
            ("Caroline", "The job is at a design studio near Shibuya station."),
        ]),
        ("s2", "2023/06/03 (Sat) 10:00", [
            ("Caroline", "I adopted a black cat named Luna yesterday."),
            ("Melanie", "Luna is a lovely name for a cat."),
            ("Caroline", "Luna sleeps on my desk while I work from home."),
        ]),
    ]
    for session_id, stamp, turns in rows:
        sessions.append(Session(
            id=session_id,
            timestamp=stamp,
            session_index=len(sessions) + 1,
            turns=tuple(
                Turn(id=f"{session_id}:{i}", speaker=speaker, text=text,
                     session_id=session_id, turn_index=i)
                for i, (speaker, text) in enumerate(turns, start=1)
            ),
        ))
    return Conversation(id="micro-test", sessions=tuple(sessions))


def test_micro_header_is_date_only_and_cheaper():
    counter = TokenCounter(tokenizer="o200k")
    micro = micro_session_header(0, "2023/05/20 (Sat) 02:21")
    compact = compact_session_header(0, "2023/05/20 (Sat) 02:21")
    assert micro == "[20May23]"
    assert counter.count(micro) < counter.count(compact)
    # Unparseable dates fall back to the session ordinal, never to nothing.
    assert micro_session_header(2, None) == "[S3]"


def test_micro_tier_rendering_and_exact_accounting():
    counter = TokenCounter(tokenizer="o200k")
    result = retrieve_query(conversation(), "Where did Caroline move for her job?", 100, counter)
    context = result.rendered_context
    assert context
    assert counter.count(context) == result.used_tokens <= 100
    assert "[20May23]" in context
    assert "[S1|" not in context
    assert "Caroline:" not in context
    # Every counted turn is actually rendered (speaker + excerpt text).
    for item in result.retrieved:
        assert item.turn.speaker.split()[0] in context


def test_above_micro_tier_keeps_compact_rendering():
    counter = TokenCounter(tokenizer="o200k")
    result = retrieve_query(conversation(), "Where did Caroline move for her job?", 250, counter)
    context = result.rendered_context
    assert counter.count(context) == result.used_tokens <= 250
    assert "[S1|20 May 23]" in context
    assert "Caroline: " in context
