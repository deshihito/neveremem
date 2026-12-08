"""Tests for write-side atomic fact extraction and mechanical fidelity gate."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import extract_atomic_facts as eaf  # noqa: E402
import fidelity_gate as fg  # noqa: E402


def test_parse_obs_dia_ids_handles_list_and_scalar_formats():
    assert fg.parse_obs_dia_ids("D1:3") == ["D1:3"]
    assert fg.parse_obs_dia_ids("D1:3; D1:5") == ["D1:3", "D1:5"]
    assert fg.parse_obs_dia_ids("['D15:3', 'D15:5']") == ["D15:3", "D15:5"]
    assert fg.parse_obs_dia_ids(["D2:1", "D2:4"]) == ["D2:1", "D2:4"]
    # Verify strict_step3_bug reproduces the legacy bug on list-formatted strings
    assert fg.parse_obs_dia_ids("['D15:3', 'D15:5']", strict_step3_bug=True) == [
        "['D15:3'",
        "'D15:5']",
    ]


def test_fidelity_gate_detects_missing_numbers_dates_and_entities():
    turns = [
        {
            "dia_id": "D1:1",
            "speaker": "Melanie",
            "text": "I ran 5 miles in Central Park on July 4, 2023 while listening to 'Summer Sounds'.",
        }
    ]
    # Paraphrased fact drops number, date, and entities
    bad_map = {"D1:1": ["Melanie went jogging in a local park and enjoyed music."]}
    rep_bad = fg.check_conversation("c_test", turns, bad_map, speaker_names={"Melanie"})
    kinds = {v.kind for v in rep_bad.violations}
    assert rep_bad.total_violations >= 3
    assert {"number", "date", "entity"}.issubset(kinds)

    # Verbatim-preserving fact passes with 0 violations
    good_map = {
        "D1:1": [
            'Melanie ran 5 miles in Central Park on July 4, 2023 listening to "Summer Sounds".'
        ]
    }
    rep_good = fg.check_conversation("c_test", turns, good_map, speaker_names={"Melanie"})
    assert rep_good.total_violations == 0


def test_resolve_relative_event_date():
    base = dt.date(2023, 5, 8)
    assert eaf.resolve_relative_event_date("I went yesterday.", base) == "7 May 2023"
    assert eaf.resolve_relative_event_date("Opening night is tomorrow!", base) == "9 May 2023"
    assert eaf.resolve_relative_event_date("I painted this last year.", base) == "2022"
    assert eaf.resolve_relative_event_date("We went 3 days ago.", base) == "5 May 2023"
    assert eaf.resolve_relative_event_date("I made it last week.", base) == "before 8 May 2023"


def test_extract_conversation_facts_repairs_links_omissions_verbatim_and_passes_gate():
    conv = {
        "sample_id": "conv-unit",
        "conversation": {
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {
                    "dia_id": "D1:1",
                    "speaker": "Caroline",
                    "text": "I went to an LGBTQ support group yesterday and loved it.",
                },
                {
                    "dia_id": "D1:2",
                    "speaker": "Melanie",
                    "text": "The kids made something with clay today!",
                    "blip_caption": "a photo of a cup with a dog face on it",
                },
                {
                    "dia_id": "D1:3",
                    "speaker": "Caroline",
                    "text": "I am keen on counseling or working in mental health to support others.",
                },
                {
                    "dia_id": "D1:4",
                    "speaker": "Melanie",
                    "text": "I loved reading 'Charlotte's Web' as a kid and still have 3 copies.",
                },
            ],
        },
        "observation": {
            "session_1_observation": {
                # List-formatted dia_id + paraphrased date ("yesterday" dropped)
                "Caroline": [
                    [
                        "Caroline attended an LGBTQ support group recently.",
                        "['D1:1']",
                    ],
                    # Mis-linked to D1:1 instead of D1:3 (same speaker adjacent turn)
                    [
                        "Caroline is keen on counseling or working in mental health.",
                        "D1:1",
                    ],
                ],
                # D1:2 (clay + image cup) and D1:4 ("Charlotte's Web", 3) completely omitted
                "Melanie": [],
            }
        },
    }

    # Baseline gate should report violations and omitted turns
    before = fg.check_locomo_dataset([conv], use_baseline_observations=True)
    assert before["totals"]["omitted_turns"] == 3  # D1:1 covered by mis-linked obs, D1:2-4 omitted
    assert before["totals"]["total_violations"] >= 1  # LGBTQ / yesterday dropped on D1:1

    # Run write-side extraction pipeline
    facts = eaf.extract_conversation_facts(conv, 0)
    assert facts, "Expected extracted atomic facts"

    # Every fact must carry a non-empty verbatim field
    for fobj in facts:
        assert isinstance(fobj["verbatim"], str) and fobj["verbatim"].strip()

    # All 4 turns must now be linked
    covered_dids = {d for fobj in facts for d in fobj["source_turns"]}
    assert {"D1:1", "D1:2", "D1:3", "D1:4"}.issubset(covered_dids)

    # Per-event date resolution on D1:1 ("yesterday" -> "7 May 2023")
    d1_rendered = " ".join(f["rendered"] for f in facts if "D1:1" in f["source_turns"])
    assert "7 May 2023" in d1_rendered

    # Image caption subject preserved for D1:2 ("cup with a dog face")
    d2_rendered = " ".join(f["rendered"] for f in facts if "D1:2" in f["source_turns"]).lower()
    assert "clay" in d2_rendered
    assert "cup" in d2_rendered

    # Omitted turn D1:4 preserved with exact title and number
    d4_rendered = " ".join(f["rendered"] for f in facts if "D1:4" in f["source_turns"])
    assert "Charlotte's Web" in d4_rendered
    assert "3" in d4_rendered

    # Mechanical fidelity gate must pass with 0 violations
    after = fg.check_locomo_dataset([conv], facts_by_conv={"conv-unit": facts})
    assert after["totals"]["total_violations"] == 0


def test_clean_sentence_preserves_subject_speaker_name():
    # Vocative greetings/comma-addresses are stripped, grammatical subjects are preserved
    assert eaf._clean_sentence("Hey Melanie, I ran today.", {"Melanie", "Mel"}) == "I ran today."
    assert eaf._clean_sentence("Hey Melanie I ran today.", {"Melanie", "Mel"}) == "I ran today."
    assert eaf._clean_sentence("Melanie, great job!", {"Melanie", "Mel"}) == "great job!"
    assert (
        eaf._clean_sentence("Melanie went to pottery class.", {"Melanie", "Mel"})
        == "Melanie went to pottery class."
    )


def test_fidelity_gate_digit_boundary_and_date_proximity():
    # "5" must not match inside "15"
    assert not fg._item_survives(fg.FidelityItem("number", "5"), "she ran 15 miles")
    assert fg._item_survives(fg.FidelityItem("number", "5"), "she ran 5 miles")
    # "5 May" must not match unrelated "May" and "5" far apart
    assert not fg._item_survives(
        fg.FidelityItem("date", "5 May"),
        "in may she visited paris and later adopted 5 stray cats",
    )
    assert fg._item_survives(
        fg.FidelityItem("date", "5 May"), "she visited paris on may 5 with friends"
    )
    # Ordinal suffixes and bidirectional month abbreviations must match
    assert fg._item_survives(fg.FidelityItem("date", "May 5"), "event on may 5th")
    assert fg._item_survives(fg.FidelityItem("date", "Aug 5"), "event on august 5")


def test_write_neveremem_repos_preserves_episodes_when_inplace(tmp_path):
    conv = {
        "sample_id": "conv-inplace",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1_date_time": "10:00 am on 8 May, 2023",
            "session_1": [
                {"dia_id": "D1:1", "speaker": "Alice", "text": "I adopted 2 cats yesterday."}
            ],
        },
        "observation": {},
    }
    ep_dir = tmp_path / "repos"
    ep_file = ep_dir / "conv_0" / "entries" / "ep-s01.md"
    stale_fact = ep_dir / "conv_0" / "entries" / "facts-s99.md"
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    ep_file.write_text("---\nid: ep-s01\ntype: episode\n---\n\nEpisode body.\n", encoding="utf-8")
    stale_fact.write_text("---\nid: facts-s99\ntype: fact\n---\n\nStale.\n", encoding="utf-8")

    facts = {"conv-inplace": eaf.extract_conversation_facts(conv, 0)}
    eaf.write_neveremem_repos(
        [conv],
        facts,
        out_atomic_dir=None,
        out_hybrid_dir=ep_dir,
        episodes_base_dir=ep_dir,
        neveremem_bin=None,
    )
    assert ep_file.exists(), "In-place hybrid write must not delete existing episode files"
    assert not stale_fact.exists(), "In-place hybrid write must remove stale facts-s*.md files"
    assert (ep_dir / "conv_0" / "entries" / "facts-s01.md").exists()


def test_materialize_entity_facet_cards_and_inplace_cleanup(tmp_path):
    conv = {
        "sample_id": "conv-facets",
        "conversation": {
            "speaker_a": "Melanie",
            "speaker_b": "Caroline",
            "session_1_date_time": "10:00 am on 8 May, 2023",
            "session_1": [
                {"dia_id": "D1:1", "speaker": "Melanie", "text": "I joined a pottery class yesterday and made a blue bowl."},
                {"dia_id": "D1:2", "speaker": "Melanie", "text": "I also went hiking and camping with my kids in the forest."},
            ],
            "session_2_date_time": "2:00 pm on 20 May, 2023",
            "session_2": [
                {"dia_id": "D2:1", "speaker": "Melanie", "text": "I painted a sunset canvas at the art studio today."},
            ],
        },
        "observation": {},
    }
    facts = {"conv-facets": eaf.extract_conversation_facts(conv, 0)}
    out_dir = tmp_path / "hybrid"
    stale_agg = out_dir / "conv_0" / "entries" / "agg-stale-activities.md"
    stale_agg.parent.mkdir(parents=True, exist_ok=True)
    stale_agg.write_text("---\nid: agg-stale-activities\ntype: fact\n---\n\nStale.\n", encoding="utf-8")

    eaf.write_neveremem_repos(
        [conv],
        facts,
        out_atomic_dir=None,
        out_hybrid_dir=out_dir,
        episodes_base_dir=out_dir,
        neveremem_bin=None,
        materialize_facets=True,
    )
    assert not stale_agg.exists(), "In-place write must clean up stale agg-*.md cards"
    agg_card = out_dir / "conv_0" / "entries" / "agg-melanie-activities.md"
    assert agg_card.exists(), "Expected materialized agg-melanie-activities.md card"
    body = agg_card.read_text(encoding="utf-8")
    assert "[Melanie — activities timeline]" in body
    assert "related: [facts-s01, facts-s02]" in body
    assert "pottery" in body.lower() and "painted" in body.lower()

    # Opt-out flag writes no agg-*.md cards
    no_facet_dir = tmp_path / "no_facets"
    eaf.write_neveremem_repos(
        [conv],
        facts,
        out_atomic_dir=no_facet_dir,
        out_hybrid_dir=None,
        episodes_base_dir=None,
        neveremem_bin=None,
        materialize_facets=False,
    )
    assert list((no_facet_dir / "conv_0" / "entries").glob("agg-*.md")) == []


