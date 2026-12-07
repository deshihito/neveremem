"""Tests for deterministic retrieval upgrades, consolidation assist, and LoCoMo eval."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"

_SCRIPT_TO_CMD = {
    "build_index.py": "index",
    "validate.py": "validate",
    "inject.py": "inject",
    "decay.py": "decay",
    "find_duplicates.py": "duplicates",
    "consolidate_gate.py": "gate",
    "prepare_consolidate.py": "prepare",
}


def _bin():
    env = os.environ.get("NEVEREMEM_BIN")
    if env:
        return env
    for cand in (
        ROOT / "target" / "release" / "neveremem",
        ROOT / "target" / "debug" / "neveremem",
    ):
        if cand.exists():
            return str(cand)
    return "neveremem"


def run_script(script, *args):
    cmd = _SCRIPT_TO_CMD.get(script, script)
    return subprocess.run(
        [_bin(), cmd, *map(str, args)],
        capture_output=True, text=True)


def _write_entry(repo, eid, *, etype="fact", subject="counterpart",
                 updated="2026-12-01", salience=3, status="active",
                 related=None, extra=None, body=None, subdir="entries"):
    related = related or []
    extra = extra or {}
    body = body or ("This is a sufficiently long test entry body for validation. " * 2)
    lines = [
        "---",
        f"id: {eid}",
        f"type: {etype}",
        f"subject: {subject}",
        f"updated: {updated}",
        f"salience: {salience}",
        f"status: {status}",
    ]
    for k, v in extra.items():
        lines.append(f"{k}: {v}")
    lines.append("related: [" + ", ".join(related) + "]")
    lines += ["---", "", body, ""]
    target_dir = repo / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{eid}.md").write_text("\n".join(lines), encoding="utf-8")


def test_event_date_validation_indexing_and_stripping(tmp_path):
    repo = tmp_path / "mem-evd"
    _write_entry(repo, "ev-full", etype="episode",
                 extra={"event_date": "2023-05-07"},
                 body="Caroline attended the LGBTQ support group on 7 May 2023 and felt welcomed.")
    _write_entry(repo, "ev-ym", etype="episode",
                 extra={"event_date": "2023-06"},
                 body="Caroline began mentoring youth in June 2023 at the local center.")
    _write_entry(repo, "ev-y", etype="fact",
                 extra={"event_date": "2022"},
                 body="Caroline moved to the city in 2022 after finishing college.")
    assert run_script("validate.py", repo).returncode == 0
    assert run_script("build_index.py", repo).returncode == 0

    idx = json.loads((repo / "index.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in idx["entries"]}
    assert by_id["ev-full"]["event_date"] == "2023-05-07"
    assert by_id["ev-ym"]["event_date"] == "2023-06"
    assert by_id["ev-y"]["event_date"] == "2022"

    # Frontmatter event_date must never leak into injected text
    inj = run_script("inject.py", repo, "--profile", "agent",
                     "--query", "When did Caroline attend the support group?")
    assert inj.returncode == 0
    assert "event_date" not in inj.stdout
    assert "7 May 2023" in inj.stdout

    # Invalid event_date fails validation
    _write_entry(repo, "ev-bad", etype="episode",
                 extra={"event_date": "2023-13"},
                 body="Invalid month should be caught by validate.py deterministically.")
    bad = run_script("validate.py", repo)
    assert bad.returncode == 1
    assert "event_date '2023-13' is invalid" in bad.stdout


def test_bm25_soft_depth_beats_legacy_hard_depth(tmp_path):
    repo = tmp_path / "mem-soft"
    _write_entry(repo, "target-settled", subject="user:melanie",
                 extra={"depth": "settled"},
                 body="Melanie crafts ceramic pottery bowls and painted mugs in her garage studio.")
    for i in range(11):
        _write_entry(repo, f"noise-{i}", subject="shared",
                     extra={"depth": "surface"},
                     body=f"The garage door in building {i} was painted white this weekend.")
    assert run_script("build_index.py", repo).returncode == 0

    q = "What does Melanie make in her garage studio?"
    hard = run_script("inject.py", repo, "--scoring", "bm25",
                      "--depth-mode", "hard", "--max-related", "10", "--query", q)
    assert "ceramic pottery bowls" not in hard.stdout

    soft = run_script("inject.py", repo, "--scoring", "bm25",
                      "--depth-mode", "soft", "--max-related", "10", "--query", q)
    assert soft.returncode == 0
    assert "ceramic pottery bowls" in soft.stdout


def test_bidirectional_related_reserved_slots_and_two_hop(tmp_path):
    repo = tmp_path / "mem-graph"
    # Reverse link: hop1 points TO seed (seed.related is empty)
    _write_entry(repo, "seed", body="Alpha project uses Rust for high-throughput packet parsing.")
    _write_entry(repo, "hop1", related=["seed"],
                 body="Beta gateway connects directly to the core routing pipeline.")
    _write_entry(repo, "hop2", related=["hop1"],
                 body="Gamma monitor alerts the on-call engineer when gateway latency spikes.")
    for i in range(10):
        _write_entry(repo, f"filler-{i}",
                     body=f"Alpha project note {i} about routine build maintenance.")
    assert run_script("build_index.py", repo).returncode == 0

    # Roleplay (1-hop, reserved slots): finds hop1 even though 10+ direct hits exist
    r1 = run_script("inject.py", repo, "--profile", "roleplay",
                    "--query", "Alpha project packet parsing")
    assert r1.returncode == 0
    assert "Beta gateway" in r1.stdout
    assert "Gamma monitor" not in r1.stdout

    # Agent (2-hop): also reaches hop2
    r2 = run_script("inject.py", repo, "--profile", "agent",
                    "--query", "Alpha project packet parsing")
    assert r2.returncode == 0
    assert "Beta gateway" in r2.stdout
    assert "Gamma monitor" in r2.stdout


def test_deterministic_prf_bridges_vocabulary_gap(tmp_path):
    repo = tmp_path / "mem-prf"
    _write_entry(repo, "bridge-1",
                 body="Elena bought a vintage Leica rangefinder camera in Kyoto.")
    _write_entry(repo, "bridge-2",
                 body="The Leica rangefinder needs Ilford monochrome film rolls for street photography.")
    _write_entry(repo, "other",
                 body="Marcus prefers baking sourdough bread on Sunday mornings.")
    assert run_script("build_index.py", repo).returncode == 0

    no_prf = run_script("inject.py", repo, "--profile", "agent", "--no-prf",
                        "--query", "What camera did Elena buy in Kyoto?")
    assert "Ilford monochrome film" not in no_prf.stdout

    with_prf = run_script("inject.py", repo, "--profile", "agent", "--prf",
                          "--query", "What camera did Elena buy in Kyoto?")
    assert "Ilford monochrome film" in with_prf.stdout
    assert "sourdough bread" not in with_prf.stdout


def test_temporal_chronological_ordering_and_archive_fallback(tmp_path):
    repo = tmp_path / "mem-temp"
    _write_entry(repo, "ev-late", etype="episode", subject="user:alice",
                 updated="2024-03-01", extra={"event_date": "2024-02-20"},
                 body="Alice completed the marathon in Osaka on 20 February 2024.")
    _write_entry(repo, "ev-early", etype="episode", subject="user:alice",
                 updated="2024-03-02", extra={"event_date": "2023-10-15"},
                 body="Alice started marathon training in October 2023 with a local club.")
    _write_entry(repo, "ev-arch", etype="episode", subject="user:alice",
                 updated="2022-05-01", extra={"event_date": "2022-04-10"},
                 body="Alice ran her first 5k charity race in Sapporo in April 2022.",
                 subdir="archive")
    assert run_script("build_index.py", repo).returncode == 0

    # Chronological ordering in agent profile: early event appears before late event
    r = run_script("inject.py", repo, "--profile", "agent",
                   "--query", "When did Alice start and finish the marathon?")
    assert r.returncode == 0
    assert r.stdout.index("October 2023") < r.stdout.index("20 February 2024")

    # Archive fallback OFF in roleplay, ON in agent
    rp = run_script("inject.py", repo, "--profile", "roleplay",
                    "--query", "When did Alice run the 5k charity race in Sapporo?")
    assert "Sapporo" not in rp.stdout

    ag = run_script("inject.py", repo, "--profile", "agent",
                    "--query", "When did Alice run the 5k charity race in Sapporo?")
    assert ag.returncode == 0
    assert "Sapporo" in ag.stdout


def test_prepare_consolidate_and_auto_link_related(tmp_path):
    repo = tmp_path / "mem-assist"
    _write_entry(repo, "locked-core", extra={"locked": "true", "depth": "core"},
                 body="I am an assistant stationed in Tokyo helping with travel plans.")
    _write_entry(repo, "kyoto-food", subject="user:ken",
                 body="Ken loves eating matcha parfaits near Kiyomizu temple in Kyoto.")
    _write_entry(repo, "kyoto-hotel", subject="user:ken",
                 body="Ken prefers traditional ryokan inns near Kiyomizu temple in Kyoto.")
    _write_entry(repo, "berlin-work", subject="user:ken",
                 body="Ken attends software engineering conferences in Berlin every autumn.")
    assert run_script("build_index.py", repo).returncode == 0

    # prepare_consolidate surfaces relevant entries deterministically
    prep = run_script("prepare_consolidate.py", repo,
                      "--text", "Ken said he wants to revisit Kiyomizu temple for matcha.",
                      "--json")
    assert prep.returncode == 0, prep.stderr
    cands = json.loads(prep.stdout)["candidates"]
    cand_ids = [c["id"] for c in cands]
    assert "kyoto-food" in cand_ids
    assert "kyoto-hotel" in cand_ids

    # consolidate_gate --auto-link-related links co-occurring unlocked entries only
    locked_before = (repo / "entries" / "locked-core.md").read_text(encoding="utf-8")
    gate = run_script("consolidate_gate.py", repo, "--auto-link-related")
    assert gate.returncode == 0, gate.stdout + gate.stderr
    assert "auto-linked=" in gate.stdout
    assert (repo / "entries" / "locked-core.md").read_text(encoding="utf-8") == locked_before

    food_text = (repo / "entries" / "kyoto-food.md").read_text(encoding="utf-8")
    assert "kyoto-hotel" in food_text
    assert run_script("validate.py", repo).returncode == 0


def test_find_duplicates_english_precision(tmp_path):
    repo = tmp_path / "mem-dup-en"
    _write_entry(repo, "dup-1", subject="user:melanie",
                 body="Melanie enjoys making ceramic pottery bowls in her garage studio.")
    _write_entry(repo, "dup-2", subject="user:melanie",
                 body="Melanie makes ceramic pottery bowls inside her garage studio.")
    _write_entry(repo, "distinct", subject="user:melanie",
                 body="Melanie plays acoustic guitar with her friends on Friday evenings.")
    r = run_script("find_duplicates.py", repo)
    assert r.returncode == 1
    assert "dup-1\tdup-2" in r.stdout
    assert "distinct" not in r.stdout


def test_locomo_eval_ablation_matrix_and_package_api(tmp_path):
    r = subprocess.run(
        [sys.executable, str(EVAL / "run_locomo.py"),
         "--driver", "mock", "--ablation-matrix",
         "--min-4cat-f1", "100.0", "--json"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    reports = data["reports"]
    assert len(reports) == 5
    # Legacy hard depth fails under English noise + settled eviction; agent_full reaches 100%
    assert reports[0]["overall_4cat_f1"] < reports[-1]["overall_4cat_f1"]
    assert reports[-1]["overall_4cat_f1"] == 100.0
    assert reports[-1]["overall_5cat_f1"] == 100.0
    assert reports[-1]["avg_injected_tokens"] < reports[0]["avg_injected_tokens"]
    assert "conditions" in reports[-1]

    # Unified CLI smoke check
    repo = tmp_path / "mem-api"
    _write_entry(repo, "a1", body="Caroline visited Stockholm in Sweden in November 2022.")
    assert run_script("build_index.py", repo).returncode == 0
    cli = run_script("prepare_consolidate.py", repo, "--text", "Caroline talked about Stockholm.", "--json")
    assert cli.returncode == 0
    assert "a1" in cli.stdout


def test_local_passage_maxsim_and_cooccurrence_beats_scattered_distractor(tmp_path):
    """A vivid fact where query terms co-occur in one local passage must outrank a scattered distractor."""
    repo = tmp_path / "mem-passage"
    # Long multi-line entry with co-occurring terms ("melanie" + "camp" + "glacier") in one passage
    focused_lines = [
        "Morning weather was overcast and quiet around the neighborhood.",
        "Groceries and errands took most of the afternoon on Saturday.",
        "Melanie camped beside Glacier Lake with her family and saw wild moose.",
        "Dinner was homemade pasta with roasted garlic and basil.",
        "Sunday evening was spent reading novels and organizing bookshelves.",
        "Monday morning started with a long commute on the downtown train.",
    ]
    # Scattered distractor: mentions "melanie" on line 1 and "camp" far away on line 8
    scattered_lines = [
        "Melanie mentioned she enjoyed the local bakery croissants.",
        "The library extended its evening hours for autumn.",
        "Traffic near the bridge was heavier than usual.",
        "Rain poured steadily throughout Wednesday afternoon.",
        "New plants were potted along the sunny windowsill.",
        "A documentary about ocean currents played on television.",
        "Neighbors organized a book swap at the community hall.",
        "A summer music camp opened registration near the theater.",
    ]
    _write_entry(repo, "focused", body="\n".join(focused_lines))
    _write_entry(repo, "scattered", body="\n".join(scattered_lines))
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-related", "1", "--query", "Where has Melanie camped?",
    )
    assert r.returncode == 0
    assert "Glacier Lake" in r.stdout
    assert "summer music camp" not in r.stdout


def test_zero_df_fuzzy_recovery_rescues_query_typos(tmp_path):
    """Zero-DF typos like 'fesetival' or 'educaton' should match corpus terms deterministically."""
    repo = tmp_path / "mem-fuzzy"
    _write_entry(repo, "pride", body="Caroline and Melanie attended the pride festival together in 2022.")
    _write_entry(repo, "distractor", body="Caroline and Melanie walked around the downtown bakery in 2022.")
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-related", "1", "--query", "When did they go to the fesetival?",
    )
    assert r.returncode == 0
    assert "pride festival" in r.stdout
    assert "bakery" not in r.stdout


def test_speaker_attributed_alignment_resolves_protagonist(tmp_path):
    """When both speaker names appear in every entry, first-person speaker alignment picks the right protagonist."""
    repo = tmp_path / "mem-speaker"
    _write_entry(repo, "caroline-self", body="\n".join([
        "Melanie: Hey Caroline, how was your week?",
        "Caroline: I started my pottery workshop and I love shaping ceramic bowls.",
        "Melanie: That sounds wonderful!",
    ]))
    _write_entry(repo, "melanie-self", body="\n".join([
        "Caroline: Hey Melanie, what have you been up to?",
        "Melanie: I started my pottery workshop and I love shaping ceramic bowls.",
        "Caroline: That sounds wonderful!",
    ]))
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-related", "1", "--query", "What pottery workshop did Caroline start?",
    )
    assert r.returncode == 0
    assert "Caroline: I started my pottery workshop" in r.stdout


def test_pyramid_passage_packing_expands_budget_coverage_and_preserves_roleplay(tmp_path):
    """Agent mode packs long entries so multiple distinct memories fit in tight budgets; roleplay stays full."""
    repo = tmp_path / "mem-pack"
    filler = [f"Line {i}: Routine daily logistics and weather notes around the neighborhood office." for i in range(1, 15)]
    e1 = "\n".join(filler[:7] + ["Melanie camped at Glacier Lake with her tent."] + filler[7:])
    e2 = "\n".join(filler[:7] + ["Melanie also camped in Redwood Forest during autumn."] + filler[7:])
    e3 = "\n".join(filler[:7] + ["Melanie later camped near Sunset Beach by the ocean."] + filler[7:])
    _write_entry(repo, "camp-1", body=e1)
    _write_entry(repo, "camp-2", body=e2)
    _write_entry(repo, "camp-3", body=e3)
    assert run_script("build_index.py", repo).returncode == 0

    # Tight budget (450 tokens) cannot fit 3 full 15-line entries, but Pyramid Packing fits all 3 evidence lines!
    r_agent = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-tokens", "450", "--query", "Where has Melanie camped?",
    )
    assert r_agent.returncode == 0
    assert "Glacier Lake" in r_agent.stdout
    assert "Redwood Forest" in r_agent.stdout
    assert "Sunset Beach" in r_agent.stdout

    # Roleplay profile must inject full entries without truncation
    r_rp = run_script(
        "inject.py", repo, "--profile", "roleplay",
        "--max-related", "1", "--query", "Where has Melanie camped?",
    )
    assert r_rp.returncode == 0
    assert "Line 1:" in r_rp.stdout
    assert "Line 14:" in r_rp.stdout


def test_token_bounded_packing_handles_ultra_long_dialogue_turns(tmp_path):
    """Ultra-long single lines (e.g. LongMemEval assistant essays) are trimmed to matching sentences under budget."""
    repo = tmp_path / "mem-longline"
    padding = " ".join([f"Background explanation sentence number {i} about generic logistics." for i in range(1, 60)])
    e1 = f"User: What degree did I finish?\nAssistant: {padding} You graduated with a degree in Business Administration in 2019. {padding}"
    e2 = f"User: Where did I study?\nAssistant: {padding} You attended Pacific State University for your degree. {padding}"
    _write_entry(repo, "sess-1", body=e1)
    _write_entry(repo, "sess-2", body=e2)
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-tokens", "700", "--query", "What degree did I graduate with and where did I study?",
    )
    assert r.returncode == 0
    assert "Business Administration" in r.stdout
    assert "Pacific State University" in r.stdout


def test_dialogue_role_alignment_prioritizes_concise_user_turns_over_assistant_essays(tmp_path):
    """First-person queries prioritize concise User facts over 500-token Assistant essays."""
    repo = tmp_path / "mem-role-align"
    essay = " ".join([
        f"Yoga guide paragraph {i}: stretching and yoga routines for home yoga practice."
        for i in range(1, 55)
    ])
    body = "\n".join([
        "User: Can you give me some general fitness tips?",
        f"Assistant: {essay}",
        "User: I actually take yoga classes using the Down Dog app at home.",
        f"Assistant: {essay}",
        "User: Thanks for the advice on schedules.",
        f"Assistant: {essay}",
    ])
    _write_entry(repo, "yoga-sess", body=body)
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-tokens", "600", "--query", "Where do I take yoga classes?",
    )
    assert r.returncode == 0
    assert "Down Dog" in r.stdout


def test_japanese_dialogue_packing_prioritizes_user_turns(tmp_path):
    """Japanese User/Assistant transcripts prioritize concise ユーザー turns under tight budget."""
    repo = tmp_path / "mem-ja-role"
    essay = "。".join(
        f"一般的なカメラ機材の解説パート{i}では標準的なレンズの選び方を説明しています"
        for i in range(1, 35)
    ) + "。"
    body = "\n".join([
        "ユーザー：カメラの機材について相談したいです。",
        f"アシスタント：{essay}",
        "ユーザー：私はソニーのα7IVと35mm単焦点レンズを愛用しています。",
        f"アシスタント：{essay}",
    ])
    _write_entry(repo, "ja-camera", body=body)
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py", repo, "--profile", "agent",
        "--max-tokens", "350", "--query", "私のカメラに合うアクセサリーをおすすめして",
    )
    assert r.returncode == 0
    assert "α7IV" in r.stdout


def test_prepare_consolidate_uses_keywords_parent_and_emits_update_hints(tmp_path):
    """prepare_consolidate indexes keywords/parent and labels high-overlap entries as update candidates."""
    repo = tmp_path / "mem-consolidate-hints"
    _write_entry(
        repo,
        "pref-coffee",
        etype="preference",
        subject="user",
        body="朝の飲み物は浅煎りのエチオピア産ハンドドリップコーヒーを好む。",
        extra={"keywords": ["specialty-coffee", "ethiopia"], "parent": "food/drinks"},
    )
    _write_entry(
        repo,
        "ep-trip",
        etype="episode",
        subject="user",
        body="京都の古い喫茶店で雨宿りをした。",
        extra={"parent": "travel/kyoto"},
    )
    r = run_script(
        "prepare_consolidate.py",
        repo,
        "--text",
        "朝の飲み物は最近は浅煎りのエチオピア産ハンドドリップコーヒーから深煎りへ変わった。",
        "--json",
    )
    assert r.returncode == 0
    payload = json.loads(r.stdout)
    cands = payload["candidates"]
    assert cands and cands[0]["id"] == "pref-coffee"
    assert cands[0]["parent"] == "food/drinks"
    assert "specialty-coffee" in cands[0]["keywords"]
    assert cands[0]["hint"] == "update_or_supersede_candidate"


def test_find_duplicates_cross_subject_opt_in(tmp_path):
    """find_duplicates keeps same-scope default while --cross-subject catches cross-scope duplicates."""
    repo = tmp_path / "mem-cross-dup"
    _write_entry(
        repo, "fact-a", etype="fact", subject="alice",
        body="Alice works as a backend systems engineer in Tokyo building distributed databases.",
    )
    _write_entry(
        repo, "pref-b", etype="preference", subject="user",
        body="Alice works as a backend systems engineer in Tokyo building distributed databases daily.",
    )
    r_default = run_script("find_duplicates.py", repo)
    assert r_default.returncode == 0
    assert "candidates=0" in r_default.stdout

    r_cross = run_script("find_duplicates.py", repo, "--cross-subject")
    assert r_cross.returncode == 1
    assert "cross-scope:" in r_cross.stdout
    assert "fact-a" in r_cross.stdout and "pref-b" in r_cross.stdout


def test_small_budget_global_line_packing_multi_entry_and_temporal_header(tmp_path):
    """Under <=500 tok budget, cross-entry line packing surfaces facts from multiple entries within budget."""
    repo = tmp_path / "mem-small-pack"
    filler = [
        f"Filler chatter line number {i} about ordinary afternoon weather and errands."
        for i in range(1, 22)
    ]
    body_a = "\n".join(
        ["[Session 1: 8 May, 2023]"]
        + filler[:10]
        + ["Alice adopted a golden retriever puppy named Mochi in Portland."]
        + filler[10:]
    )
    body_b = "\n".join(
        ["[Session 2: 19 June, 2023]"]
        + filler[:10]
        + ["Alice signed up Mochi for Saturday agility classes at Riverfront Park."]
        + filler[10:]
    )
    _write_entry(repo, "ep-a", etype="episode", subject="user", body=body_a)
    _write_entry(repo, "ep-b", etype="episode", subject="user", body=body_b)
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py",
        repo,
        "--profile", "agent",
        "--query", "What puppy did Alice adopt and where does Mochi take agility classes?",
        "--max-tokens", "250",
    )
    assert r.returncode == 0, r.stderr
    assert "golden retriever puppy named Mochi" in r.stdout
    assert "Saturday agility classes at Riverfront Park" in r.stdout
    assert len(r.stdout.split()) <= 260

    r_temp = run_script(
        "inject.py",
        repo,
        "--profile", "agent",
        "--query", "When did Alice adopt Mochi?",
        "--max-tokens", "200",
    )
    assert r_temp.returncode == 0, r_temp.stderr
    assert ("[Session 1: 8 May, 2023]" in r_temp.stdout) or ("[5/8/23]" in r_temp.stdout)
    assert "golden retriever puppy named Mochi" in r_temp.stdout


def test_shannon_pyramid_compression_high_density_500tok(tmp_path):
    """Under dense multi-session logs (>> 3x budget), Shannon/IDF pyramid packs more turns strictly within 500 tok."""
    repo = tmp_path / "mem-shannon"
    activities = [
        ("pottery", "Yesterday I signed up for a ceramic pottery workshop at the community studio."),
        ("camping", "Last weekend we went camping near Glacier Lake and roasted marshmallows by the fire."),
        ("violin", "Every Thursday evening I practice acoustic violin lessons with my neighbor Clara."),
        ("swimming", "On Sunday morning I took the kids swimming at the aquatic center downtown."),
        ("hiking", "Earlier this month we finished hiking the Cascade Ridge mountain trail together."),
    ]
    for idx, (tag, fact) in enumerate(activities, start=1):
        chatter = [
            f"Bob: Hey Alice! Hope you're doing well today! How have you been? Any fun updates #{i}?"
            for i in range(1, 16)
        ]
        body = "\n".join(
            [f"[Session {idx}: {idx + 5} May, 2023]"]
            + chatter[:7]
            + [f"Alice: Hey Bob! {fact} Talk to you soon!"]
            + chatter[7:]
        )
        _write_entry(repo, f"ep-{tag}", etype="episode", subject="user", body=body)
    assert run_script("build_index.py", repo).returncode == 0

    r = run_script(
        "inject.py",
        repo,
        "--profile", "agent",
        "--query", "What activities does Alice partake in?",
        "--max-tokens", "500",
    )
    assert r.returncode == 0, r.stderr
    low = r.stdout.lower()
    # Must surface at least 4 of the 5 distinct activities across 5 sessions within <= 500 estimated tokens
    hits = sum(1 for kw in ("pottery", "camping", "violin", "swimming", "hiking") if kw in low)
    assert hits >= 4, f"expected >=4 activities in 500 tok, got {hits}:\n{r.stdout}"
    assert (len(r.stdout) + 3) // 4 <= 505


def test_shannon_compression_preserves_fullwidth_dates_ack_facts_digits_and_cjk(tmp_path):
    """Shannon/IDF compression must not panic on fullwidth year headers and must keep ack-prefixed facts, 1-digit numbers, and embedded CJK."""
    repo = tmp_path / "mem-shannon-edge"
    chatter = [
        f"Bob: Hey Alice! Hope you're doing well today! How have you been? Any fun updates #{i}?"
        for i in range(1, 20)
    ]
    # 5 entries so total_raw_toks >> 3 * 500 (triggers Shannon pyramid) and facts sit in Tier 2+ compressed lines
    facts = [
        ("ep-1", "[Session 1: 8 May, ２０２３]", "Alice: Sure, I never eat peanuts. I like almonds."),
        ("ep-2", "[Session 2: 9 May, 2023]", "Alice: I take 2 tablets with dinner every evening."),
        ("ep-3", "[Session 3: 10 May, 2023]", "Alice: I moved to 東京 last year for a new design role."),
        ("ep-4", "[Session 4: 11 May, 2023]", "Alice: Yesterday we adopted a rescue cat named Sora."),
        ("ep-5", "[Session 5: 12 May, 2023]", "Alice: Last month I joined a weekend rowing club."),
    ]
    for eid, hdr, fact in facts:
        body = "\n".join([hdr] + chatter[:9] + [fact] + chatter[9:])
        _write_entry(repo, eid, etype="episode", subject="user", body=body)
    assert run_script("build_index.py", repo).returncode == 0

    r_fw = run_script(
        "inject.py", repo, "--profile", "agent",
        "--query", "When did Alice say she never eats peanuts and takes 2 tablets and moved to 東京?",
        "--max-tokens", "500",
    )
    assert r_fw.returncode == 0, r_fw.stderr
    assert "peanuts" in r_fw.stdout.lower()
    assert "2" in r_fw.stdout
    assert "東京" in r_fw.stdout


def test_distill_extracts_dates_keywords_compacts_bloat_and_respects_locked(tmp_path):
    """neveremem distill extracts event_date & facet keywords, compacts image/phatic bloat, respects locked & dry-run, and passes validate."""
    import json

    repo = tmp_path / "mem-distill"
    body = "\n".join([
        "[Session 1: 8 May, 2023]",
        "Bob: Haha nice!",
        "Alice: Yesterday I signed up for a pottery class and went hiking with my dog Mochi. [Image: a photo of a person holding a frisbee in their hand]",
        "Alice: Sure, I never eat peanuts and moved to 東京 last year.",
    ])
    _write_entry(repo, "ep-session-1", etype="episode", subject="user", body=body)
    (repo / "entries" / "ep-locked.md").write_text(
        "---\n"
        "id: ep-locked\n"
        "type: episode\n"
        "subject: user\n"
        "updated: 2023-05-09\n"
        "salience: 3\n"
        "status: active\n"
        "locked: true\n"
        "related: []\n"
        "---\n\n"
        "[Session 2: 9 May, 2023]\nBob: Haha nice!\nAlice: Locked entry body stays untouched.\n",
        encoding="utf-8",
    )
    assert run_script("build_index.py", repo).returncode == 0

    bin_path = _bin()
    r_dry = subprocess.run(
        [bin_path, "distill", str(repo), "--dry-run", "--json"],
        capture_output=True, text=True, check=True,
    )
    dry_stats = json.loads(r_dry.stdout)
    assert dry_stats["dry_run"] is True
    assert dry_stats["updated"] == 1
    assert dry_stats["added_dates"] == 1
    assert dry_stats["added_keywords"] > 0
    # Dry-run must not modify files
    assert "Haha nice!" in (repo / "entries" / "ep-session-1.md").read_text()

    r_run = subprocess.run(
        [bin_path, "distill", str(repo), "--json"],
        capture_output=True, text=True, check=True,
    )
    stats = json.loads(r_run.stdout)
    assert stats["dry_run"] is False
    assert stats["updated"] == 1

    distilled = (repo / "entries" / "ep-session-1.md").read_text()
    assert "event_date: 2023-05-08" in distilled
    assert "activities" in distilled
    assert "pets" in distilled
    assert "[img:frisbee]" in distilled
    assert "Haha nice!" not in distilled
    assert "never eat peanuts" in distilled
    assert "東京" in distilled

    # Locked entry must remain completely untouched
    locked_txt = (repo / "entries" / "ep-locked.md").read_text()
    assert "Haha nice!" in locked_txt
    assert "event_date:" not in locked_txt

    # Distilled repo must pass neveremem validate with 0 failures
    r_val = run_script("validate.py", repo)
    assert r_val.returncode == 0, r_val.stdout + r_val.stderr


def test_distill_aggregate_synthesizes_deduplicated_topic_cards_and_respects_locked(tmp_path):
    """neveremem distill --aggregate creates chronological deduplicated fact cards,
    preserves provenance links, respects locked cards, and passes validate."""
    repo = tmp_path / "mem"
    _write_entry(
        repo,
        "ep-s1",
        etype="episode",
        subject="shared",
        updated="2023-05-08",
        body=(
            "[Session 1: 8 May, 2023]\n"
            "Alice: I went camping by the lake last weekend. I also swam at the beach. Do you like camping?\n"
            "Bob: That sounds great, Alice!"
        ),
    )
    _write_entry(
        repo,
        "ep-s2",
        etype="episode",
        subject="shared",
        updated="2023-06-19",
        body=(
            "[Session 2: 19 June, 2023]\n"
            "Alice: I went camping by the lake last weekend.\n"
            "Alice: I also ran a charity marathon with 2 friends in Portland."
        ),
    )
    # Pre-existing locked aggregate card must not be overwritten
    (repo / "entries" / "agg-alice-hobbies.md").write_text(
        "---\nid: agg-alice-hobbies\ntype: fact\nsubject: alice\nupdated: 2023-05-01\n"
        "salience: 4\nstatus: active\nlocked: true\nrelated: []\n---\n\n"
        "Locked hobbies note that stays intact and passes validation cleanly.\n",
        encoding="utf-8",
    )

    bin_path = _bin()
    r = subprocess.run(
        [bin_path, "distill", str(repo), "--aggregate", "--json"],
        capture_output=True, text=True, check=True,
    )
    stats = json.loads(r.stdout)
    assert stats["agg_cards"] >= 1
    assert stats["agg_merged"] >= 1

    card_path = repo / "entries" / "agg-alice-activities.md"
    assert card_path.exists()
    card = card_path.read_text(encoding="utf-8")
    assert "type: fact" in card
    assert "ep-s1" in card and "ep-s2" in card
    assert "[2023-05-08]" in card and "[2023-06-19]" in card
    assert "charity marathon" in card
    assert "Do you like camping?" not in card
    assert "That sounds great" not in card
    # Duplicate camping clause should appear only once
    assert card.count("camping by the lake") == 1

    # Locked card remained untouched
    assert "Locked hobbies note" in (repo / "entries" / "agg-alice-hobbies.md").read_text()

    r_val = run_script("validate.py", repo)
    assert r_val.returncode == 0, r_val.stdout + r_val.stderr


def test_inject_typo_fallback_and_compact_fact_preserved(tmp_path):
    """Edit-distance-1 typo fallback recovers misspelled query terms, and compact fact
    entries are preserved without destructive double-compression under 500-token budget."""
    repo = tmp_path / "mem"
    for i in range(6):
        filler = "\n".join(
            f"User: Ordinary conversation line {j} about weather and daily schedule in session {i}."
            for j in range(18)
        )
        _write_entry(
            repo,
            f"ep-{i}",
            etype="episode",
            subject="shared",
            updated=f"2023-05-0{i+1}",
            body=f"[Session {i+1}: {i+1} May, 2023]\n" + filler,
        )
    _write_entry(
        repo,
        "fact-edu",
        etype="fact",
        subject="caroline",
        updated="2023-06-01",
        salience=4,
        related=["ep-0"],
        extra={"keywords": "[caroline, education, counseling, career]"},
        body=(
            "[Caroline — career]\n"
            "[2023-05-08] Caroline is continuing her education in psychology and counseling.\n"
            "[2023-05-12] Caroline plans to earn a degree to support LGBTQ youth."
        ),
    )
    run_script("build_index.py", repo)

    r = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "What educaton is Caroline pursuing?",
        "--max-tokens", "500",
    )
    assert r.returncode == 0, r.stderr
    assert "psychology" in r.stdout and "counseling" in r.stdout


def test_inject_hybrid_rrf_recovers_zero_lexical_overlap_and_gracefully_falls_back(tmp_path):
    """--hybrid uses index.vectors.json (entry MaxP + line-level RRF) to retrieve zero-lexical-overlap
    facts under 500-token budget, supports --query-vec and --embed-cmd, and falls back when absent."""
    repo = tmp_path / "mem-hyb"
    for i in range(5):
        filler = "\n".join(
            f"User: Ordinary conversation line {j} about weather and groceries in session {i}."
            for j in range(18)
        )
        _write_entry(
            repo,
            f"ep-{i}",
            etype="episode",
            subject="shared",
            updated=f"2023-05-0{i+1}",
            body=f"[Session {i+1}: {i+1} May, 2023]\n" + filler,
        )
    # Zero lexical overlap with query "What is Alice's self-care routine?"
    _write_entry(
        repo,
        "ep-semantic",
        etype="episode",
        subject="shared",
        updated="2023-06-01",
        body=(
            "[Session 6: 1 June, 2023]\n"
            "Alice: Throwing clay on the wheel at the studio clears my head every Sunday.\n"
            "Alice: I also enjoy long morning laps in the heated pool."
        ),
    )
    run_script("build_index.py", repo)

    # 1. Graceful fallback when index.vectors.json is missing
    r_fb = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "weather groceries",
        "--max-tokens", "500",
        "--hybrid",
        "--query-vec", "[1.0, 0.0, 0.0, 0.0]",
    )
    assert r_fb.returncode == 0, r_fb.stderr
    assert "groceries" in r_fb.stdout

    # 2. Write synthetic unit-normalized sidecar index.vectors.json (zero ML runtime needed in CI)
    sidecar = {
        "model": "synthetic-test-4d",
        "dim": 4,
        "entries": {
            "ep-semantic": [0.0, 1.0, 0.0, 0.0],
            "ep-0": [1.0, 0.0, 0.0, 0.0],
        },
        "lines": {
            "ep-semantic#1": [0.0, 1.0, 0.0, 0.0],
            "ep-semantic#2": [0.0, 0.95, 0.31, 0.0],
            "ep-0#1": [1.0, 0.0, 0.0, 0.0],
        },
    }
    (repo / "index.vectors.json").write_text(json.dumps(sidecar), encoding="utf-8")

    # Query with --query-vec (inline JSON) recovers zero-lexical-overlap ep-semantic lines
    r_hyb = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "What is Alice's self-care routine?",
        "--max-tokens", "500",
        "--hybrid",
        "--query-vec", "[0.0, 1.0, 0.0, 0.0]",
    )
    assert r_hyb.returncode == 0, r_hyb.stderr
    assert "clay" in r_hyb.stdout or "heated pool" in r_hyb.stdout

    # Query with --embed-cmd works identically
    r_cmd = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "What is Alice's self-care routine?",
        "--max-tokens", "500",
        "--hybrid",
        "--embed-cmd", "printf '[0.0, 1.0, 0.0, 0.0]'",
    )
    assert r_cmd.returncode == 0, r_cmd.stderr
    assert "clay" in r_cmd.stdout or "heated pool" in r_cmd.stdout


def test_inject_hybrid_edge_cases_stale_hash_budget_cap_match_all_and_quoted_meta(tmp_path):
    """Regression tests for PR #20 review findings:
    1) Stale index.vectors.json hashes skip edited entries instead of mapping shifted line numbers.
    2) Dense-only long single-paragraph entry respects --max-tokens budget.
    3) --match all with positional keywords is not bypassed by --hybrid.
    4) scripts/build_vectors.py unquotes YAML frontmatter status/id scalars.
    """
    import hashlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_vectors as bv

    # 4) Quoted YAML frontmatter scalar unquoting
    fm, body = bv._parse_entry('---\nid: "ep-quoted"\nstatus: "active"\n---\nHello world\n')
    assert fm["id"] == "ep-quoted"
    assert fm["status"] == "active"
    assert body == "Hello world"

    repo = tmp_path / "mem-hyb-edge"
    long_para = " ".join(f"unmatchedword{i}" for i in range(600))
    _write_entry(
        repo,
        "ep-long",
        etype="episode",
        subject="shared",
        updated="2023-06-01",
        body=long_para,
    )
    _write_entry(
        repo,
        "ep-edited",
        etype="episode",
        subject="shared",
        updated="2023-06-02",
        body="Line A updated\nLine B secret",
    )
    _write_entry(
        repo,
        "ep-match-all",
        etype="episode",
        subject="shared",
        updated="2023-06-03",
        body="alpha beta target",
    )
    run_script("build_index.py", repo)

    old_hash = hashlib.sha256(b"Deleted line 0\nLine A updated\nLine B secret").hexdigest()[:16]
    sidecar = {
        "model": "synthetic-4d",
        "dim": 4,
        "hashes": {
            "ep-edited": old_hash,  # stale hash!
        },
        "entries": {
            "ep-long": [1.0, 0.0, 0.0, 0.0],
            "ep-edited": [0.0, 1.0, 0.0, 0.0],
            "ep-match-all": [0.0, 0.0, 1.0, 0.0],
        },
        "lines": {
            "ep-edited#1": [0.0, 1.0, 0.0, 0.0],
        },
    }
    (repo / "index.vectors.json").write_text(json.dumps(sidecar), encoding="utf-8")

    # 1) Stale hash prevents ep-edited from being returned via stale vector (0 matches -> rc 1 or 0)
    r_stale = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "unrelated query xyz",
        "--max-tokens", "200",
        "--hybrid",
        "--query-vec", "[0.0, 1.0, 0.0, 0.0]",
    )
    assert r_stale.returncode in (0, 1), r_stale.stderr
    assert "Line B secret" not in r_stale.stdout

    # 2) Long single-paragraph dense-only entry is capped <= max_tokens
    r_long = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--query", "semantic query with no lexical overlap",
        "--max-tokens", "120",
        "--hybrid",
        "--query-vec", "[1.0, 0.0, 0.0, 0.0]",
    )
    assert r_long.returncode == 0, r_long.stderr
    assert "unmatchedword0" in r_long.stdout
    est_toks = (len(r_long.stdout) + 3) // 4
    assert est_toks <= 130, f"expected <= 130 tokens, got {est_toks}"

    # 3) --match all with positional keywords excludes entries missing any keyword
    r_all = run_script(
        "inject.py", repo,
        "--profile", "agent",
        "--match", "all",
        "--hybrid",
        "--query-vec", "[1.0, 0.0, 0.0, 0.0]",
        "alpha", "beta",
    )
    assert r_all.returncode == 0, r_all.stderr
    assert "alpha beta target" in r_all.stdout
    assert "unmatchedword0" not in r_all.stdout












