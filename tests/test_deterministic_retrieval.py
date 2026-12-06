"""Tests for deterministic retrieval upgrades, consolidation assist, and LoCoMo eval."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
EVAL = ROOT / "eval"


def run_script(script, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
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

    # Package API & module CLI smoke check
    sys.path.insert(0, str(ROOT))
    import neveremem
    repo = tmp_path / "mem-api"
    _write_entry(repo, "a1", body="Caroline visited Stockholm in Sweden in November 2022.")
    assert neveremem.build_index(repo)[0] == 0
    rc, out, _ = neveremem.prepare_consolidate(
        repo, text="Caroline talked about Stockholm.", as_json=True)
    assert rc == 0
    assert "a1" in out
    cli = subprocess.run(
        [sys.executable, "-m", "neveremem", "prepare", str(repo),
         "--text", "Stockholm"],
        cwd=str(ROOT), capture_output=True, text=True)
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


def test_dialogue_role_target_distinguishes_advice_requests_from_past_recall():
    """Present 'Can you recommend...' targets user preferences; 'remind me / you recommended' targets assistant."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from text_search import dialogue_role_target

    assert dialogue_role_target("Can you recommend a movie for me to watch tonight?") == "user"
    assert dialogue_role_target("Could you suggest accessories for my photography setup?") == "user"
    assert dialogue_role_target("Can you remind me of the restaurant you recommended last time?") == "assistant"
    assert dialogue_role_target("What was the 7th job in the list you provided?") == "assistant"
    assert dialogue_role_target("Where do I take yoga classes?") == "user"


def test_japanese_dialogue_role_target_and_sentence_trimming():
    """Japanese dialogue role targeting and no-space CJK sentence trimming work deterministically."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from text_search import (
        _trim_ultra_long_line,
        dialogue_role_target,
        estimate_tokens,
        speaker_alignment_score,
        tokenize,
    )

    assert dialogue_role_target("今夜観る映画をおすすめして") == "user"
    assert dialogue_role_target("前回おすすめしてくれたレストランの名前は？") == "assistant"
    assert dialogue_role_target("私の好きなラーメン屋はどこだっけ？") == "user"
    assert dialogue_role_target("あなたが前に挙げた候補を教えて") == "assistant"

    filler = "。".join(f"一般的な背景説明の文その{i}で日常の雑談が続きます" for i in range(1, 20)) + "。"
    long_line = f"アシスタント：{filler}渋谷の麺屋武蔵が特におすすめです。{filler}"
    trimmed = _trim_ultra_long_line(
        long_line, max_tokens=120, query_tokens=tokenize("渋谷のラーメン屋のおすすめ")
    )
    assert trimmed.startswith("アシスタント：")
    assert "麺屋武蔵" in trimmed
    assert estimate_tokens(trimmed) <= 130
    assert "。 " not in trimmed

    sc = speaker_alignment_score(
        "花子：私の趣味は写真撮影です。\n太郎：カメラの話題だね。",
        {"花子"},
        set(tokenize("写真撮影")),
    )
    assert sc >= 1.0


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





