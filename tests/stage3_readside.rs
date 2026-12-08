//! Stage 3 read-side integration tests: duplicate-evidence suppression in
//! the small-budget packer and opt-in deterministic 2-hop entity expansion
//! (`inject --expand2`), exercised end-to-end through the real binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use neveremem::text_search::estimate_tokens;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_neveremem")
}

fn write_entry(repo: &Path, name: &str, fm: &str, body: &str) {
    let entries = repo.join("entries");
    fs::create_dir_all(&entries).unwrap();
    fs::write(entries.join(name), format!("---\n{}---\n\n{}\n", fm, body)).unwrap();
}

fn run(repo: &Path, args: &[&str]) -> String {
    let out = Command::new(bin())
        .args(args)
        .arg(repo)
        .output()
        .unwrap();
    assert!(
        out.status.success() || out.status.code() == Some(1),
        "neveremem {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn inject(repo: &Path, extra: &[&str], query: &str) -> String {
    let out = Command::new(bin())
        .arg("inject")
        .arg(repo)
        .args(extra)
        .arg("--query")
        .arg(query)
        .output()
        .unwrap();
    assert!(
        out.status.success() || out.status.code() == Some(1),
        "inject failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn inject_args(repo: &Path, args: &[&str]) -> String {
    let out = Command::new(bin())
        .arg("inject")
        .arg(repo)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success() || out.status.code() == Some(1),
        "inject {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn tmp_repo(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "neveremem-stage3-{}-{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fm(id: &str, etype: &str, date: &str, salience: i64, related: &str) -> String {
    format!(
        "id: {id}\ntype: {etype}\nsubject: shared\nupdated: {date}\nsalience: {salience}\nstatus: active\nrelated: {related}\nevent_date: {date}\n"
    )
}

#[test]
fn expand2_adds_bridge_entry_only() {
    let repo = tmp_repo("expand2");
    write_entry(
        &repo,
        "seed-session.md",
        &fm("seed-session", "episode", "2023-05-01", 3, "[]"),
        "[Session 1: 1 May, 2023]\nMelanie: I went camping at Lake Union last weekend and loved every minute of it.",
    );
    write_entry(
        &repo,
        "bridge-session.md",
        &fm("bridge-session", "episode", "2023-05-08", 3, "[]"),
        "[Session 2: 8 May, 2023]\nJon: The boathouse at Lake Union rents kayaks for twenty dollars.",
    );
    write_entry(
        &repo,
        "filler-session.md",
        &fm("filler-session", "episode", "2023-05-15", 3, "[]"),
        "[Session 3: 15 May, 2023]\nJon: I cooked pasta with tomatoes and basil for dinner on Sunday.",
    );
    run(&repo, &["index"]);

    let base_args = ["--profile", "roleplay", "--max-tokens", "500"];
    let baseline = inject(&repo, &base_args, "Melanie camping last weekend");
    assert!(baseline.contains("camping at Lake Union"));
    assert!(
        !baseline.contains("boathouse"),
        "baseline must not contain the zero-overlap bridge entry:\n{baseline}"
    );

    let mut exp_args = base_args.to_vec();
    exp_args.push("--expand2");
    let expanded = inject(&repo, &exp_args, "Melanie camping last weekend");
    assert!(
        expanded.contains("boathouse at Lake Union"),
        "expand2 must add the entity-bridged entry:\n{expanded}"
    );
    assert!(
        !expanded.contains("pasta"),
        "expand2 must not add unrelated entries:\n{expanded}"
    );

    // Budget is respected exactly in both arms, and expansion is
    // deterministic across runs.
    assert!(estimate_tokens(&baseline) <= 500);
    assert!(estimate_tokens(&expanded) <= 500);
    let expanded2 = inject(&repo, &exp_args, "Melanie camping last weekend");
    assert_eq!(expanded, expanded2);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn dedup_never_pays_twice_for_same_source_turn() {
    let repo = tmp_repo("dedup");
    write_entry(
        &repo,
        "session-01.md",
        &fm("session-01", "episode", "2023-05-01", 3, "[]"),
        "[Session 1: 1 May, 2023]\n\
         Melanie: I went camping at Lake Union last weekend and loved every minute of it.\n\
         Jon: The boathouse at Lake Union rents kayaks for twenty dollars a day.\n\
         Melanie: We paddled around the lake for hours and the water was calm.\n\
         Jon: I brought sandwiches and lemonade for everyone in a big cooler.\n\
         Melanie: The campsite had tall pine trees and a small fire pit near the tents.\n\
         Jon: We watched the sunset over the water and took plenty of photos.\n\
         Melanie: Next time I want to try the hiking trail behind the boathouse.\n\
         Jon: Agreed, and we should bring the dog along for the whole weekend.",
    );
    // Fact card derived from the episode's second turn: the paraphrase is
    // diluted enough that raw line overlap stays under the cross-type
    // threshold; only the quoted verbatim span links it to its source turn.
    write_entry(
        &repo,
        "facts-s01.md",
        &fm("facts-s01", "fact", "2023-05-01", 4, "[session-01]"),
        "[Session 1: 1 May, 2023]\n\
         Jon: Jon mentioned the rental price at the lakeside boathouse during our first camping trip in spring (1 May 2023) \"rents kayaks for twenty dollars\"",
    );
    write_entry(
        &repo,
        "session-02.md",
        &fm("session-02", "episode", "2023-05-08", 3, "[]"),
        "[Session 2: 8 May, 2023]\n\
         Melanie: The kayak rental shop near my house sells paddles and life vests.\n\
         Jon: Renting a kayak there costs more than at the lake, honestly.\n\
         Melanie: They also offer guided kayak tours every Saturday morning in summer.\n\
         Jon: I prefer quiet water and small groups when I paddle anywhere new.\n\
         Melanie: The shop owner said the boathouse on the river opens in June.\n\
         Jon: We could compare prices before booking anything for the trip.\n\
         Melanie: A good paddle makes a long day on the water much easier.\n\
         Jon: Let us check the weather forecast before we decide on a date.",
    );
    write_entry(
        &repo,
        "session-03.md",
        &fm("session-03", "episode", "2023-05-15", 3, "[]"),
        "[Session 3: 15 May, 2023]\n\
         Melanie: I tried a tandem kayak with my cousin at the river last spring.\n\
         Jon: The rental there included a short lesson for beginners at no extra cost.\n\
         Melanie: Boathouse staff at the river were friendly and patient with us.\n\
         Jon: I still think lake kayaking feels calmer than the river current.\n\
         Melanie: We packed a picnic and ate on a small island in the middle.\n\
         Jon: Next month the boathouse hosts a charity paddle event for kids.\n\
         Melanie: I might volunteer at the event if my schedule allows it.\n\
         Jon: Sounds fun, count me in for the morning shift at the dock.",
    );
    write_entry(
        &repo,
        "session-04.md",
        &fm("session-04", "episode", "2023-05-22", 3, "[]"),
        "[Session 4: 22 May, 2023]\n\
         Melanie: I read a long article about the history of wooden boathouses on the lake.\n\
         Jon: The article said the oldest boathouse was built in nineteen twenty three.\n\
         Melanie: It had photos of vintage kayaks and canoes stored in the rafters.\n\
         Jon: Boat houses used to store ice blocks for the town during winter months.\n\
         Melanie: The writer interviewed the family that still runs the rental dock.\n\
         Jon: They charge fair prices and keep the boats in excellent condition.\n\
         Melanie: I would love to tour the old boathouse sometime this summer.\n\
         Jon: Let us ask about a tour when we go back for the charity paddle.",
    );
    write_entry(
        &repo,
        "session-05.md",
        &fm("session-05", "episode", "2023-05-29", 3, "[]"),
        "[Session 5: 29 May, 2023]\n\
         Melanie: My brother wants to learn kayaking before his trip to the coast.\n\
         Jon: I told him the lake boathouse is the best place for a first lesson.\n\
         Melanie: He worries about tipping over, but the water near the dock is shallow.\n\
         Jon: A calm morning and a stable boat make learning much less scary.\n\
         Melanie: We should book him a lesson and rent boats for ourselves too.\n\
         Jon: I will call the boathouse this week and ask about group rates.\n\
         Melanie: Perfect, and we can picnic on the island again afterwards.\n\
         Jon: I will bring the cooler and the sandwiches like last time.",
    );
    run(&repo, &["index"]);

    let out = inject(
        &repo,
        &["--profile", "agent", "--max-tokens", "500"],
        "What does the boathouse charge to rent kayaks?",
    );
    let occurrences = out.matches("twenty dollars").count();
    assert_eq!(
        occurrences, 1,
        "the same source turn must be paid for exactly once:\n{out}"
    );
    assert!(estimate_tokens(&out) <= 500);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn dedup_keeps_both_amounts_end_to_end() {
    // Regression: the dedup stem sets used to drop single-digit numbers,
    // so the $4 and $8 ticket lines were indistinguishable and the packer
    // suppressed one of them as a duplicate.
    let repo = tmp_repo("amounts");
    write_entry(
        &repo,
        "museum-a.md",
        &fm("museum-a", "episode", "2023-05-01", 3, "[]"),
        "[Session 1: 1 May, 2023]\n\
         Melanie: We finally visited the natural history museum downtown on Saturday morning.\n\
         Jon: The museum ticket cost 4 dollars for the whole group on Saturday morning.\n\
         Melanie: The dinosaur exhibit at the museum was the best part of the visit.\n\
         Jon: We spent two hours walking through the museum halls and galleries.\n\
         Melanie: The museum cafe served sandwiches and coffee near the entrance.\n\
         Jon: I bought a museum guidebook about the fossil collection at the shop.\n\
         Melanie: The museum staff explained the ticket includes every exhibit hall.\n\
         Jon: Next time we should try the museum planetarium show in the evening.",
    );
    write_entry(
        &repo,
        "museum-b.md",
        &fm("museum-b", "episode", "2023-05-08", 3, "[]"),
        "[Session 2: 8 May, 2023]\n\
         Melanie: We went back to the natural history museum again this Saturday morning.\n\
         Jon: The museum ticket cost 8 dollars for the whole group on Saturday morning.\n\
         Melanie: The museum raised ticket prices since our last visit in spring.\n\
         Jon: The new museum exhibit about ocean life opened on the second floor.\n\
         Melanie: We watched a museum film about volcanoes in the small theater.\n\
         Jon: The museum garden outside had benches and a fountain for visitors.\n\
         Melanie: I took photos of the museum mineral display near the stairs.\n\
         Jon: The museum ticket office closes early on Sunday evenings in winter.",
    );
    write_entry(
        &repo,
        "museum-c.md",
        &fm("museum-c", "episode", "2023-05-15", 3, "[]"),
        "[Session 3: 15 May, 2023]\n\
         Melanie: Our museum tour guide showed us the ancient coins collection first.\n\
         Jon: The museum workshop taught kids how to polish stones and fossils.\n\
         Melanie: We joined the museum lecture about medieval maps and explorers.\n\
         Jon: The museum library keeps old newspapers from the last century.\n\
         Melanie: A museum volunteer helped us find the astronomy section upstairs.\n\
         Jon: The museum cloakroom stored our coats and bags during the tour.\n\
         Melanie: The museum audio guide explained each painting in two languages.\n\
         Jon: We ended the museum day with tea at the cafe near the garden.",
    );
    write_entry(
        &repo,
        "museum-d.md",
        &fm("museum-d", "episode", "2023-05-22", 3, "[]"),
        "[Session 4: 22 May, 2023]\n\
         Melanie: The science museum across town opened a robotics wing this month.\n\
         Jon: School groups visit the museum every Friday for science lessons.\n\
         Melanie: The museum robot arm demo drew a big crowd near the entrance.\n\
         Jon: We tried the museum flight simulator and the earthquake table.\n\
         Melanie: The museum shop sells model rockets and astronomy posters.\n\
         Jon: A museum engineer explained how the steam engine display works.\n\
         Melanie: The museum rooftop telescope opens on clear Friday nights.\n\
         Jon: We promised to bring my nephew to the museum next month.",
    );
    write_entry(
        &repo,
        "museum-e.md",
        &fm("museum-e", "episode", "2023-05-29", 3, "[]"),
        "[Session 5: 29 May, 2023]\n\
         Melanie: The art museum downtown extended its photography exhibition dates.\n\
         Jon: We spent the afternoon at the museum looking at landscape paintings.\n\
         Melanie: The museum curator talked about restoring damaged old canvases.\n\
         Jon: A museum ticket stub from years ago fell out of my old notebook.\n\
         Melanie: The museum sculpture garden was quiet in the morning light.\n\
         Jon: We sketched the museum fountain and the marble statues outside.\n\
         Melanie: The museum cafe added a terrace with views over the river.\n\
         Jon: I want to join the museum sketch club that meets on Sundays.",
    );
    run(&repo, &["index"]);

    let out = inject(
        &repo,
        &["--profile", "agent", "--max-tokens", "500"],
        "How much did the museum ticket cost for the group?",
    );
    assert!(
        out.contains("cost 4 dollars"),
        "the $4 line must be packed:\n{out}"
    );
    assert!(
        out.contains("cost 8 dollars"),
        "the $8 line must also be packed (not deduped away):\n{out}"
    );
    assert!(estimate_tokens(&out) <= 500);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn dedup_keeps_negated_and_affirmative_end_to_end() {
    // Regression: negation words were stopwords in the dedup stem sets, so
    // "did enjoy" and "did not enjoy" lines collapsed into one.
    let repo = tmp_repo("negation");
    write_entry(
        &repo,
        "camp-a.md",
        &fm("camp-a", "episode", "2023-06-01", 3, "[]"),
        "[Session 1: 1 June, 2023]\n\
         Melanie: We planned the camping trip to the lake for the whole group.\n\
         Jon: I packed the tents and sleeping bags for the camping trip.\n\
         Melanie: The camping site near the lake had fire pits and picnic tables.\n\
         Jon: We bought food and drinks for the camping trip on Friday.\n\
         Melanie: The group drove to the camping grounds early on Saturday.\n\
         Jon: I checked the camping gear list twice before we left home.\n\
         Melanie: The lake near the camping site was calm and clear that morning.\n\
         Jon: Everyone helped pitch the tents before the sun went down.",
    );
    write_entry(
        &repo,
        "camp-b.md",
        &fm("camp-b", "episode", "2023-06-08", 3, "[]"),
        "[Session 2: 8 June, 2023]\n\
         Melanie: I did enjoy the camping trip with the whole group last weekend.\n\
         Jon: The camping trip campfire stories kept everyone laughing for hours.\n\
         Melanie: We cooked dinner over the camping fire on the second night.\n\
         Jon: The camping trip hike to the waterfall took most of the afternoon.\n\
         Melanie: I took many photos of the lake during the camping trip.\n\
         Jon: The group sang songs around the camping fire until midnight.\n\
         Melanie: My sleeping bag stayed warm through the cold camping night.\n\
         Jon: We packed up the camping gear slowly on Sunday morning.",
    );
    write_entry(
        &repo,
        "camp-c.md",
        &fm("camp-c", "episode", "2023-06-15", 3, "[]"),
        "[Session 3: 15 June, 2023]\n\
         Jon: The camping trip to the mountains is planned for next month.\n\
         Melanie: I bought a new camping stove for the mountain trip.\n\
         Jon: The group wants a camping site with showers and a small shop.\n\
         Melanie: We compared camping routes and trail maps for the mountains.\n\
         Jon: The camping checklist now includes rain jackets for everyone.\n\
         Melanie: I hope the mountain camping weather stays dry and sunny.\n\
         Jon: The group booked the camping cabins near the trail head already.\n\
         Melanie: We will share camping costs evenly among the whole group.",
    );
    write_entry(
        &repo,
        "camp-d.md",
        &fm("camp-d", "episode", "2023-06-22", 3, "[]"),
        "[Session 4: 22 June, 2023]\n\
         Melanie: I did not enjoy the camping trip with the whole group last weekend.\n\
         Jon: The camping rain on the last trip soaked all our gear badly.\n\
         Melanie: The camping site mosquitoes were worse than anyone expected.\n\
         Jon: Our camping tent leaked during the heavy rain at night.\n\
         Melanie: The camping food ran low on the final day of the trip.\n\
         Jon: The group agreed the camping site was too crowded in summer.\n\
         Melanie: I slept badly on the hard ground during the camping trip.\n\
         Jon: We drove home early from the camping trip on Sunday evening.",
    );
    write_entry(
        &repo,
        "camp-e.md",
        &fm("camp-e", "episode", "2023-06-29", 3, "[]"),
        "[Session 5: 29 June, 2023]\n\
         Melanie: The beach camping trip is scheduled for the end of July.\n\
         Jon: I reserved a camping pitch near the beach for the group.\n\
         Melanie: The beach camping plan includes a boat trip on Saturday.\n\
         Jon: We listed camping supplies to buy before the beach trip.\n\
         Melanie: The group hopes for warm weather on the beach camping trip.\n\
         Jon: I will bring the big camping cooler for drinks and food.\n\
         Melanie: The beach camping site allows small fires in metal rings.\n\
         Jon: Everyone is excited about the beach camping trip this summer.",
    );
    run(&repo, &["index"]);

    let out = inject(
        &repo,
        &["--profile", "agent", "--max-tokens", "500"],
        "Did Melanie enjoy the camping trip with the group?",
    );
    assert!(
        out.contains("did enjoy the camping trip"),
        "the affirmative line must be packed:\n{out}"
    );
    assert!(
        out.contains("did not enjoy the camping trip"),
        "the negated line must also be packed (not deduped away):\n{out}"
    );
    assert!(estimate_tokens(&out) <= 500);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn expand2_bridge_reaches_small_budget_packer() {
    // Regression: expansion candidates were pushed into `scored` but never
    // into `score_map`, and the small-budget packer reads entry scores only
    // from `score_map` — so under the packer (multi-line entries, total
    // candidate tokens over budget) the bridge entry got an entry prior of
    // 0 and produced no line candidates at all.
    //
    // Fixture design (each choice removes one incidental route that would
    // otherwise mask the bug):
    // - the bridge shares ONLY the entity "Lake Union" with the seed, and
    //   that stem's line-DF exceeds the packer PPR cutoff, so PPR stem
    //   edges cannot leak a bridge line in (a single shared mid-frequency
    //   stem — e.g. "near" — is enough for PPR to rescue a line, so the
    //   vocabularies are kept fully disjoint apart from the entity);
    // - `--no-prf` keeps entry-level PRF from scoring the bridge directly
    //   on this tiny corpus;
    // - with only three entries, diffuse first-pass scores stay below the
    //   profile min-score, so expansion is the bridge's only way into the
    //   candidate pool.
    let repo = tmp_repo("packer");
    write_entry(
        &repo,
        "seed-session.md",
        &fm("seed-session", "episode", "2023-05-01", 3, "[]"),
        "[Session 1: 1 May, 2023]\n\
         Melanie: I went camping at Lake Union last weekend and loved every minute of it.\n\
         Jon: Our camping tent stood right beside the calm water at the site.\n\
         Melanie: We spent the camping weekend cooking over a small fire.\n\
         Jon: The camping trip was the best weekend of the spring for us.\n\
         Melanie: I took photos of the camping site at sunrise on Saturday.\n\
         Jon: We packed the camping gear and drove out on Friday evening.\n\
         Melanie: The camping weekend ended with a swim before lunch on Sunday.\n\
         Jon: Everyone in the camping group wants to return again soon.\n\
         Melanie: My camping hammock hung between two tall pine trees.\n\
         Jon: We told camping stories by the fire until midnight.\n\
         Melanie: The camping breakfast tasted great in the fresh morning air.\n\
         Jon: We held a camping quiz during the weekend for the kids.\n\
         Melanie: My camping backpack got soaked in the rain on Saturday.\n\
         Jon: The camping stars were bright over the lake on Saturday night.\n\
         Melanie: We played camping games with the kids beside the beach.\n\
         Jon: The camping weekend gave us all a good rest and fresh energy.\n\
         Melanie: I wrote about the camping trip in my diary on Monday.\n\
         Jon: Next camping weekend is planned for early July at Lake Union.",
    );
    write_entry(
        &repo,
        "bridge-session.md",
        &fm("bridge-session", "episode", "2023-05-22", 3, "[]"),
        "[Session 2: 22 May, 2023]\n\
         Sara: The boathouse at Lake Union rents kayaks and canoes.\n\
         Piotr: The Lake Union boathouse opens at dawn during summer months.\n\
         Sara: Rowboats line the Lake Union boathouse dock in neat rows.\n\
         Piotr: The boathouse keeper at Lake Union repairs wooden hulls.\n\
         Sara: Life vests hang inside the Lake Union boathouse near the door.\n\
         Piotr: The Lake Union boathouse sells maps of the shoreline trails.\n\
         Sara: Sailing lessons start at the Lake Union boathouse on weekdays.\n\
         Piotr: Painters often sketch the Lake Union boathouse at sunset.\n\
         Sara: The Lake Union boathouse stores ice for fishing boats in winter.\n\
         Piotr: The Lake Union boathouse rents fishing rods and tackle boxes.\n\
         Sara: A faded flag waves above the Lake Union boathouse roof.\n\
         Piotr: The Lake Union boathouse keeper paints the dock each year.",
    );
    write_entry(
        &repo,
        "filler-cooking.md",
        &fm("filler-cooking", "episode", "2023-05-23", 3, "[]"),
        "[Session 3: 23 May, 2023]\n\
         Sara: I cooked pasta with tomatoes and basil for dinner that evening.\n\
         Piotr: The tomato sauce simmered slowly with garlic and olive oil.\n\
         Sara: We grated parmesan over the pasta before serving it hot.\n\
         Piotr: A green salad with lemon dressing went well with the pasta.\n\
         Sara: I baked bread rolls in the oven to serve with the meal.\n\
         Piotr: We drank sparkling water with slices of orange and mint.\n\
         Sara: The tiramisu for dessert needed hours to set in the fridge.\n\
         Piotr: Everyone agreed the evening dinner was a great success.",
    );
    run(&repo, &["index"]);

    let base_args = ["--profile", "agent", "--max-tokens", "500", "--no-prf"];
    let baseline = inject(&repo, &base_args, "Melanie camping last weekend");
    assert!(baseline.contains("camping at Lake Union"));
    assert!(
        !baseline.contains("boathouse"),
        "baseline must not contain the bridge entry:\n{baseline}"
    );

    let mut exp_args = base_args.to_vec();
    exp_args.push("--expand2");
    let expanded = inject(&repo, &exp_args, "Melanie camping last weekend");
    assert!(
        expanded.contains("boathouse"),
        "expand2 must surface the bridge entry through the small-budget packer:\n{expanded}"
    );
    assert!(estimate_tokens(&baseline) <= 500);
    assert!(estimate_tokens(&expanded) <= 500);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn expand2_respects_match_all_end_to_end() {
    // Regression: expansion candidates bypassed the `--match all` term
    // filter, silently surfacing entries that do not contain every term.
    let repo = tmp_repo("matchall");
    write_entry(
        &repo,
        "seed-session.md",
        &fm("seed-session", "episode", "2023-05-01", 3, "[]"),
        "[Session 1: 1 May, 2023]\nMelanie: I went camping at Lake Union and rented a kayak for the whole afternoon.",
    );
    write_entry(
        &repo,
        "bridge-session.md",
        &fm("bridge-session", "episode", "2023-05-08", 3, "[]"),
        "[Session 2: 8 May, 2023]\nJon: The boathouse at Lake Union rents boats and canoes by the hour.",
    );
    run(&repo, &["index"]);

    // match any (default): expansion surfaces the bridge entry.
    let any_out = inject_args(
        &repo,
        &["--profile", "roleplay", "--max-tokens", "500", "--expand2", "camping", "kayak"],
    );
    assert!(
        any_out.contains("boathouse"),
        "match-any + expand2 must surface the bridge entry:\n{any_out}"
    );

    // match all: the bridge entry contains neither term, so expansion must
    // not surface it even though it shares an entity with the seed.
    let all_out = inject_args(
        &repo,
        &[
            "--profile", "roleplay", "--max-tokens", "500", "--match", "all", "--expand2",
            "camping", "kayak",
        ],
    );
    assert!(
        all_out.contains("kayak"),
        "match-all must still return the seed entry:\n{all_out}"
    );
    assert!(
        !all_out.contains("boathouse"),
        "match-all + expand2 must not surface entries missing a term:\n{all_out}"
    );

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn rerank_cmd_promotes_matching_line_and_respects_budget() {
    let repo = tmp_repo("rerank_cmd");
    let mut lines = vec!["[Session 1: 8 May, 2023]".to_string()];
    for i in 1..=30 {
        lines.push(format!(
            "Melanie: We visited the local community center for workshop session {i} on Saturday morning."
        ));
    }
    lines.push(
        "Melanie: We visited the local community center and made a ceramic turtle cup in clay class."
            .to_string(),
    );
    write_entry(
        &repo,
        "facts-s01.md",
        &fm("facts-s01", "fact", "2023-05-08", 4, "[]"),
        &lines.join("\n"),
    );
    run(&repo, &["index"]);

    let rerank_stub = "python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps([9.0 if \"turtle cup\" in p else -5.0 for p in d[\"passages\"]]))'";
    let out = inject(
        &repo,
        &[
            "--profile",
            "agent",
            "--max-tokens",
            "180",
            "--rerank-cmd",
            rerank_stub,
            "--rerank-top",
            "40",
            "--rerank-weight",
            "0.9",
        ],
        "What did Melanie make at the community center?",
    );
    assert!(
        out.contains("turtle cup"),
        "rerank-cmd must promote the boosted needle line into the 180-token budget:\n{out}"
    );
    assert!(estimate_tokens(&out) <= 180);

    // Graceful fallback when reranker exits non-zero
    let fallback = inject(
        &repo,
        &[
            "--profile",
            "agent",
            "--max-tokens",
            "180",
            "--rerank-cmd",
            "exit 1",
        ],
        "What did Melanie make at the community center?",
    );
    assert!(!fallback.trim().is_empty(), "failing rerank-cmd must fall back gracefully");
    assert!(estimate_tokens(&fallback) <= 180);

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn dedup_agg_card_and_fact_card_never_pay_twice() {
    let repo = tmp_repo("agg_dedup");
    write_entry(
        &repo,
        "facts-s01.md",
        &fm("facts-s01", "fact", "2023-05-08", 4, "[]"),
        "[Session 1: 8 May, 2023]\n\
         Melanie: Melanie loves pottery class every weekend for creative therapy and making bowls.\n\
         Melanie: Melanie went hiking in the pine mountains with her three children.\n\
         Melanie: Melanie painted a bright watercolor sunset inspired by the ocean.\n\
         Melanie: Melanie visited the natural history museum dinosaur exhibit with her kids.\n\
         Melanie: Melanie ran a charity marathon race on Sunday morning.",
    );
    write_entry(
        &repo,
        "agg-melanie-activities.md",
        &fm("agg-melanie-activities", "fact", "2023-05-08", 5, "[facts-s01]"),
        "[Melanie — activities timeline]\n\
         [2023-05-08] Melanie loves pottery class every weekend for creative therapy and making bowls.\n\
         [2023-05-08] Melanie enjoys gardening tomatoes and basil in the backyard every spring.\n\
         [2023-05-08] Melanie swims laps at the neighborhood pool before breakfast.\n\
         [2023-05-08] Melanie bakes sourdough bread on Sunday afternoons.\n\
         [2023-05-08] Melanie plays violin in a local chamber ensemble.",
    );
    run(&repo, &["index"]);

    let out = inject(
        &repo,
        &["--profile", "agent", "--max-tokens", "120"],
        "What pottery activities does Melanie do?",
    );
    let pottery_hits = out
        .lines()
        .filter(|l| l.to_lowercase().contains("pottery class"))
        .count();
    assert_eq!(
        pottery_hits, 1,
        "agg-* and facts-s01 must not pack the same pottery fact twice:\n{out}"
    );
    assert!(estimate_tokens(&out) <= 120);

    let _ = fs::remove_dir_all(&repo);
}
