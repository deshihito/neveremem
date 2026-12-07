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
