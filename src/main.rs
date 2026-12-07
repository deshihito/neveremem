use std::env;
use std::process;

use neveremem::{
    browse, build_index, consolidate_gate, decay, distill, find_duplicates, inject,
    prepare_consolidate, validate,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "usage: neveremem <index|validate|inject|decay|distill|duplicates|gate|prepare|ls|search|get> [args...]"
        );
        process::exit(2);
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let rc = match cmd {
        "index" => build_index::run(rest),
        "validate" => validate::run(rest),
        "inject" => inject::run(rest),
        "decay" => decay::run(rest),
        "distill" => distill::run(rest),
        "duplicates" => find_duplicates::run(rest),
        "gate" => consolidate_gate::run(rest),
        "prepare" => prepare_consolidate::run(rest),
        "ls" => browse::run_ls(rest),
        "search" => browse::run_search(rest),
        "get" => browse::run_get(rest),
        _ => {
            eprintln!(
                "usage: neveremem <index|validate|inject|decay|distill|duplicates|gate|prepare|ls|search|get> [args...]"
            );
            2
        }
    };
    process::exit(rc);
}
