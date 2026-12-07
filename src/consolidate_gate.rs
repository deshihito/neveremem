use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::build_index;
use crate::find_duplicates;
use crate::frontmatter::{dump_entry, fm_get_list, fm_get_str, fm_is_true, parse_entry, FmValue, Frontmatter};
use crate::text_search::extract_entities;
use crate::util::sorted_md_files;
use crate::validate;

fn auto_link_related(root: &Path, max_links: usize) -> usize {
    let entries_dir = root.join("entries");
    if !entries_dir.is_dir() {
        return 0;
    }

    struct Rec {
        path: PathBuf,
        id: String,
        fm: Frontmatter,
        body: String,
        locked: bool,
        entities: HashSet<String>,
        related: Vec<String>,
    }

    let mut records: Vec<Rec> = Vec::new();
    for path in sorted_md_files(&entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&text);
        let status = fm_get_str(&fm, "status");
        if (!status.is_empty() && status != "active") || body.is_empty() {
            continue;
        }
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let id_s = fm_get_str(&fm, "id");
        let eid = if id_s.is_empty() { stem } else { id_s.to_string() };
        let locked = fm_is_true(&fm, "locked");
        let entities = extract_entities(&body);
        let related = fm_get_list(&fm, "related").to_vec();
        records.push(Rec {
            path,
            id: eid,
            fm,
            body,
            locked,
            entities,
            related,
        });
    }

    if records.len() < 2 {
        return 0;
    }

    let mut df: HashMap<String, usize> = HashMap::new();
    for rec in &records {
        for ent in &rec.entities {
            *df.entry(ent.clone()).or_insert(0) += 1;
        }
    }
    let max_df = (((records.len() as f64) * 0.4) as usize).max(2);
    let rare_ents: HashMap<String, HashSet<String>> = records
        .iter()
        .map(|rec| {
            let s: HashSet<String> = rec
                .entities
                .iter()
                .filter(|e| *df.get(*e).unwrap_or(&0) <= max_df)
                .cloned()
                .collect();
            (rec.id.clone(), s)
        })
        .collect();

    let valid_ids: HashSet<String> = records.iter().map(|r| r.id.clone()).collect();
    let mut updated_count = 0usize;

    for i in 0..records.len() {
        if records[i].locked {
            continue;
        }
        let eid = records[i].id.clone();
        let my_ents = &rare_ents[&eid];
        if my_ents.is_empty() {
            continue;
        }
        let existing: HashSet<&String> = records[i].related.iter().collect();
        let mut scored: Vec<(usize, String)> = Vec::new();
        for other in &records {
            let oid = &other.id;
            if oid == &eid || existing.contains(oid) || !valid_ids.contains(oid) {
                continue;
            }
            let shared = my_ents.intersection(&rare_ents[oid]).count();
            if shared > 0 {
                scored.push((shared, oid.clone()));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let slots = max_links.saturating_sub(records[i].related.len());
        if slots == 0 || scored.is_empty() {
            continue;
        }
        let mut new_rel = records[i].related.clone();
        for (_, oid) in scored.into_iter().take(slots) {
            new_rel.push(oid);
        }
        records[i].fm.insert("related".to_string(), FmValue::List(new_rel));
        let _ = fs::write(&records[i].path, dump_entry(&records[i].fm, &records[i].body));
        updated_count += 1;
    }
    updated_count
}

fn git_context(root: &Path) -> Option<(PathBuf, PathBuf)> {
    let root_res = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let top = Command::new("git")
        .args(["-C", &root_res.to_string_lossy(), "rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !top.status.success() {
        return None;
    }
    let repo_root_str = String::from_utf8_lossy(&top.stdout).trim().to_string();
    let repo_root = fs::canonicalize(&repo_root_str).unwrap_or_else(|_| PathBuf::from(&repo_root_str));
    let rel_root = root_res.strip_prefix(&repo_root).ok()?.to_path_buf();
    Some((repo_root, rel_root))
}

fn rollback_entries(root: &Path) -> bool {
    let (repo_root, rel_root) = match git_context(root) {
        Some(v) => v,
        None => {
            eprintln!("rollback skipped: not a git repository");
            return false;
        }
    };
    let rel_entries = rel_root.join("entries").to_string_lossy().replace('\\', "/");
    let _ = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "checkout", "HEAD", "--", &rel_entries])
        .output();
    let _ = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "clean", "-fd", "--", &rel_entries])
        .output();
    println!("rollback: restored {} to HEAD", rel_entries);
    true
}

fn git_commit(root: &Path, message: &str) -> bool {
    let (repo_root, rel_root) = match git_context(root) {
        Some(v) => v,
        None => {
            eprintln!("error: --commit requires a git repository");
            return false;
        }
    };
    let mut targets = Vec::new();
    for name in ["entries", "INDEX.md", "index.json", "index", "archive"] {
        if root.join(name).exists() {
            targets.push(rel_root.join(name).to_string_lossy().replace('\\', "/"));
        }
    }
    if targets.is_empty() {
        return true;
    }
    let mut add_args = vec!["-C".to_string(), repo_root.to_string_lossy().to_string(), "add".to_string(), "-A".to_string(), "--".to_string()];
    add_args.extend(targets);
    let add = Command::new("git").args(&add_args).output();
    match add {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            eprintln!("error: git add failed: {}", String::from_utf8_lossy(&o.stderr).trim());
            return false;
        }
        Err(e) => {
            eprintln!("error: git add failed: {}", e);
            return false;
        }
    }
    let diff = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "diff", "--cached", "--quiet"])
        .status();
    if matches!(diff, Ok(s) if s.success()) {
        println!("commit: no changes to commit");
        return true;
    }
    let commit = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "commit", "-m", message])
        .output();
    match commit {
        Ok(o) if o.status.success() => {
            println!("commit: {}", message);
            true
        }
        Ok(o) => {
            eprintln!("error: git commit failed: {}", String::from_utf8_lossy(&o.stderr).trim());
            false
        }
        Err(e) => {
            eprintln!("error: git commit failed: {}", e);
            false
        }
    }
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut check_locked = false;
    let mut rollback = false;
    let mut commit_msg: Option<String> = None;
    let mut dup_threshold: f64 = 0.35;
    let mut fail_on_duplicates = false;
    let mut do_auto_link = false;
    let mut max_auto_links: usize = 4;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check-locked" => check_locked = true,
            "--rollback" => rollback = true,
            "--fail-on-duplicates" => fail_on_duplicates = true,
            "--auto-link-related" => do_auto_link = true,
            "--commit" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --commit requires a message");
                    return 2;
                }
                commit_msg = Some(args[i].clone());
            }
            "--dup-threshold" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --dup-threshold requires a float");
                    return 2;
                }
                match args[i].parse::<f64>() {
                    Ok(v) => dup_threshold = v,
                    Err(_) => {
                        eprintln!("error: invalid --dup-threshold '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "--max-auto-links" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --max-auto-links requires an int");
                    return 2;
                }
                match args[i].parse::<usize>() {
                    Ok(v) => max_auto_links = v,
                    Err(_) => {
                        eprintln!("error: invalid --max-auto-links '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "-h" | "--help" => {
                println!("usage: neveremem gate <memory-repo> [--check-locked] [--rollback] [--commit <msg>] [--dup-threshold 0.35] [--fail-on-duplicates] [--auto-link-related] [--max-auto-links 4]");
                return 0;
            }
            s if s.starts_with('-') => {
                eprintln!("error: unrecognized argument: {}", s);
                return 2;
            }
            s => {
                if repo.is_none() {
                    repo = Some(s.to_string());
                } else {
                    eprintln!("error: unexpected argument: {}", s);
                    return 2;
                }
            }
        }
        i += 1;
    }

    let repo = match repo {
        Some(r) => r,
        None => {
            eprintln!("error: missing required argument <repo>");
            return 2;
        }
    };
    let root = Path::new(&repo);

    let mut val_args = vec![repo.clone()];
    if check_locked {
        val_args.push("--check-locked".to_string());
    }
    if validate::run(&val_args) != 0 {
        if rollback {
            rollback_entries(root);
        }
        return 1;
    }

    if do_auto_link {
        let linked = auto_link_related(root, max_auto_links);
        println!("auto-linked={}", linked);
    }

    if build_index::run(&[repo.clone()]) != 0 {
        return 1;
    }

    let dup_rc = find_duplicates::run(&[
        repo.clone(),
        "--threshold".to_string(),
        dup_threshold.to_string(),
    ]);
    if fail_on_duplicates && dup_rc != 0 {
        return 1;
    }

    if let Some(msg) = commit_msg {
        if !git_commit(root, &msg) {
            return 1;
        }
    }
    0
}
