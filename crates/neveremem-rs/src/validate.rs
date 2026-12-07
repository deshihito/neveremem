use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use regex::Regex;

use crate::frontmatter::{fm_get_str, parse_entry, FmValue};
use crate::util::{sorted_md_files, SimpleDate};

const REQUIRED: &[&str] = &["id", "type", "subject", "updated", "salience", "status", "related"];
const TYPES: &[&str] = &["fact", "episode", "intention"];
const STATUSES: &[&str] = &["active", "done", "dropped"];
const DEPTHS: &[&str] = &["surface", "settled", "core"];

pub fn parent_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[a-z0-9-]+(?:/[a-z0-9-]+)?$").unwrap())
}

fn iso_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$").unwrap())
}

fn ym_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9]{4}-[0-9]{2}$").unwrap())
}

fn y_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9]{4}$").unwrap())
}

fn validate_iso_date(label: &str, field: &str, value: &str, failures: &mut Vec<String>) {
    if !iso_re().is_match(value) {
        failures.push(format!("{}: {} '{}' is not ISO date", label, field, value));
        return;
    }
    if SimpleDate::from_iso(value).is_none() {
        failures.push(format!("{}: {} '{}' is invalid", label, field, value));
    }
}

fn validate_event_date(label: &str, value: &str, failures: &mut Vec<String>) {
    if iso_re().is_match(value) {
        if SimpleDate::from_iso(value).is_none() {
            failures.push(format!("{}: event_date '{}' is invalid", label, value));
        }
        return;
    }
    if ym_re().is_match(value) {
        let month: u32 = value[5..7].parse().unwrap_or(0);
        if !(1..=12).contains(&month) {
            failures.push(format!("{}: event_date '{}' is invalid", label, value));
        }
        return;
    }
    if y_re().is_match(value) {
        return;
    }
    failures.push(format!(
        "{}: event_date '{}' must be YYYY, YYYY-MM, or YYYY-MM-DD",
        label, value
    ));
}

fn check_locked_git(root: &Path, failures: &mut Vec<String>) {
    let root_res = match fs::canonicalize(root) {
        Ok(p) => p,
        Err(_) => root.to_path_buf(),
    };
    let top = Command::new("git")
        .args(["-C", &root_res.to_string_lossy(), "rev-parse", "--show-toplevel"])
        .output();
    let top = match top {
        Ok(o) if o.status.success() => o,
        _ => {
            failures.push("--check-locked requires a git repository".to_string());
            return;
        }
    };
    let repo_root_str = String::from_utf8_lossy(&top.stdout).trim().to_string();
    let repo_root = fs::canonicalize(&repo_root_str).unwrap_or_else(|_| Path::new(&repo_root_str).to_path_buf());
    let entries_abs = root_res.join("entries");
    let rel_entries = match entries_abs.strip_prefix(&repo_root) {
        Ok(r) => r.to_string_lossy().replace('\\', "/"),
        Err(_) => {
            failures.push("--check-locked: entries/ is outside git repository".to_string());
            return;
        }
    };

    let ls = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "ls-tree", "-r", "--name-only", "HEAD", &rel_entries])
        .output();
    let ls = match ls {
        Ok(o) if o.status.success() => o,
        _ => return,
    };
    for rel_path in String::from_utf8_lossy(&ls.stdout).lines() {
        if !rel_path.ends_with(".md") {
            continue;
        }
        let show = Command::new("git")
            .args(["-C", &repo_root.to_string_lossy(), "show", &format!("HEAD:{}", rel_path)])
            .output();
        let show = match show {
            Ok(o) if o.status.success() => o,
            _ => continue,
        };
        let head_text = String::from_utf8_lossy(&show.stdout).to_string();
        let (head_fm, _) = parse_entry(&head_text);
        if fm_get_str(&head_fm, "locked").to_lowercase() != "true" {
            continue;
        }
        let cur_path = repo_root.join(rel_path);
        let label = cur_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if !cur_path.exists() {
            failures.push(format!("{}: locked entry was deleted", label));
        } else {
            let cur_norm = fs::read_to_string(&cur_path)
                .unwrap_or_default()
                .replace("\r\n", "\n")
                .replace('\r', "\n");
            let head_norm = head_text.replace("\r\n", "\n").replace('\r', "\n");
            if cur_norm != head_norm {
                failures.push(format!("{}: locked entry was modified", label));
            }
        }
    }
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut check_locked = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check-locked" => check_locked = true,
            "-h" | "--help" => {
                println!("usage: neveremem validate <memory-repo> [--check-locked]");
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
    let entries_dir = root.join("entries");
    let archive_dir = root.join("archive");
    let mut warnings: Vec<String> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let mut seen_ids: HashMap<String, String> = HashMap::new();
    let mut pending_related: Vec<(String, String)> = Vec::new();

    if !entries_dir.is_dir() {
        failures.push(format!("entries directory not found: {}", entries_dir.display()));
        for f in &failures {
            println!("FAIL: {}", f);
        }
        println!("entries=0 warnings=0 failures={}", failures.len());
        return 1;
    }

    let mut archived_ids: HashSet<String> = HashSet::new();
    if archive_dir.is_dir() {
        for apath in sorted_md_files(&archive_dir) {
            if let Ok(txt) = fs::read_to_string(&apath) {
                let (afm, _) = parse_entry(&txt);
                let stem = apath.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let aid = fm_get_str(&afm, "id");
                archived_ids.insert(if aid.is_empty() { stem } else { aid.to_string() });
            }
        }
    }

    let paths = sorted_md_files(&entries_dir);
    for path in &paths {
        let text = fs::read_to_string(path).unwrap_or_default();
        let (fm, body) = parse_entry(&text);
        let label = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();

        for &field in REQUIRED {
            let missing = match fm.get(field) {
                None => true,
                Some(FmValue::Str(s)) => s.is_empty(),
                Some(FmValue::List(_)) => false,
                Some(FmValue::Bool(_)) => false,
            };
            if missing {
                failures.push(format!("{}: missing field '{}'", label, field));
            }
        }

        let eid = fm.get("id").map(|v| v.to_string_lossy()).unwrap_or_default();
        if !eid.is_empty() {
            if eid.contains('/') || eid.contains('\\') || eid.contains("..") {
                failures.push(format!("{}: invalid id '{}'", label, eid));
            }
            if seen_ids.contains_key(&eid) {
                failures.push(format!("{}: duplicate id '{}'", label, eid));
            }
            seen_ids.insert(eid.clone(), label.clone());
            if stem != eid {
                failures.push(format!("{}: file name does not match id '{}'", label, eid));
            }
            if archived_ids.contains(&eid) {
                warnings.push(format!("{}: id '{}' also exists in archive/", label, eid));
            }
        }

        let etype = fm_get_str(&fm, "type");
        if !etype.is_empty() && !TYPES.contains(&etype) {
            failures.push(format!("{}: unknown type '{}'", label, etype));
        }
        let status = fm_get_str(&fm, "status");
        if !status.is_empty() && !STATUSES.contains(&status) {
            failures.push(format!("{}: unknown status '{}'", label, status));
        }
        if let Some(FmValue::Str(subj)) = fm.get("subject") {
            if let Some(rest) = subj.strip_prefix("rel:") {
                let parties: Vec<&str> = rest.split('|').map(|p| p.trim()).collect();
                if parties.len() != 2 || parties.iter().any(|p| p.is_empty()) {
                    failures.push(format!("{}: rel: subject must have 2 parties '{}'", label, subj));
                }
            }
        }
        if let Some(sal_v) = fm.get("salience") {
            let sal_s = sal_v.to_string_lossy();
            match sal_s.parse::<i64>() {
                Ok(n) => {
                    if !(1..=5).contains(&n) {
                        failures.push(format!("{}: salience {} outside 1-5", label, sal_s));
                    }
                }
                Err(_) => {
                    failures.push(format!("{}: salience '{}' is not an int", label, sal_s));
                }
            }
        }
        let upd = fm.get("updated").map(|v| v.to_string_lossy()).unwrap_or_default();
        if !upd.is_empty() {
            validate_iso_date(&label, "updated", &upd, &mut failures);
        }
        let evd = fm.get("event_date").map(|v| v.to_string_lossy()).unwrap_or_default();
        if !evd.is_empty() {
            validate_event_date(&label, &evd, &mut failures);
        }
        let dec = fm.get("decayed").map(|v| v.to_string_lossy()).unwrap_or_default();
        if !dec.is_empty() {
            validate_iso_date(&label, "decayed", &dec, &mut failures);
        }
        let depth = fm_get_str(&fm, "depth");
        if !depth.is_empty() && !DEPTHS.contains(&depth) {
            failures.push(format!("{}: unknown depth '{}'", label, depth));
        }
        if let Some(p_val) = fm.get("parent") {
            let ps = p_val.to_string_lossy();
            if !ps.is_empty() {
                let ok = matches!(p_val, FmValue::Str(s) if parent_re().is_match(s));
                if !ok {
                    failures.push(format!(
                        "{}: parent '{}' must be <domain> or <domain>/<sub> (lowercase letters, digits, hyphens)",
                        label, ps
                    ));
                }
            }
        }
        if let Some(kw_val) = fm.get("keywords") {
            if !matches!(kw_val, FmValue::List(_)) {
                failures.push(format!("{}: keywords must be a list like [kw1, kw2]", label));
            }
        }
        if let Some(ttl_val) = fm.get("ttl_days") {
            let ts = ttl_val.to_string_lossy();
            match ts.parse::<i64>() {
                Ok(n) => {
                    if n <= 0 {
                        failures.push(format!("{}: ttl_days must be positive", label));
                    }
                }
                Err(_) => {
                    failures.push(format!("{}: ttl_days '{}' is not an int", label, ts));
                }
            }
        }
        for flag in ["pin", "locked"] {
            if let Some(fv) = fm.get(flag) {
                let low = fv.to_string_lossy().to_lowercase();
                if low != "true" && low != "false" {
                    failures.push(format!("{}: {} must be true/false", label, flag));
                }
            }
        }
        if let Some(rel_val) = fm.get("related") {
            match rel_val {
                FmValue::List(list) => {
                    for rel in list {
                        if !eid.is_empty() && rel == &eid {
                            failures.push(format!("{}: related references itself '{}'", label, rel));
                        } else {
                            pending_related.push((label.clone(), rel.clone()));
                        }
                    }
                }
                _ => {
                    failures.push(format!("{}: related must be a list like [id1, id2]", label));
                }
            }
        }
        let body_len = body.chars().count();
        if !(50..=500).contains(&body_len) {
            warnings.push(format!("{}: body {} chars outside 50-500", label, body_len));
        }
    }

    for (label, rel) in pending_related {
        if !seen_ids.contains_key(&rel) {
            if archived_ids.contains(&rel) {
                warnings.push(format!("{}: related '{}' is in archive/", label, rel));
            } else {
                failures.push(format!("{}: related '{}' not found", label, rel));
            }
        }
    }

    if check_locked {
        check_locked_git(root, &mut failures);
    }

    for w in &warnings {
        println!("WARN: {}", w);
    }
    for f in &failures {
        println!("FAIL: {}", f);
    }
    println!("entries={} warnings={} failures={}", paths.len(), warnings.len(), failures.len());
    if failures.is_empty() { 0 } else { 1 }
}
