use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::frontmatter::{fm_get_str, parse_entry};
use crate::text_search::tokenize;
use crate::util::sorted_md_files;

pub fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    (inter as f64) / (union as f64)
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut threshold: f64 = 0.35;
    let mut cross_subject = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threshold" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --threshold requires a float");
                    return 2;
                }
                match args[i].parse::<f64>() {
                    Ok(v) => threshold = v,
                    Err(_) => {
                        eprintln!("error: invalid --threshold '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "--cross-subject" => cross_subject = true,
            "-h" | "--help" => {
                println!("usage: neveremem duplicates <memory-repo> [--threshold 0.35] [--cross-subject]");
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

    let entries_dir = Path::new(&repo).join("entries");
    if !entries_dir.is_dir() {
        eprintln!("error: entries directory not found: {}", entries_dir.display());
        return 2;
    }

    struct Item {
        id: String,
        etype: String,
        subject: String,
        tokens: HashSet<String>,
    }

    let mut items: Vec<Item> = Vec::new();
    for path in sorted_md_files(&entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&text);
        let status = fm_get_str(&fm, "status");
        if !status.is_empty() && status != "active" {
            continue;
        }
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let id_s = fm_get_str(&fm, "id");
        items.push(Item {
            id: if id_s.is_empty() { stem } else { id_s.to_string() },
            etype: fm_get_str(&fm, "type").to_string(),
            subject: fm_get_str(&fm, "subject").to_string(),
            tokens: tokenize(&body).into_iter().collect(),
        });
    }

    let mut pairs: Vec<(f64, String, String, String)> = Vec::new();
    let cross_thresh = (threshold + 0.15).max(0.50);
    for i in 0..items.len() {
        for j in (i + 1)..items.len() {
            let a = &items[i];
            let b = &items[j];
            let same_scope = a.etype == b.etype && a.subject == b.subject;
            if !same_scope && !cross_subject {
                continue;
            }
            let score = jaccard(&a.tokens, &b.tokens);
            let needed = if same_scope { threshold } else { cross_thresh };
            if score >= needed {
                let tag = if same_scope {
                    format!("{} / {}", a.etype, a.subject)
                } else {
                    format!("cross-scope: {}/{} vs {}/{}", a.etype, a.subject, b.etype, b.subject)
                };
                pairs.push((score, a.id.clone(), b.id.clone(), tag));
            }
        }
    }

    pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (score, id_a, id_b, tag) in &pairs {
        println!("{:.2}\t{}\t{}\t({})", score, id_a, id_b, tag);
    }
    println!("candidates={}", pairs.len());
    if pairs.is_empty() { 0 } else { 1 }
}
