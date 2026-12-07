use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use serde_json::{json, Value};

use crate::frontmatter::{fm_get_list, fm_get_str, parse_entry, FmValue};
use crate::text_search::{bm25_scores, extract_entities, normalize, tokenize};
use crate::util::{round4, sorted_md_files};

pub fn find_candidates(root: &Path, conversation_text: &str, top_k: usize) -> Result<Vec<Value>, String> {
    let entries_dir = root.join("entries");
    if !entries_dir.is_dir() {
        return Err(format!("entries directory not found: {}", entries_dir.display()));
    }

    struct Rec {
        id: String,
        file: String,
        etype: String,
        subject: String,
        parent: String,
        keywords: Vec<String>,
        updated: String,
        event_date: String,
        salience: String,
        related: Vec<String>,
        body: String,
    }

    let mut entries: Vec<Rec> = Vec::new();
    let mut doc_tokens: HashMap<String, Vec<String>> = HashMap::new();

    for path in sorted_md_files(&entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&text);
        let status = fm_get_str(&fm, "status");
        if (!status.is_empty() && status != "active") || body.is_empty() {
            continue;
        }
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let id_s = fm_get_str(&fm, "id");
        let eid = if id_s.is_empty() { stem } else { id_s.to_string() };
        let kws: Vec<String> = match fm.get("keywords") {
            Some(FmValue::List(v)) => v.clone(),
            Some(FmValue::Str(s)) if !s.is_empty() => vec![s.clone()],
            _ => Vec::new(),
        };
        let kw_text = kws.join(" ");
        let subj = fm_get_str(&fm, "subject").to_string();
        let parent = fm_get_str(&fm, "parent").to_string();
        let evd = fm_get_str(&fm, "event_date").to_string();
        let toks = tokenize(&format!("{} {} {} {} {}", body, subj, parent, kw_text, evd));
        doc_tokens.insert(eid.clone(), toks);
        entries.push(Rec {
            id: eid,
            file: format!("entries/{}", fname),
            etype: fm_get_str(&fm, "type").to_string(),
            subject: subj,
            parent,
            keywords: kws,
            updated: fm_get_str(&fm, "updated").to_string(),
            event_date: evd,
            salience: fm.get("salience").map(|v| v.to_string_lossy()).unwrap_or_default(),
            related: fm_get_list(&fm, "related").to_vec(),
            body,
        });
    }

    if entries.is_empty() {
        return Ok(Vec::new());
    }

    let q_tokens = tokenize(conversation_text);
    let q_set: HashSet<String> = q_tokens.iter().cloned().collect();
    let mut scores = bm25_scores(&q_tokens, &doc_tokens, 1.5, 0.75);
    let q_entities = extract_entities(conversation_text);

    for e in &entries {
        let body_norm = normalize(&e.body);
        let ent_hits = q_entities.iter().filter(|ent| body_norm.contains(ent.as_str())).count();
        if ent_hits > 0 {
            *scores.entry(e.id.clone()).or_insert(0.0) += (ent_hits as f64) * 1.2;
        }
    }

    let mut ranked: Vec<(f64, &Rec)> = entries
        .iter()
        .filter_map(|e| {
            let sc = *scores.get(&e.id).unwrap_or(&0.0);
            if sc > 0.0 { Some((sc, e)) } else { None }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.id.cmp(&b.1.id))
    });

    let mut results = Vec::new();
    for (sc, e) in ranked.into_iter().take(top_k) {
        let e_set: HashSet<&String> = doc_tokens[&e.id].iter().collect();
        let overlap = if e_set.is_empty() {
            0.0
        } else {
            let inter = q_set.iter().filter(|t| e_set.contains(t)).count();
            (inter as f64) / (e_set.len().max(1) as f64)
        };
        let hint = if overlap >= 0.25
            && matches!(e.etype.as_str(), "fact" | "preference" | "state" | "relation" | "intention")
        {
            "update_or_supersede_candidate"
        } else {
            "related_link_candidate"
        };
        let summary: String = e.body.lines().next().unwrap_or("").chars().take(100).collect();
        results.push(json!({
            "id": e.id,
            "file": e.file,
            "type": e.etype,
            "subject": e.subject,
            "parent": e.parent,
            "keywords": e.keywords,
            "updated": e.updated,
            "event_date": e.event_date,
            "salience": e.salience,
            "related": e.related,
            "score": round4(sc),
            "overlap": round4(overlap),
            "hint": hint,
            "summary": summary,
        }));
    }
    Ok(results)
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut text_arg: Option<String> = None;
    let mut file_arg: Option<String> = None;
    let mut top_k: usize = 15;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --text requires a value");
                    return 2;
                }
                text_arg = Some(args[i].clone());
            }
            "--file" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --file requires a value");
                    return 2;
                }
                file_arg = Some(args[i].clone());
            }
            "--top-k" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --top-k requires an int");
                    return 2;
                }
                match args[i].parse::<usize>() {
                    Ok(v) => top_k = v,
                    Err(_) => {
                        eprintln!("error: invalid --top-k '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("usage: neveremem prepare <memory-repo> (--text <str> | --file <path>) [--top-k 15] [--json]");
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
    if text_arg.is_some() == file_arg.is_some() {
        eprintln!("error: one of --text or --file is required");
        return 2;
    }

    let conv = if let Some(fp) = file_arg {
        match fs::read_to_string(&fp) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: cannot read {}: {}", fp, e);
                return 2;
            }
        }
    } else {
        text_arg.unwrap_or_default()
    };

    let candidates = match find_candidates(Path::new(&repo), &conv, top_k) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", e);
            return 2;
        }
    };

    if as_json {
        let out = json!({ "candidates": candidates });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        for c in &candidates {
            let id = c["id"].as_str().unwrap_or("");
            let file = c["file"].as_str().unwrap_or("");
            let etype = c["type"].as_str().unwrap_or("");
            let subject = c["subject"].as_str().unwrap_or("");
            let evd_s = c["event_date"].as_str().unwrap_or("");
            let evd = if evd_s.is_empty() {
                String::new()
            } else {
                format!(" / event:{}", evd_s)
            };
            let score = c["score"].as_f64().unwrap_or(0.0);
            let summary = c["summary"].as_str().unwrap_or("");
            println!("- [{}]({}) — {} / {}{} (score {:.2}): {}", id, file, etype, subject, evd, score, summary);
        }
        println!("candidates={}", candidates.len());
    }
    0
}
