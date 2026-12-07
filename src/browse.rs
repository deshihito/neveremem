use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use serde_json::{json, Value};

use crate::frontmatter::{fm_get_list, fm_get_str, parse_entry};
use crate::inject::{score_by_query_bm25, EntryMeta};
use crate::text_search::normalize;
use crate::util::{round4, sorted_md_files};
use crate::validate::parent_re;

fn load_index(root: &Path) -> Result<Vec<EntryMeta>, String> {
    let index_path = root.join("index.json");
    let txt = fs::read_to_string(&index_path).map_err(|e| e.to_string())?;
    let val: Value = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
    let arr = val.get("entries").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    Ok(arr.iter().filter_map(EntryMeta::from_json).collect())
}

fn parent_matches(entry_parent: &str, prefix: Option<&str>) -> bool {
    let pref = match prefix {
        Some(p) if !p.is_empty() => p,
        _ => return true,
    };
    if entry_parent.is_empty() {
        return false;
    }
    entry_parent == pref || entry_parent.starts_with(&format!("{}/", pref))
}

pub fn run_ls(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut parent: Option<String> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--parent" => { i += 1; if i >= args.len() { return 2; } parent = Some(args[i].clone()); }
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("usage: neveremem ls <repo> [--parent <domain|domain/sub>] [--json]");
                return 0;
            }
            s if s.starts_with('-') => { eprintln!("error: unrecognized argument: {}", s); return 2; }
            s => {
                if repo.is_none() { repo = Some(s.to_string()); }
                else { eprintln!("error: unexpected argument: {}", s); return 2; }
            }
        }
        i += 1;
    }
    let repo = match repo {
        Some(r) => r,
        None => { eprintln!("error: missing required argument <repo>"); return 2; }
    };
    let root = Path::new(&repo);
    let entries = match load_index(root) {
        Ok(e) => e,
        Err(e) => { eprintln!("error: cannot read index.json: {}", e); return 2; }
    };

    if let Some(ref p) = parent {
        if !parent_re().is_match(p) {
            eprintln!("error: invalid --parent '{}'", p);
            return 2;
        }
        let matched: Vec<&EntryMeta> = entries.iter().filter(|e| parent_matches(&e.parent, Some(p))).collect();
        let sub_index = root.join("index").join(format!("{}.md", p));
        if as_json {
            let out = json!({
                "parent": p,
                "count": matched.len(),
                "entries": matched.iter().map(|e| json!({
                    "id": e.id,
                    "type": e.etype,
                    "subject": e.subject,
                    "parent": e.parent,
                    "event_date": e.event_date,
                    "summary": e.summary,
                })).collect::<Vec<_>>(),
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            return 0;
        }
        if sub_index.is_file() {
            let txt = fs::read_to_string(&sub_index).unwrap_or_default();
            println!("{}", txt.trim_end());
            return 0;
        }
        if matched.is_empty() {
            println!("(no entries under parent '{}')", p);
            return 1;
        }
        for e in matched {
            println!("- {} [{}/{}] {}", e.id, e.etype, e.subject, e.summary);
        }
        return 0;
    }

    if as_json {
        let mut domains: BTreeMap<String, usize> = BTreeMap::new();
        for e in &entries {
            if !e.parent.is_empty() {
                let dom = e.parent.split_once('/').map(|(d, _)| d).unwrap_or(&e.parent);
                *domains.entry(dom.to_string()).or_insert(0) += 1;
            }
        }
        let out = json!({
            "total": entries.len(),
            "domains": domains.iter().map(|(d, c)| json!({"domain": d, "count": c})).collect::<Vec<_>>(),
            "entries": entries.iter().map(|e| json!({
                "id": e.id,
                "type": e.etype,
                "subject": e.subject,
                "parent": e.parent,
                "summary": e.summary,
            })).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return 0;
    }

    let index_md = root.join("INDEX.md");
    if index_md.is_file() {
        let txt = fs::read_to_string(&index_md).unwrap_or_default();
        println!("{}", txt.trim_end());
        return 0;
    }
    for e in entries {
        println!("- {} [{}/{}] {}", e.id, e.etype, e.subject, e.summary);
    }
    0
}

pub fn run_search(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut query: Option<String> = None;
    let mut parent: Option<String> = None;
    let mut subject: Option<String> = None;
    let mut etype: Option<String> = None;
    let mut top_k: usize = 10;
    let mut prf = false;
    let mut include_archive = false;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--parent" => { i += 1; if i >= args.len() { return 2; } parent = Some(args[i].clone()); }
            "--subject" => { i += 1; if i >= args.len() { return 2; } subject = Some(args[i].clone()); }
            "--type" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "fact" | "episode" | "intention") { return 2; }
                etype = Some(args[i].clone());
            }
            "--top-k" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v) => top_k = v,
                    Err(_) => return 2,
                }
            }
            "--prf" => prf = true,
            "--include-archive" => include_archive = true,
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("usage: neveremem search <repo> <query> [--parent P] [--subject S] [--type T] [--top-k 10] [--prf] [--include-archive] [--json]");
                return 0;
            }
            s if s.starts_with('-') => { eprintln!("error: unrecognized argument: {}", s); return 2; }
            s => {
                if repo.is_none() { repo = Some(s.to_string()); }
                else if query.is_none() { query = Some(s.to_string()); }
                else { eprintln!("error: unexpected argument: {}", s); return 2; }
            }
        }
        i += 1;
    }

    let (repo, query) = match (repo, query) {
        (Some(r), Some(q)) => (r, q),
        _ => { eprintln!("error: search requires <repo> <query>"); return 2; }
    };
    let root = Path::new(&repo);
    let entries = match load_index(root) {
        Ok(e) => e,
        Err(e) => { eprintln!("error: cannot read index.json: {}", e); return 2; }
    };

    if let Some(ref p) = parent {
        if !parent_re().is_match(p) {
            eprintln!("error: invalid --parent '{}'", p);
            return 2;
        }
    }

    let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut pool: Vec<EntryMeta> = Vec::new();
    let mut bodies: HashMap<String, String> = HashMap::new();
    for e in entries {
        if e.status != "active" {
            continue;
        }
        if parent.is_some() && !parent_matches(&e.parent, parent.as_deref()) {
            continue;
        }
        if let Some(ref s) = subject {
            if &e.subject != s { continue; }
        }
        if let Some(ref t) = etype {
            if &e.etype != t { continue; }
        }
        let path = match fs::canonicalize(root.join(&e.file)) {
            Ok(cp) if cp.starts_with(&root_canon) && cp.is_file() => cp,
            _ => continue,
        };
        let txt = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let (_, body) = parse_entry(&txt);
        if body.is_empty() {
            continue;
        }
        bodies.insert(e.id.clone(), body);
        pool.push(e);
    }

    if include_archive && root.join("archive").is_dir() {
        for apath in sorted_md_files(&root.join("archive")) {
            let txt = match fs::read_to_string(&apath) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let (fm, body) = parse_entry(&txt);
            if body.is_empty() {
                continue;
            }
            let stem = apath.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let id_s = fm_get_str(&fm, "id");
            let eid = format!("archive:{}", if id_s.is_empty() { &stem } else { id_s });
            let etype_s = fm_get_str(&fm, "type");
            let summary: String = body.lines().next().unwrap_or("").chars().take(60).collect();
            let entry = EntryMeta {
                id: eid.clone(),
                file: String::new(),
                etype: if etype_s.is_empty() { "episode".to_string() } else { etype_s.to_string() },
                subject: fm_get_str(&fm, "subject").to_string(),
                parent: fm_get_str(&fm, "parent").to_string(),
                for_field: String::new(),
                depth: "settled".to_string(),
                pin: false,
                ttl_days: None,
                updated: fm_get_str(&fm, "updated").to_string(),
                event_date: fm_get_str(&fm, "event_date").to_string(),
                salience: 1,
                status: "active".to_string(),
                keywords: fm_get_list(&fm, "keywords").to_vec(),
                related: fm_get_list(&fm, "related").to_vec(),
                summary,
            };
            if parent.is_some() && !parent_matches(&entry.parent, parent.as_deref()) {
                continue;
            }
            if let Some(ref s) = subject {
                if &entry.subject != s { continue; }
            }
            if let Some(ref t) = etype {
                if &entry.etype != t { continue; }
            }
            bodies.insert(eid, body);
            pool.push(entry);
        }
    }

    if pool.is_empty() {
        if as_json {
            println!("[]");
        }
        return 1;
    }

    let query_norm = normalize(&query);
    let (scores, _) = score_by_query_bm25(&pool, &bodies, &query, &query_norm, prf, true);
    let mut ranked: Vec<(f64, &EntryMeta)> = pool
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
    ranked.truncate(top_k);

    let results: Vec<Value> = ranked
        .iter()
        .map(|(sc, e)| {
            json!({
                "id": e.id,
                "score": round4(*sc),
                "type": e.etype,
                "subject": e.subject,
                "parent": e.parent,
                "event_date": e.event_date,
                "related": e.related,
                "summary": e.summary,
            })
        })
        .collect();

    if as_json {
        println!("{}", serde_json::to_string_pretty(&results).unwrap_or_default());
    } else {
        for r in &results {
            let mut extra = Vec::new();
            let p = r["parent"].as_str().unwrap_or("");
            if !p.is_empty() {
                extra.push(format!("parent={}", p));
            }
            let evd = r["event_date"].as_str().unwrap_or("");
            if !evd.is_empty() {
                extra.push(format!("event_date={}", evd));
            }
            let meta_str = if extra.is_empty() {
                String::new()
            } else {
                format!(" ({})", extra.join(", "))
            };
            println!(
                "{} [{:.2}]{} — {}",
                r["id"].as_str().unwrap_or(""),
                r["score"].as_f64().unwrap_or(0.0),
                meta_str,
                r["summary"].as_str().unwrap_or("")
            );
        }
    }
    if results.is_empty() { 1 } else { 0 }
}

fn resolve_entry_path(root: &Path, raw_id: &str, include_archive: bool) -> Option<PathBuf> {
    if let Some(stem) = raw_id.strip_prefix("archive:") {
        if stem.contains('/') || stem.contains('\\') || stem.contains("..") {
            return None;
        }
        let arch_dir = fs::canonicalize(root.join("archive")).ok()?;
        let cand = fs::canonicalize(root.join("archive").join(format!("{}.md", stem))).ok()?;
        if cand.starts_with(&arch_dir) && cand.is_file() {
            return Some(cand);
        }
        return None;
    }
    if raw_id.contains('/') || raw_id.contains('\\') || raw_id.contains("..") {
        return None;
    }
    if let Ok(ent_dir) = fs::canonicalize(root.join("entries")) {
        if let Ok(cand) = fs::canonicalize(root.join("entries").join(format!("{}.md", raw_id))) {
            if cand.starts_with(&ent_dir) && cand.is_file() {
                return Some(cand);
            }
        }
    }
    if include_archive {
        if let Ok(arch_dir) = fs::canonicalize(root.join("archive")) {
            if let Ok(cand) = fs::canonicalize(root.join("archive").join(format!("{}.md", raw_id))) {
                if cand.starts_with(&arch_dir) && cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

pub fn run_get(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut ids: Vec<String> = Vec::new();
    let mut with_related = false;
    let mut include_archive = false;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--with-related" => with_related = true,
            "--include-archive" => include_archive = true,
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("usage: neveremem get <repo> <id> [id...] [--with-related] [--include-archive] [--json]");
                return 0;
            }
            s if s.starts_with('-') => { eprintln!("error: unrecognized argument: {}", s); return 2; }
            s => {
                if repo.is_none() { repo = Some(s.to_string()); }
                else { ids.push(s.to_string()); }
            }
        }
        i += 1;
    }

    let repo = match repo {
        Some(r) if !ids.is_empty() => r,
        _ => { eprintln!("error: get requires <repo> <id> [id...]"); return 2; }
    };
    let root = Path::new(&repo);

    let mut fetched: Vec<Value> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for raw_id in &ids {
        let path = match resolve_entry_path(root, raw_id, include_archive) {
            Some(p) => p,
            None => {
                missing.push(raw_id.clone());
                continue;
            }
        };
        let txt = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&txt);
        let mut obj = serde_json::Map::new();
        obj.insert("id".to_string(), json!(raw_id));
        obj.insert("body".to_string(), json!(body));
        if with_related {
            obj.insert("related".to_string(), json!(fm_get_list(&fm, "related")));
        }
        fetched.push(Value::Object(obj));
    }

    if !missing.is_empty() {
        eprintln!("error: entry not found: {}", missing.join(", "));
        if fetched.is_empty() {
            return 1;
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&fetched).unwrap_or_default());
    } else {
        let mut blocks = Vec::new();
        for item in &fetched {
            let body = item["body"].as_str().unwrap_or("");
            if with_related {
                let rels: Vec<&str> = item
                    .get("related")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                if !rels.is_empty() {
                    blocks.push(format!("{}\n[related: {}]", body, rels.join(", ")));
                } else {
                    blocks.push(body.to_string());
                }
            } else {
                blocks.push(body.to_string());
            }
        }
        if !blocks.is_empty() {
            println!("{}", blocks.join("\n\n"));
        }
    }
    if missing.is_empty() { 0 } else { 1 }
}
