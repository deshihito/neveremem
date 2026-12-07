use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use regex::Regex;
use serde_json::{json, Value};

use crate::frontmatter::{fm_get_int, fm_get_list, fm_get_str, fm_is_true, parse_entry};
use crate::util::{sha256_hex, sorted_md_files};
use crate::validate::parent_re;

pub const TOP_LIMIT: usize = 60;
pub const DEFAULT_MAX_CHARS: usize = 4000;

#[derive(Debug, Clone)]
pub struct IndexEntry {
    pub id: String,
    pub file: String,
    pub etype: String,
    pub subject: String,
    pub parent: String,
    pub for_field: String,
    pub depth: String,
    pub pin: bool,
    pub ttl_days: Option<i64>,
    pub locked: bool,
    pub updated: String,
    pub event_date: String,
    pub salience: i64,
    pub status: String,
    pub keywords: Vec<String>,
    pub related: Vec<String>,
    pub summary: String,
}

impl IndexEntry {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "file": self.file,
            "type": self.etype,
            "subject": self.subject,
            "parent": self.parent,
            "for": self.for_field,
            "depth": self.depth,
            "pin": self.pin,
            "ttl_days": self.ttl_days,
            "locked": self.locked,
            "updated": self.updated,
            "event_date": self.event_date,
            "salience": self.salience,
            "status": self.status,
            "keywords": self.keywords,
            "related": self.related,
            "summary": self.summary,
        })
    }
}

fn safe_stem_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^A-Za-z0-9._-]+").unwrap())
}

fn safe_subject_stem(subject: &str, used: &mut HashMap<String, String>) -> String {
    let raw = if subject.is_empty() { "unknown" } else { subject };
    let replaced = safe_stem_re().replace_all(raw, "_");
    let mut base = replaced.trim_matches(|c| c == '.' || c == '_').to_string();
    if base.is_empty() || base == "." || base == ".." {
        base = "subject".to_string();
    }
    let mut candidate = base.clone();
    if let Some(prev) = used.get(&candidate) {
        if prev != subject {
            let digest = &sha256_hex(subject.as_bytes())[..6];
            candidate = format!("{}-{}", base, digest);
        }
    }
    used.insert(candidate.clone(), subject.to_string());
    candidate
}

pub fn load_entries(root: &Path) -> Vec<IndexEntry> {
    let mut entries = Vec::new();
    let entries_dir = root.join("entries");
    if !entries_dir.is_dir() {
        return entries;
    }
    for path in sorted_md_files(&entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&text);
        let first_line = body.lines().next().unwrap_or("");
        let summary: String = first_line.chars().take(60).collect();
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();

        let id_str = fm_get_str(&fm, "id");
        let id = if id_str.is_empty() { stem } else { id_str.to_string() };
        let depth_str = fm_get_str(&fm, "depth");
        let depth = if depth_str.is_empty() { "surface".to_string() } else { depth_str.to_string() };
        let status_str = fm_get_str(&fm, "status");
        let status = if status_str.is_empty() { "active".to_string() } else { status_str.to_string() };

        let ttl_val = match fm.get("ttl_days") {
            Some(v) => {
                let s = v.to_string_lossy();
                match crate::frontmatter::parse_unicode_int(&s) {
                    Some(n) if n > 0 => Some(n),
                    _ => None,
                }
            }
            None => None,
        };

        entries.push(IndexEntry {
            id,
            file: format!("entries/{}", fname),
            etype: fm_get_str(&fm, "type").to_string(),
            subject: fm_get_str(&fm, "subject").to_string(),
            parent: fm_get_str(&fm, "parent").to_string(),
            for_field: fm_get_str(&fm, "for").to_string(),
            depth,
            pin: fm_is_true(&fm, "pin"),
            ttl_days: ttl_val,
            locked: fm_is_true(&fm, "locked"),
            updated: fm_get_str(&fm, "updated").to_string(),
            event_date: fm_get_str(&fm, "event_date").to_string(),
            salience: fm_get_int(&fm, "salience", 1),
            status,
            keywords: fm_get_list(&fm, "keywords").to_vec(),
            related: fm_get_list(&fm, "related").to_vec(),
            summary,
        });
    }
    // Sort: salience desc, updated desc, id asc
    entries.sort_by(|a, b| {
        b.salience
            .cmp(&a.salience)
            .then_with(|| b.updated.cmp(&a.updated))
            .then_with(|| a.id.cmp(&b.id))
    });
    entries
}

fn entry_line(e: &IndexEntry, prefix: &str) -> String {
    format!(
        "- [{}]({}{}) — {} / {} / salience {}",
        e.summary, prefix, e.file, e.etype, e.subject, e.salience
    )
}

fn clean_subindexes(index_dir: &Path) {
    if index_dir.is_dir() {
        if let Ok(rd) = fs::read_dir(index_dir) {
            for child in rd.flatten() {
                let p = child.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

fn write_hierarchy_indexes(index_dir: &Path, entries: &[IndexEntry]) -> Result<(Vec<String>, BTreeSet<String>), std::io::Error> {
    let mut domains: BTreeMap<String, (Vec<&IndexEntry>, BTreeMap<String, Vec<&IndexEntry>>)> = BTreeMap::new();
    for e in entries {
        if e.parent.is_empty() || !parent_re().is_match(&e.parent) {
            continue;
        }
        let mut parts = e.parent.splitn(2, '/');
        let dom = parts.next().unwrap().to_string();
        let sub = parts.next().map(|s| s.to_string());
        let bucket = domains.entry(dom).or_insert_with(|| (Vec::new(), BTreeMap::new()));
        match sub {
            None => bucket.0.push(e),
            Some(s) => bucket.1.entry(s).or_default().push(e),
        }
    }
    if domains.is_empty() {
        return Ok((Vec::new(), BTreeSet::new()));
    }
    fs::create_dir_all(index_dir)?;
    let mut top_links = Vec::new();
    let mut reserved = BTreeSet::new();

    for (dom, (direct, subs)) in &domains {
        reserved.insert(dom.clone());
        let total = direct.len() + subs.values().map(|v| v.len()).sum::<usize>();
        let sub_note = if subs.is_empty() {
            String::new()
        } else {
            format!(" ({} sub)", subs.len())
        };
        top_links.push(format!("- [{}](index/{}.md) — {} entries{}", dom, dom, total, sub_note));

        let mut dlines = vec![format!("# INDEX: {}", dom), String::new()];
        for e in direct {
            dlines.push(entry_line(e, "../"));
        }
        if !subs.is_empty() {
            if !direct.is_empty() {
                dlines.push(String::new());
            }
            dlines.push("## Subdomains".to_string());
            dlines.push(String::new());
            let sub_dir = index_dir.join(dom);
            fs::create_dir_all(&sub_dir)?;
            for (sub, members) in subs {
                dlines.push(format!("- [{}/{}]({}/{}.md) — {} entries", dom, sub, dom, sub, members.len()));
                let mut slines = vec![format!("# INDEX: {}/{}", dom, sub), String::new()];
                for e in members {
                    slines.push(entry_line(e, "../../"));
                }
                slines.push(String::new());
                fs::write(sub_dir.join(format!("{}.md", sub)), slines.join("\n"))?;
            }
        }
        dlines.push(String::new());
        fs::write(index_dir.join(format!("{}.md", dom)), dlines.join("\n"))?;
    }
    Ok((top_links, reserved))
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut top_limit: usize = TOP_LIMIT;
    let mut max_chars: usize = DEFAULT_MAX_CHARS;
    let mut quiet = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quiet" => quiet = true,
            "--top-limit" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --top-limit requires a value");
                    return 2;
                }
                match args[i].parse::<usize>() {
                    Ok(v) => top_limit = v,
                    Err(_) => {
                        eprintln!("error: invalid --top-limit '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "--max-chars" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --max-chars requires a value");
                    return 2;
                }
                match args[i].parse::<usize>() {
                    Ok(v) => max_chars = v,
                    Err(_) => {
                        eprintln!("error: invalid --max-chars '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "-h" | "--help" => {
                println!("usage: neveremem index <memory-repo> [--top-limit 60] [--max-chars 4000]");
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
    let entries = load_entries(root);
    let index_dir = root.join("index");

    let json_entries: Vec<Value> = entries.iter().map(|e| e.to_json()).collect();
    let json_doc = json!({ "entries": json_entries });
    let json_str = format!("{}\n", serde_json::to_string_pretty(&json_doc).unwrap_or_default());
    if let Err(err) = fs::write(root.join("index.json"), json_str) {
        eprintln!("error: cannot write index.json: {}", err);
        return 1;
    }

    clean_subindexes(&index_dir);
    let (hierarchy_links, reserved_domains) = match write_hierarchy_indexes(&index_dir, &entries) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("error: cannot write hierarchy indexes: {}", err);
            return 1;
        }
    };

    let mut top_entries: Vec<&IndexEntry> = Vec::new();
    let mut overflow: Vec<&IndexEntry> = Vec::new();
    let mut used_chars = 0usize;
    for e in &entries {
        let line = entry_line(e, "");
        let line_len = line.chars().count();
        let within_count = top_entries.len() < top_limit;
        let within_budget = top_entries.is_empty() || (used_chars + line_len + 1 <= max_chars);
        if within_count && within_budget && overflow.is_empty() {
            top_entries.push(e);
            used_chars += line_len + 1;
        } else {
            overflow.push(e);
        }
    }

    if overflow.is_empty() {
        let mut lines = vec!["# INDEX".to_string(), String::new()];
        for e in &top_entries {
            lines.push(entry_line(e, ""));
        }
        if !hierarchy_links.is_empty() {
            lines.push(String::new());
            lines.push("## Hierarchy".to_string());
            lines.push(String::new());
            lines.extend(hierarchy_links);
        }
        lines.push(String::new());
        if let Err(err) = fs::write(root.join("INDEX.md"), lines.join("\n")) {
            eprintln!("error: cannot write INDEX.md: {}", err);
            return 1;
        }
        let suffix = if reserved_domains.is_empty() {
            String::new()
        } else {
            format!(" + {} domains", reserved_domains.len())
        };
        if !quiet {
            println!("indexed {} entries, flat{}", entries.len(), suffix);
        }
        return 0;
    }

    let mut groups: BTreeMap<String, Vec<&IndexEntry>> = BTreeMap::new();
    for e in overflow {
        if !e.parent.is_empty() && parent_re().is_match(&e.parent) {
            continue;
        }
        groups.entry(e.subject.clone()).or_default().push(e);
    }

    if let Err(err) = fs::create_dir_all(&index_dir) {
        eprintln!("error: cannot create index directory: {}", err);
        return 1;
    }
    let mut used_stems: HashMap<String, String> = reserved_domains
        .iter()
        .map(|d| (d.clone(), format!("__domain__:{}", d)))
        .collect();
    let mut lines = vec!["# INDEX".to_string(), String::new()];
    for e in &top_entries {
        lines.push(entry_line(e, ""));
    }
    if !hierarchy_links.is_empty() {
        lines.push(String::new());
        lines.push("## Hierarchy".to_string());
        lines.push(String::new());
        lines.extend(hierarchy_links);
    }
    if !groups.is_empty() {
        lines.push(String::new());
        lines.push("## Overflow by subject".to_string());
        lines.push(String::new());
        for (subject, members) in &groups {
            let stem = safe_subject_stem(subject, &mut used_stems);
            lines.push(format!("- [{}](index/{}.md) — {} entries", subject, stem, members.len()));
            let mut glines = vec![format!("# INDEX: {}", subject), String::new()];
            for e in members {
                glines.push(entry_line(e, "../"));
            }
            glines.push(String::new());
            if let Err(err) = fs::write(index_dir.join(format!("{}.md", stem)), glines.join("\n")) {
                eprintln!("error: cannot write overflow index {}.md: {}", stem, err);
                return 1;
            }
        }
    }
    lines.push(String::new());
    if let Err(err) = fs::write(root.join("INDEX.md"), lines.join("\n")) {
        eprintln!("error: cannot write INDEX.md: {}", err);
        return 1;
    }
    let dom_suffix = if reserved_domains.is_empty() {
        String::new()
    } else {
        format!(" + {} domains", reserved_domains.len())
    };
    if !quiet {
        println!(
            "indexed {} entries, top {} + {} overflow subjects{}",
            entries.len(),
            top_entries.len(),
            groups.len(),
            dom_suffix
        );
    }
    0
}
