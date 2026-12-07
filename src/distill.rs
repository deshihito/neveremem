use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use regex::Regex;
use serde_json::json;

use crate::build_index;
use crate::frontmatter::{dump_entry, fm_get_list, fm_get_str, fm_is_true, parse_entry, FmValue};
use crate::text_search::{extract_entities, tokenize};
use crate::util::sorted_md_files;

fn stem_en(w: &str) -> String {
    if !w.is_ascii() || w.len() <= 3 {
        return w.to_string();
    }
    if w.len() > 4 && (w.ends_with("ies") || w.ends_with("ied")) {
        return format!("{}y", &w[..w.len() - 3]);
    }
    const SUFFIXES: &[&str] = &[
        "ingly", "edly", "ation", "ition", "ment", "ness", "able", "ible", "ical", "ious", "eous",
        "ings", "ers", "est", "ful", "less", "ity", "ive", "ous", "ing", "ed", "es", "ly", "er",
        "al", "s",
    ];
    for suf in SUFFIXES {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            let mut base = &w[..w.len() - suf.len()];
            let b = base.as_bytes();
            if b.len() >= 3
                && b[b.len() - 1] == b[b.len() - 2]
                && !matches!(b[b.len() - 1], b'l' | b's' | b'z')
            {
                base = &base[..base.len() - 1];
            }
            return base.to_string();
        }
    }
    w.to_string()
}

/// Extract ISO YYYY-MM-DD date from a session header line such as `[Session 1: 8 May, 2023]`
/// or `[19 June, 2023]`. Uses ASCII `[0-9]` only to remain UTF-8 safe.
pub fn extract_iso_event_date(header_line: &str) -> Option<String> {
    static DMY_RE: OnceLock<Regex> = OnceLock::new();
    static MDY_RE: OnceLock<Regex> = OnceLock::new();
    static ISO_RE: OnceLock<Regex> = OnceLock::new();

    let iso = ISO_RE.get_or_init(|| Regex::new(r"\b([0-9]{4})-([0-9]{2})-([0-9]{2})\b").unwrap());
    if let Some(c) = iso.captures(header_line) {
        let mo: u32 = c[2].parse().ok()?;
        let dy: u32 = c[3].parse().ok()?;
        if (1..=12).contains(&mo) && (1..=31).contains(&dy) {
            return Some(format!("{}-{:02}-{:02}", &c[1], mo, dy));
        }
    }

    let mon_num = |m: &str| -> Option<u32> {
        match m.to_ascii_lowercase().as_str() {
            "january" | "jan" => Some(1),
            "february" | "feb" => Some(2),
            "march" | "mar" => Some(3),
            "april" | "apr" => Some(4),
            "may" => Some(5),
            "june" | "jun" => Some(6),
            "july" | "jul" => Some(7),
            "august" | "aug" => Some(8),
            "september" | "sep" => Some(9),
            "october" | "oct" => Some(10),
            "november" | "nov" => Some(11),
            "december" | "dec" => Some(12),
            _ => None,
        }
    };

    let dmy = DMY_RE
        .get_or_init(|| Regex::new(r"(?i)\b([0-9]{1,2})\s+([A-Za-z]+),?\s+([0-9]{4})\b").unwrap());
    if let Some(c) = dmy.captures(header_line) {
        if let Some(mo) = mon_num(&c[2]) {
            let dy: u32 = c[1].parse().ok()?;
            if (1..=31).contains(&dy) {
                return Some(format!("{}-{:02}-{:02}", &c[3], mo, dy));
            }
        }
    }

    let mdy = MDY_RE
        .get_or_init(|| Regex::new(r"(?i)\b([A-Za-z]+)\s+([0-9]{1,2}),?\s+([0-9]{4})\b").unwrap());
    if let Some(c) = mdy.captures(header_line) {
        if let Some(mo) = mon_num(&c[1]) {
            let dy: u32 = c[2].parse().ok()?;
            if (1..=31).contains(&dy) {
                return Some(format!("{}-{:02}-{:02}", &c[3], mo, dy));
            }
        }
    }

    None
}

/// General-purpose reverse hypernym facet ontology:
/// maps concrete stems found in memory text to higher-level query keywords.
const FACET_RULES: &[(&[&str], &[&str])] = &[
    (
        &["identity", "lgbtq", "gender", "community"],
        &["transgend", "lgbtq", "gay", "lesbian", "queer", "nonbinari", "gender", "pride", "trans"],
    ),
    (
        &["relationship", "status", "family", "marriage"],
        &[
            "singl", "marri", "divorc", "partner", "boyfriend", "girlfriend", "husband", "wife",
            "fianc", "spous", "wed", "engag", "parent",
        ],
    ),
    (
        &["activities", "hobbies", "self-care", "destress"],
        &[
            "paint", "camp", "swim", "run", "hik", "potteri", "cook", "bak", "danc", "yoga",
            "cycl", "bik", "garden", "kayak", "guitar", "piano", "violin", "photographi", "draw",
            "craft", "medit", "relax", "unwind", "therapi",
        ],
    ),
    (
        &["education", "career", "field", "study"],
        &[
            "colleg", "univers", "degre", "major", "studi", "counsel", "psycholog", "mental",
            "career", "graduat", "professor", "research", "scholar", "certif", "licens",
        ],
    ),
    (
        &["pets", "animals"],
        &["dog", "cat", "puppi", "kitten", "pet", "retriev", "vet", "shelter", "adopt"],
    ),
    (
        &["events", "celebration", "milestones"],
        &["parad", "festiv", "concert", "anniversari", "birthday", "marathon", "exhibit", "workshop", "confer"],
    ),
];

fn compact_image_tags(line: &str) -> String {
    static IMG_RE: OnceLock<Regex> = OnceLock::new();
    let re = IMG_RE.get_or_init(|| Regex::new(r"(?i)\[Image:([^\]]*)\]").unwrap());
    if !re.is_match(line) {
        return line.to_string();
    }
    re.replace_all(line, |caps: &regex::Captures| {
        let inner = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let mut keep: Vec<&str> = Vec::new();
        for w in inner.split(|c: char| !c.is_alphanumeric()) {
            if w.len() <= 2 {
                continue;
            }
            let low = w.to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "the" | "and" | "for" | "with" | "from" | "that" | "this" | "into" | "over"
                    | "image" | "photo" | "picture" | "photograph" | "showing" | "shows"
                    | "holding" | "standing" | "sitting" | "wearing" | "smiling"
                    | "looking" | "person" | "people" | "man" | "woman" | "background"
                    | "foreground" | "front" | "their" | "hand" | "hands" | "some" | "very"
            ) {
                continue;
            }
            keep.push(w);
            if keep.len() >= 3 {
                break;
            }
        }
        if keep.is_empty() {
            String::new()
        } else {
            format!("[img:{}]", keep.join(" "))
        }
    })
    .into_owned()
}

fn is_pure_phatic_line(line: &str) -> bool {
    static PHATIC_RE: OnceLock<Regex> = OnceLock::new();
    let re = PHATIC_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(hey|hi|hello|oh|wow|haha|lol|yeah|yep|yup|sure|okay|ok|awesome|nice|cool|great|thanks|thank you|bye|take care|sounds good|sounds great|congrats|congratulations|no problem|of course)\b",
        )
        .unwrap()
    });
    // Never drop non-ASCII or numeric lines
    if !line.is_ascii() || line.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    let body = match line.find(':') {
        Some(idx) if idx <= 24 && !line[..idx].contains('[') => line[idx + 1..].trim(),
        _ => line.trim(),
    };
    if body.is_empty() {
        return true;
    }
    let words: Vec<&str> = body.split_whitespace().collect();
    if words.len() > 4 {
        return false;
    }
    // Keep negation/temporal words even in short turns
    for w in &words {
        let low = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "not" | "never" | "no" | "none" | "nothing" | "yesterday" | "today" | "tomorrow"
        ) {
            return false;
        }
    }
    re.is_match(body)
}

/// Losslessly clean raw log lines: compact `[Image: ...]` boilerplate and drop pure-phatic greeting-only lines.
pub fn distill_body(body: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for (idx, raw) in body.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Always keep header line 0 verbatim
        if idx == 0 && (trimmed.starts_with('[') || trimmed.starts_with('#')) {
            out.push(trimmed.to_string());
            continue;
        }
        let compacted = compact_image_tags(trimmed);
        let c = compacted.trim();
        if c.is_empty() || is_pure_phatic_line(c) {
            continue;
        }
        out.push(c.to_string());
    }
    if out.is_empty() {
        body.to_string()
    } else {
        out.join("\n")
    }
}

/// Derive facet hypernym keywords and high-IDF entity keywords for an entry.
pub fn derive_keywords(
    existing: &[String],
    body: &str,
    corpus_df: &HashMap<String, usize>,
    corpus_n: usize,
    max_keywords: usize,
) -> Vec<String> {
    let mut kws: BTreeSet<String> = existing
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let toks = tokenize(body);
    let stems: HashSet<String> = toks.iter().map(|t| stem_en(t)).collect();
    for &(facet_kws, triggers) in FACET_RULES {
        if triggers.iter().any(|&tr| stems.contains(tr)) {
            for &fk in facet_kws {
                kws.insert(fk.to_string());
            }
        }
    }

    // Add rare/distinctive entity tokens from the entry
    let ents = extract_entities(body);
    let mut scored_ents: Vec<(f64, String)> = ents
        .into_iter()
        .filter(|e| e.len() >= 3 && !kws.contains(e))
        .map(|e| {
            let df = *corpus_df.get(&e).unwrap_or(&1) as f64;
            let idf = (((corpus_n as f64) + 1.0) / (df + 1.0)).ln() + 1.0;
            (idf, e)
        })
        .collect();
    scored_ents.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    for (_, e) in scored_ents {
        if kws.len() >= max_keywords {
            break;
        }
        kws.insert(e);
    }

    kws.into_iter().take(max_keywords).collect()
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut dry_run = false;
    let mut as_json = false;
    let mut include_all = false;
    let mut max_keywords: usize = 24;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dry-run" => dry_run = true,
            "--json" => as_json = true,
            "--all" => include_all = true,
            "--max-keywords" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --max-keywords requires an int");
                    return 2;
                }
                match args[i].parse::<usize>() {
                    Ok(v) if v > 0 => max_keywords = v,
                    _ => {
                        eprintln!("error: invalid --max-keywords '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "-h" | "--help" => {
                println!(
                    "usage: neveremem distill <memory-repo> [--all] [--max-keywords 24] [--dry-run] [--json]"
                );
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

    let repo_str = match repo {
        Some(r) => r,
        None => {
            eprintln!("error: missing required argument <memory-repo>");
            return 2;
        }
    };
    let root = Path::new(&repo_str);
    let entries_dir = root.join("entries");
    if !entries_dir.is_dir() {
        eprintln!("error: entries directory not found: {}", entries_dir.display());
        return 2;
    }

    let paths = sorted_md_files(&entries_dir);
    let mut parsed = Vec::with_capacity(paths.len());
    let mut corpus_df: HashMap<String, usize> = HashMap::new();
    for path in paths {
        let raw = fs::read_to_string(&path).unwrap_or_default();
        let (fm, body) = parse_entry(&raw);
        let ents = extract_entities(&body);
        for e in ents {
            *corpus_df.entry(e).or_insert(0) += 1;
        }
        parsed.push((path, raw, fm, body));
    }
    let corpus_n = parsed.len().max(1);

    let mut updated_count = 0usize;
    let mut chars_before_total = 0usize;
    let mut chars_after_total = 0usize;
    let mut added_dates = 0usize;
    let mut added_keywords_total = 0usize;

    for (path, raw, mut fm, body) in parsed {
        let status = fm_get_str(&fm, "status");
        if (!status.is_empty() && status != "active") || fm_is_true(&fm, "locked") {
            continue;
        }
        let etype = fm_get_str(&fm, "type");
        if !include_all && etype != "episode" {
            continue;
        }

        let new_body = distill_body(&body);
        chars_before_total += body.len();
        chars_after_total += new_body.len();

        // Populate event_date from header line if missing
        let mut date_added = false;
        if fm_get_str(&fm, "event_date").is_empty() {
            if let Some(first_line) = new_body.lines().next() {
                if let Some(iso) = extract_iso_event_date(first_line) {
                    fm.insert("event_date".to_string(), FmValue::Str(iso));
                    date_added = true;
                }
            }
        }

        // Populate/merge facet + entity keywords
        let existing_kws: Vec<String> = fm_get_list(&fm, "keywords").to_vec();
        let new_kws = derive_keywords(&existing_kws, &new_body, &corpus_df, corpus_n, max_keywords);
        let kw_delta = new_kws.len().saturating_sub(existing_kws.len());
        if !new_kws.is_empty() {
            fm.insert("keywords".to_string(), FmValue::List(new_kws));
        }

        let rendered = dump_entry(&fm, &new_body);
        if rendered != raw {
            updated_count += 1;
            if date_added {
                added_dates += 1;
            }
            added_keywords_total += kw_delta;
            if !dry_run {
                if let Err(e) = fs::write(&path, rendered) {
                    eprintln!("error: failed writing {}: {}", path.display(), e);
                    return 1;
                }
            }
        }
    }

    if !dry_run && updated_count > 0 {
        let rc = build_index::run(&[repo_str.clone(), "--quiet".to_string()]);
        if rc != 0 {
            return rc;
        }
    }

    if as_json {
        let out = json!({
            "updated": updated_count,
            "added_dates": added_dates,
            "added_keywords": added_keywords_total,
            "chars_before": chars_before_total,
            "chars_after": chars_after_total,
            "dry_run": dry_run,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        println!(
            "distilled={} added_dates={} added_keywords={} chars={}->{} dry_run={}",
            updated_count, added_dates, added_keywords_total, chars_before_total, chars_after_total, dry_run
        );
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_iso_event_date_parses_dmy_mdy_and_skips_fullwidth() {
        assert_eq!(
            extract_iso_event_date("[Session 1: 8 May, 2023]"),
            Some("2023-05-08".to_string())
        );
        assert_eq!(
            extract_iso_event_date("[June 19, 2023]"),
            Some("2023-06-19".to_string())
        );
        assert_eq!(extract_iso_event_date("[Session 1: 8 May, ２０２３]"), None);
    }

    #[test]
    fn distill_body_compacts_image_tags_and_drops_pure_phatic_only() {
        let raw = "[Session 1: 8 May, 2023]\nBob: Haha nice!\nAlice: Sure, I never eat peanuts. [Image: a photo of a person holding a frisbee in their hand]\nAlice: I moved to 東京 last year.";
        let out = distill_body(raw);
        assert!(out.contains("[Session 1: 8 May, 2023]"));
        assert!(!out.contains("Haha nice!"));
        assert!(out.contains("never eat peanuts"));
        assert!(out.contains("[img:frisbee]"));
        assert!(out.contains("東京"));
    }
}
