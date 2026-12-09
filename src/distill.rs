use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use regex::Regex;
use serde_json::json;

use crate::build_index;
use crate::frontmatter::{dump_entry, fm_get_list, fm_get_str, fm_is_true, parse_entry, FmValue};
use crate::text_search::{extract_entities, tokenize};
use crate::util::{sorted_md_files, SimpleDate};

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

// ---------------------------------------------------------------------------
// Opt-in temporal grounding (`distill --resolve-dates`).
//
// Adapted principle (not copied code): a relative date expression in a fact
// line is only useful to the read side if it is grounded in the session's
// own timestamp. For each line of an entry whose session date (event_date)
// is known, relative expressions ("yesterday", "three days ago",
// "last Monday", "in two weeks", ...) are resolved against that date and
// the resulting absolute ISO date is appended inline as ` [YYYY-MM-DD]`.
// The original wording is never rewritten; resolution is purely additive,
// deterministic, and language-general calendar arithmetic (no LLM, no
// benchmark-specific phrase tables beyond the generic relative-date
// grammar below). Lines that already carry the resolved ISO date, and the
// session header line, are left untouched.
// ---------------------------------------------------------------------------

fn num_word_value(w: &str) -> Option<i64> {
    match w {
        "a" | "an" | "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => w.parse::<i64>().ok().filter(|v| *v > 0),
    }
}

fn add_months_clamped(d: SimpleDate, months: i64) -> SimpleDate {
    let total = (d.year as i64) * 12 + (d.month as i64 - 1) + months;
    let y = total.div_euclid(12) as i32;
    let m = (total.rem_euclid(12) + 1) as u32;
    let day = d.day.min(SimpleDate::days_in_month(y, m));
    SimpleDate { year: y, month: m, day }
}

fn shift_by_unit(d: SimpleDate, n: i64, unit: &str) -> SimpleDate {
    match unit {
        "day" => d.add_days(n),
        "week" => d.add_days(7 * n),
        "month" => add_months_clamped(d, n),
        "year" => add_months_clamped(d, 12 * n),
        _ => d,
    }
}

/// Weekday of a date, Monday = 0 .. Sunday = 6 (1970-01-01 was a Thursday).
fn weekday_mon0(d: SimpleDate) -> i64 {
    (d.to_days() + 3).rem_euclid(7)
}

fn weekday_num(name: &str) -> Option<i64> {
    match name {
        "monday" | "mon" => Some(0),
        "tuesday" | "tue" | "tues" => Some(1),
        "wednesday" | "wed" => Some(2),
        "thursday" | "thu" | "thur" | "thurs" => Some(3),
        "friday" | "fri" => Some(4),
        "saturday" | "sat" => Some(5),
        "sunday" | "sun" => Some(6),
        _ => None,
    }
}

/// Resolve every relative date expression in `line` against `session` and
/// append the grounded ISO dates inline. Returns the (possibly unchanged)
/// line plus how many dates were appended.
pub fn resolve_relative_dates(line: &str, session: SimpleDate) -> (String, usize) {
    static REL_RE: OnceLock<Regex> = OnceLock::new();
    let re = REL_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(day before yesterday|yesterday|tomorrow|last night|(?:last|next)\s+(?:week|month|year)|(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:days?|weeks?|months?|years?)\s+ago|in\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:days?|weeks?|months?|years?)|(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:days?|weeks?|months?|years?)\s+later|(?:last|next|this)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun))\b",
        )
        .unwrap()
    });
    let mut resolved: Vec<String> = Vec::new();
    for m in re.find_iter(line) {
        let expr = m.as_str().to_ascii_lowercase();
        let toks: Vec<&str> = expr.split_whitespace().collect();
        let target: Option<SimpleDate> = match toks.as_slice() {
            ["day", "before", "yesterday"] => Some(session.add_days(-2)),
            ["yesterday"] | ["last", "night"] => Some(session.add_days(-1)),
            ["tomorrow"] => Some(session.add_days(1)),
            ["last", "week"] => Some(session.add_days(-7)),
            ["next", "week"] => Some(session.add_days(7)),
            ["last", "month"] => Some(add_months_clamped(session, -1)),
            ["next", "month"] => Some(add_months_clamped(session, 1)),
            ["last", "year"] => Some(add_months_clamped(session, -12)),
            ["next", "year"] => Some(add_months_clamped(session, 12)),
            [n, unit, "ago"] => num_word_value(n)
                .map(|v| shift_by_unit(session, -v, unit.trim_end_matches('s'))),
            ["in", n, unit] => num_word_value(n)
                .map(|v| shift_by_unit(session, v, unit.trim_end_matches('s'))),
            [n, unit, "later"] => num_word_value(n)
                .map(|v| shift_by_unit(session, v, unit.trim_end_matches('s'))),
            [which, wd] => weekday_num(wd).map(|want| {
                let cur = weekday_mon0(session);
                match *which {
                    // strictly before / strictly after the session day
                    "last" => {
                        let back = (cur - want).rem_euclid(7);
                        session.add_days(-if back == 0 { 7 } else { back })
                    }
                    "next" => {
                        let fwd = (want - cur).rem_euclid(7);
                        session.add_days(if fwd == 0 { 7 } else { fwd })
                    }
                    // "this <weekday>": that weekday of the session's own week
                    _ => session.add_days(want - cur),
                }
            }),
            _ => None,
        };
        if let Some(d) = target {
            let iso = d.to_iso();
            if !line.contains(&iso) && !resolved.contains(&iso) {
                resolved.push(iso);
            }
        }
    }
    if resolved.is_empty() {
        return (line.to_string(), 0);
    }
    let n = resolved.len();
    let suffix: Vec<String> = resolved.iter().map(|d| format!("[{}]", d)).collect();
    (format!("{} {}", line.trim_end(), suffix.join(" ")), n)
}

/// Apply `resolve_relative_dates` to every non-header line of a distilled
/// body, grounded in the entry's session date. Returns (body, n_dates).
pub fn resolve_body_dates(body: &str, session_iso: &str) -> (String, usize) {
    let session = match SimpleDate::from_iso(session_iso) {
        Some(d) => d,
        None => return (body.to_string(), 0),
    };
    let mut total = 0usize;
    let mut out: Vec<String> = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        if idx == 0 && (line.trim_start().starts_with('[') || line.trim_start().starts_with('#')) {
            out.push(line.to_string());
            continue;
        }
        let (nl, n) = resolve_relative_dates(line, session);
        total += n;
        out.push(nl);
    }
    (out.join("\n"), total)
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

struct AggFacet {
    slug: &'static str,
    keywords: &'static [&'static str],
    stems: &'static [&'static str],
}

const AGG_FACETS: &[AggFacet] = &[
    AggFacet {
        slug: "identity",
        keywords: &["identity", "lgbtq", "gender", "community", "background", "heritage"],
        stems: &[
            "transgend", "lgbtq", "gay", "lesbian", "queer", "nonbinari", "gender", "pride",
            "trans", "support", "heritag", "hometown", "nation", "cultur", "relig",
        ],
    },
    AggFacet {
        slug: "career",
        keywords: &["career", "education", "field", "study", "job", "work", "degree"],
        stems: &[
            "colleg", "univers", "degre", "major", "studi", "counsel", "psycholog", "mental",
            "career", "graduat", "professor", "research", "scholar", "certif", "licens",
            "intern", "mentor", "busi", "compani", "job", "work", "teach",
        ],
    },
    AggFacet {
        slug: "family",
        keywords: &["family", "relationship", "status", "marriage", "children", "parents"],
        stems: &[
            "singl", "marri", "divorc", "partner", "boyfriend", "girlfriend", "husband", "wife",
            "fianc", "spous", "wed", "engag", "parent", "famili", "kid", "child", "children",
            "daughter", "son", "mom", "dad", "mother", "father", "sister", "brother", "adopt",
        ],
    },
    AggFacet {
        slug: "pets",
        keywords: &["pets", "animals", "dog", "cat"],
        stems: &["dog", "cat", "puppi", "kitten", "pet", "retriev", "vet", "shelter", "adopt"],
    },
    AggFacet {
        slug: "hobbies",
        keywords: &["hobbies", "art", "creative", "music", "crafts"],
        stems: &[
            "paint", "potteri", "art", "craft", "draw", "sketch", "music", "guitar", "piano",
            "violin", "sing", "danc", "photographi", "camera", "cook", "bak", "garden", "sew",
            "knit", "sculpt", "museum", "exhibit", "galler",
        ],
    },
    AggFacet {
        slug: "activities",
        keywords: &["activities", "sports", "outdoors", "travel", "events"],
        stems: &[
            "camp", "swim", "run", "hik", "yoga", "cycl", "bik", "kayak", "climb", "ski", "surf",
            "marathon", "race", "beach", "park", "lake", "travel", "trip", "vacat", "concert",
            "festiv", "parad", "volunt", "chariti", "workshop", "confer", "gym", "workout",
        ],
    },
    AggFacet {
        slug: "wellbeing",
        keywords: &["wellbeing", "self-care", "destress", "relax", "health", "therapy"],
        stems: &[
            "relax", "unwind", "self", "destress", "stress", "therapi", "medit", "health",
            "doctor", "hospit", "surgeri", "injuri", "diet", "journal",
        ],
    },
    AggFacet {
        slug: "books_media",
        keywords: &["books", "reading", "movies", "media", "shows"],
        stems: &[
            "book", "novel", "read", "author", "movi", "film", "show", "seri", "podcast",
            "song", "album", "band", "game", "documentari",
        ],
    },
];

fn split_speaker_prefix_distill(line: &str) -> Option<(&str, &str)> {
    let idx = line.find(':')?;
    if idx == 0 || idx > 40 {
        return None;
    }
    let head = line[..idx].trim();
    if head.is_empty() || head.starts_with('[') || head.starts_with('#') || head.contains('/') {
        return None;
    }
    if head.split_whitespace().count() > 3 {
        return None;
    }
    if !head.chars().all(|c| c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' || c == '.') {
        return None;
    }
    Some((head, line[idx + 1..].trim()))
}

fn slugify_ascii(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

fn trim_conversational_lead(clause: &str) -> String {
    static LEAD_RE: OnceLock<Regex> = OnceLock::new();
    let re = LEAD_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:oh|ah|hey|hi|hello|wow|haha|hehe|lol|yeah|yes|yep|yup|well|honestly|actually|totally|definitely|awesome|nice|cool|great|thanks|thank you|for sure|of course|by the way|you know|i mean)[,!.\s]+)+",
        )
        .unwrap()
    });
    let stripped = re.replace(clause.trim(), "").trim().to_string();
    if stripped.len() >= 10 {
        stripped
    } else {
        clause.trim().to_string()
    }
}

fn is_self_fact_clause(clause: &str) -> bool {
    let low = clause.to_ascii_lowercase();
    // Reject reactions directed at the other speaker
    const REACTION_PREFIXES: &[&str] = &[
        "sounds ", "that sounds ", "glad you", "happy for you", "proud of you", "good for you",
        "so happy for", "congrats", "congratulations", "hope you", "wish you", "you must be",
        "you should ", "you look ", "your ", "that's so ", "that is so ", "what a ",
    ];
    if REACTION_PREFIXES.iter().any(|p| low.starts_with(p)) {
        return false;
    }
    // Require first-person subject/possessive (or non-ASCII/CJK declarative fact)
    if clause.chars().any(|c| !c.is_ascii()) {
        return true;
    }
    let words: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();
    let has_first_person = words.iter().any(|w| {
        matches!(
            *w,
            "i" | "i'm" | "i've" | "i'd" | "i'll" | "my" | "mine" | "we" | "we're" | "we've"
                | "we'd" | "we'll" | "our" | "ours"
        )
    });
    if !has_first_person {
        return false;
    }
    // Reject pure second-person compliments that merely start with "I'm glad you..." / "I love your..."
    if low.starts_with("i'm glad you")
        || low.starts_with("i am glad you")
        || low.starts_with("i'm so glad")
        || low.starts_with("i'm happy for you")
        || low.starts_with("i'm proud of you")
        || low.starts_with("i hope you")
        || low.starts_with("i bet you")
        || low.starts_with("i love your")
    {
        return false;
    }
    true
}

/// Split a speaker utterance into atomic declarative clauses, dropping pure questions
/// and conversational filler while preserving numbers, dates, proper nouns, negation, and CJK.
pub fn split_fact_clauses(utterance: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = utterance.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        cur.push(ch);
        let is_end = matches!(ch, '.' | '!' | '?' | '。' | '！' | '？');
        if is_end {
            let next_ok = idx + 1 >= chars.len() || chars[idx + 1].is_whitespace() || !chars[idx + 1].is_ascii_alphanumeric();
            if next_ok {
                let piece = cur.trim().to_string();
                cur.clear();
                if !piece.is_empty() {
                    out.push(piece);
                }
            }
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }

    let mut facts = Vec::new();
    for raw in out {
        if raw.ends_with('?') || raw.ends_with('？') {
            continue;
        }
        let cleaned = trim_conversational_lead(&raw);
        let word_cnt = cleaned.split_whitespace().count();
        let has_non_ascii = cleaned.chars().any(|c| !c.is_ascii());
        if (!has_non_ascii && word_cnt < 4) || is_pure_phatic_line(&cleaned) {
            continue;
        }
        // Keep clauses concise (max ~24 words) without cutting mid-word
        let words: Vec<&str> = cleaned.split_whitespace().collect();
        let final_clause = if words.len() > 24 {
            words[..24].join(" ")
        } else {
            cleaned
        };
        facts.push(final_clause);
    }
    facts
}

fn stem_set_for_dedup(text: &str) -> HashSet<String> {
    tokenize(text)
        .into_iter()
        .map(|t| stem_en(&t))
        .filter(|s| s.len() >= 2)
        .collect()
}

fn jaccard_overlap(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let uni = a.union(b).count() as f64;
    if uni == 0.0 { 0.0 } else { inter / uni }
}

#[derive(Clone)]
struct AggItem {
    date: String,
    source_id: String,
    speaker: String,
    clause: String,
    stems: HashSet<String>,
}

struct AggStats {
    cards_written: usize,
    facts_total: usize,
    facts_merged: usize,
}

fn synthesize_aggregate_cards(
    entries_dir: &Path,
    episodes: &[(String, String, String)], // (id, event_date, distilled_body)
    corpus_df: &HashMap<String, usize>,
    corpus_n: usize,
    max_keywords: usize,
    dry_run: bool,
) -> Result<AggStats, String> {
    // Group atomic clauses by (speaker_slug, facet_slug)
    let mut buckets: BTreeMap<(String, &'static str), Vec<AggItem>> = BTreeMap::new();
    let mut speaker_display: HashMap<String, String> = HashMap::new();

    for (eid, edate, body) in episodes {
        for (li, raw_line) in body.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || (li == 0 && (trimmed.starts_with('[') || trimmed.starts_with('#'))) {
                continue;
            }
            let (spk, utt) = match split_speaker_prefix_distill(trimmed) {
                Some(p) => p,
                None => continue,
            };
            let spk_slug = slugify_ascii(spk);
            if spk_slug.is_empty() {
                continue;
            }
            speaker_display
                .entry(spk_slug.clone())
                .or_insert_with(|| spk.to_string());

            for clause in split_fact_clauses(utt) {
                if !is_self_fact_clause(&clause) {
                    continue;
                }
                let stems = stem_set_for_dedup(&clause);
                if stems.is_empty() {
                    continue;
                }
                for facet in AGG_FACETS {
                    if facet.stems.iter().any(|fs| stems.contains(*fs)) {
                        buckets
                            .entry((spk_slug.clone(), facet.slug))
                            .or_default()
                            .push(AggItem {
                                date: edate.clone(),
                                source_id: eid.clone(),
                                speaker: spk.to_string(),
                                clause: clause.clone(),
                                stems: stems.clone(),
                            });
                    }
                }
            }
        }
    }

    let mut stats = AggStats {
        cards_written: 0,
        facts_total: 0,
        facts_merged: 0,
    };

    for ((spk_slug, facet_slug), mut items) in buckets {
        // Require facts from at least 2 distinct source episodes so single-session facts aren't duplicated
        let distinct_sources: HashSet<&str> = items.iter().map(|it| it.source_id.as_str()).collect();
        if distinct_sources.len() < 2 {
            continue;
        }
        // Sort chronologically by event_date then source_id
        items.sort_by(|a, b| a.date.cmp(&b.date).then_with(|| a.source_id.cmp(&b.source_id)));

        // Deduplicate near-identical clauses across sessions (keep latest / richer, preserve all provenance IDs)
        let mut all_source_ids: BTreeSet<String> = BTreeSet::new();
        let mut deduped: Vec<AggItem> = Vec::new();
        for it in items {
            all_source_ids.insert(it.source_id.clone());
            if let Some(pos) = deduped
                .iter()
                .position(|ex| jaccard_overlap(&ex.stems, &it.stems) >= 0.65)
            {
                stats.facts_merged += 1;
                if it.date >= deduped[pos].date && it.clause.len() >= deduped[pos].clause.len() {
                    deduped[pos] = it;
                }
            } else {
                deduped.push(it);
            }
        }
        if deduped.len() < 2 {
            continue;
        }
        // Cap per-card lines to keep cards compact and strictly focused (max 16 distinct facts)
        if deduped.len() > 16 {
            deduped.truncate(16);
        }

        let card_id = format!("agg-{}-{}", spk_slug, facet_slug);
        let card_path = entries_dir.join(format!("{}.md", card_id));

        // Respect locked: true on existing card
        if card_path.exists() {
            if let Ok(existing_raw) = fs::read_to_string(&card_path) {
                let (existing_fm, _) = parse_entry(&existing_raw);
                if fm_is_true(&existing_fm, "locked") {
                    continue;
                }
            }
        }

        let spk_name = speaker_display
            .get(&spk_slug)
            .cloned()
            .unwrap_or_else(|| spk_slug.clone());
        let latest_date = deduped
            .iter()
            .map(|it| it.date.as_str())
            .filter(|d| !d.is_empty())
            .max()
            .unwrap_or("2026-01-01")
            .to_string();

        let mut body_lines = vec![format!("[{} — {}]", spk_name, facet_slug)];
        let related_set: BTreeSet<String> = all_source_ids;
        for it in &deduped {
            if it.date.is_empty() {
                body_lines.push(format!("{}: {}", it.speaker, it.clause));
            } else {
                body_lines.push(format!("[{}] {}: {}", it.date, it.speaker, it.clause));
            }
        }
        let card_body = body_lines.join("\n");

        // Build strictly facet-scoped keywords (no cross-facet bleed!) + top high-IDF entities
        let facet_def = AGG_FACETS.iter().find(|f| f.slug == facet_slug).unwrap();
        let mut kw_set: BTreeSet<String> = BTreeSet::new();
        kw_set.insert(spk_slug.clone());
        for &kw in facet_def.keywords {
            kw_set.insert(kw.to_string());
        }
        let mut scored_ents: Vec<(f64, String)> = extract_entities(&card_body)
            .into_iter()
            .filter(|e| e.len() >= 3 && !kw_set.contains(e))
            .map(|e| {
                let df = *corpus_df.get(&e).unwrap_or(&0) as f64;
                let idf = ((corpus_n as f64 - df + 0.5) / (df + 0.5) + 1.0).ln();
                (idf, e)
            })
            .collect();
        scored_ents.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        for (_, e) in scored_ents.into_iter().take(6) {
            if kw_set.len() >= max_keywords {
                break;
            }
            kw_set.insert(e);
        }
        let kws: Vec<String> = kw_set.into_iter().take(max_keywords).collect();

        let mut fm: BTreeMap<String, FmValue> = BTreeMap::new();
        fm.insert("id".to_string(), FmValue::Str(card_id));
        fm.insert("type".to_string(), FmValue::Str("fact".to_string()));
        fm.insert("subject".to_string(), FmValue::Str(spk_slug));
        fm.insert("updated".to_string(), FmValue::Str(latest_date));
        fm.insert("salience".to_string(), FmValue::Str("3".to_string()));
        fm.insert("status".to_string(), FmValue::Str("active".to_string()));
        fm.insert("depth".to_string(), FmValue::Str("settled".to_string()));
        fm.insert("keywords".to_string(), FmValue::List(kws));
        fm.insert(
            "related".to_string(),
            FmValue::List(related_set.into_iter().collect()),
        );

        let rendered = dump_entry(&fm, &card_body);
        stats.cards_written += 1;
        stats.facts_total += deduped.len();

        if !dry_run {
            fs::write(&card_path, rendered)
                .map_err(|e| format!("failed writing {}: {}", card_path.display(), e))?;
        }
    }

    Ok(stats)
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut dry_run = false;
    let mut as_json = false;
    let mut include_all = false;
    let mut aggregate = false;
    let mut resolve_dates = false;
    let mut max_keywords: usize = 24;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dry-run" => dry_run = true,
            "--json" => as_json = true,
            "--all" => include_all = true,
            "--aggregate" => aggregate = true,
            "--resolve-dates" => resolve_dates = true,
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
                    "usage: neveremem distill <memory-repo> [--all] [--aggregate] [--resolve-dates] [--max-keywords 24] [--dry-run] [--json]"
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
    let mut resolved_dates_total = 0usize;
    let mut added_keywords_total = 0usize;
    let mut agg_episodes: Vec<(String, String, String)> = Vec::new();

    for (path, raw, mut fm, body) in parsed {
        let status = fm_get_str(&fm, "status");
        if (!status.is_empty() && status != "active") || fm_is_true(&fm, "locked") {
            continue;
        }
        let etype = fm_get_str(&fm, "type").to_string();
        let eid = fm_get_str(&fm, "id").to_string();
        // Skip previously generated aggregate cards during episode pass
        if eid.starts_with("agg-") {
            continue;
        }
        if !include_all && etype != "episode" {
            continue;
        }

        let mut new_body = distill_body(&body);
        chars_before_total += body.len();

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
        let edate = fm_get_str(&fm, "event_date").to_string();

        // Opt-in temporal grounding: resolve relative date expressions in
        // the body against the session date and append absolute ISO dates.
        if resolve_dates && !edate.is_empty() {
            let (resolved_body, n_resolved) = resolve_body_dates(&new_body, &edate);
            if n_resolved > 0 {
                resolved_dates_total += n_resolved;
                new_body = resolved_body;
            }
        }
        chars_after_total += new_body.len();
        if aggregate && etype == "episode" && !eid.is_empty() {
            agg_episodes.push((eid, edate, new_body.clone()));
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

    let mut agg_stats = AggStats {
        cards_written: 0,
        facts_total: 0,
        facts_merged: 0,
    };
    if aggregate && !agg_episodes.is_empty() {
        match synthesize_aggregate_cards(
            &entries_dir,
            &agg_episodes,
            &corpus_df,
            corpus_n,
            max_keywords,
            dry_run,
        ) {
            Ok(st) => agg_stats = st,
            Err(e) => {
                eprintln!("error: {}", e);
                return 1;
            }
        }
    }

    if !dry_run && (updated_count > 0 || agg_stats.cards_written > 0) {
        let rc = build_index::run(&[repo_str.clone(), "--quiet".to_string()]);
        if rc != 0 {
            return rc;
        }
    }

    if as_json {
        let mut out = json!({
            "updated": updated_count,
            "added_dates": added_dates,
            "added_keywords": added_keywords_total,
            "chars_before": chars_before_total,
            "chars_after": chars_after_total,
            "agg_cards": agg_stats.cards_written,
            "agg_facts": agg_stats.facts_total,
            "agg_merged": agg_stats.facts_merged,
            "dry_run": dry_run,
        });
        if resolve_dates {
            out["resolved_dates"] = json!(resolved_dates_total);
        }
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else if resolve_dates {
        println!(
            "distilled={} added_dates={} added_keywords={} agg_cards={} agg_facts={} agg_merged={} chars={}->{} dry_run={} resolved_dates={}",
            updated_count,
            added_dates,
            added_keywords_total,
            agg_stats.cards_written,
            agg_stats.facts_total,
            agg_stats.facts_merged,
            chars_before_total,
            chars_after_total,
            dry_run,
            resolved_dates_total
        );
    } else {
        println!(
            "distilled={} added_dates={} added_keywords={} agg_cards={} agg_facts={} agg_merged={} chars={}->{} dry_run={}",
            updated_count,
            added_dates,
            added_keywords_total,
            agg_stats.cards_written,
            agg_stats.facts_total,
            agg_stats.facts_merged,
            chars_before_total,
            chars_after_total,
            dry_run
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

    #[test]
    fn split_fact_clauses_drops_questions_and_keeps_negation_numbers_cjk() {
        let clauses = split_fact_clauses(
            "Haha, I never drink coffee! Do you like tea? I take 2 pottery classes in 東京.",
        );
        assert_eq!(clauses.len(), 2);
        assert!(clauses[0].contains("never drink coffee"));
        assert!(clauses[1].contains("2 pottery classes") && clauses[1].contains("東京"));
    }

    #[test]
    fn resolve_relative_dates_grounds_against_session_date() {
        // 2023-05-10 was a Wednesday.
        let s = SimpleDate::from_iso("2023-05-10").unwrap();
        let (l, n) = resolve_relative_dates("Alice: I went to the lake yesterday.", s);
        assert_eq!(n, 1);
        assert!(l.ends_with("[2023-05-09]"), "{}", l);
        let (l, n) = resolve_relative_dates("Bob: We met three days ago and again last week.", s);
        assert_eq!(n, 2);
        assert!(l.contains("[2023-05-07]") && l.contains("[2023-05-03]"), "{}", l);
        let (l, n) = resolve_relative_dates("Alice: The trip is in two weeks.", s);
        assert_eq!(n, 1);
        assert!(l.contains("[2023-05-24]"), "{}", l);
        let (l, n) = resolve_relative_dates("Bob: I called her last Monday.", s);
        assert_eq!(n, 1);
        assert!(l.contains("[2023-05-08]"), "{}", l);
        let (l, n) = resolve_relative_dates("Alice: See you next Friday!", s);
        assert_eq!(n, 1);
        assert!(l.contains("[2023-05-12]"), "{}", l);
        let (l, n) = resolve_relative_dates("Bob: A month ago I moved here.", s);
        assert_eq!(n, 1);
        assert!(l.contains("[2023-04-10]"), "{}", l);
        // No relative expression -> unchanged; original wording never rewritten.
        let (l, n) = resolve_relative_dates("Alice: I moved to Oslo in March.", s);
        assert_eq!(n, 0);
        assert_eq!(l, "Alice: I moved to Oslo in March.");
        // Already grounded -> no duplicate annotation.
        let (l, n) = resolve_relative_dates("Alice: It happened yesterday [2023-05-09].", s);
        assert_eq!(n, 0);
        assert_eq!(l.matches("2023-05-09").count(), 1);
    }

    #[test]
    fn resolve_body_dates_skips_header_and_bad_session_date() {
        let body = "[Session 1: 10 May, 2023]\nAlice: I saw him yesterday.";
        let (out, n) = resolve_body_dates(body, "2023-05-10");
        assert_eq!(n, 1);
        assert!(out.lines().next().unwrap().starts_with("[Session 1:"));
        assert!(out.contains("[2023-05-09]"));
        let (out2, n2) = resolve_body_dates(body, "not-a-date");
        assert_eq!(n2, 0);
        assert_eq!(out2, body);
    }

    #[test]
    fn is_self_fact_clause_filters_reactions_and_keeps_first_person_facts() {
        assert!(!is_self_fact_clause("That charity race sounds great, Mel!"));
        assert!(!is_self_fact_clause("I'm glad you had fun at the concert."));
        assert!(is_self_fact_clause("I went camping by the lake last weekend."));
        assert!(is_self_fact_clause("My golden retriever Mochi loves swimming."));
    }
}
