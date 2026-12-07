use std::collections::BTreeMap;
use std::sync::OnceLock;
use regex::Regex;

pub const FIELD_ORDER: &[&str] = &[
    "id", "type", "subject", "parent", "for", "depth", "updated",
    "event_date", "decayed", "salience", "status", "pin",
    "ttl_days", "locked", "keywords", "related",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmValue {
    Str(String),
    List(Vec<String>),
    Bool(bool),
}

impl FmValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            FmValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[String]> {
        match self {
            FmValue::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn to_rendered(&self) -> String {
        match self {
            FmValue::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
            FmValue::List(v) => format!("[{}]", v.join(", ")),
            FmValue::Str(s) => s.clone(),
        }
    }

    pub fn to_string_lossy(&self) -> String {
        match self {
            FmValue::Str(s) => s.clone(),
            FmValue::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
            FmValue::List(v) => format!("[{}]", v.join(", ")),
        }
    }
}

pub type Frontmatter = BTreeMap<String, FmValue>;

pub fn fm_get_str<'a>(fm: &'a Frontmatter, key: &str) -> &'a str {
    fm.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

pub fn fm_get_list<'a>(fm: &'a Frontmatter, key: &str) -> &'a [String] {
    fm.get(key).and_then(|v| v.as_list()).unwrap_or(&[])
}

pub fn fm_is_true(fm: &Frontmatter, key: &str) -> bool {
    match fm.get(key) {
        Some(FmValue::Bool(b)) => *b,
        Some(FmValue::Str(s)) => s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn ascii_digit_from_unicode(ch: char) -> Option<char> {
    if ch.is_ascii_digit() {
        Some(ch)
    } else if ('\u{FF10}'..='\u{FF19}').contains(&ch) {
        Some((b'0' + (ch as u32 - 0xFF10) as u8) as char)
    } else {
        None
    }
}

pub fn parse_unicode_int(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut chars = trimmed.chars().peekable();
    let mut buf = String::with_capacity(trimmed.len());
    if let Some(&sign @ ('+' | '-')) = chars.peek() {
        buf.push(sign);
        chars.next();
    }
    let mut has_digit = false;
    for ch in chars {
        let d = ascii_digit_from_unicode(ch)?;
        buf.push(d);
        has_digit = true;
    }
    if !has_digit {
        return None;
    }
    buf.parse::<i64>().ok()
}

pub fn parse_unicode_uint(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut buf = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        buf.push(ascii_digit_from_unicode(ch)?);
    }
    buf.parse::<i64>().ok()
}

pub fn fm_get_int(fm: &Frontmatter, key: &str, default: i64) -> i64 {
    match fm.get(key) {
        Some(FmValue::Str(s)) => parse_unicode_int(s).unwrap_or(default),
        _ => default,
    }
}

fn line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*(.*)$").unwrap())
}

fn strip_quotes(s: &str) -> String {
    s.trim_matches(|c| c == '\'' || c == '"').to_string()
}

pub fn parse_entry(text: &str) -> (Frontmatter, String) {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || lines[0].trim() != "---" {
        return (Frontmatter::new(), text.trim().to_string());
    }
    let mut end_idx: Option<usize> = None;
    for (i, line) in lines.iter().enumerate().skip(1) {
        if line.trim() == "---" {
            end_idx = Some(i);
            break;
        }
    }
    let end_idx = match end_idx {
        Some(i) => i,
        None => return (Frontmatter::new(), text.trim().to_string()),
    };
    let raw_lines = &lines[1..end_idx];
    let body = lines[end_idx + 1..].join("\n");
    let mut fm = Frontmatter::new();
    let re = line_re();
    for &raw_line in raw_lines {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(caps) = re.captures(line) {
            let key = caps[1].to_string();
            let val = caps[2].trim();
            if val.starts_with('[') && val.ends_with(']') {
                let inner = val[1..val.len() - 1].trim();
                let list = if inner.is_empty() {
                    Vec::new()
                } else {
                    inner
                        .split(',')
                        .map(|v| strip_quotes(v.trim()))
                        .filter(|v| !v.is_empty())
                        .collect()
                };
                fm.insert(key, FmValue::List(list));
            } else {
                fm.insert(key, FmValue::Str(strip_quotes(val)));
            }
        }
    }
    (fm, body.trim().to_string())
}

pub fn dump_entry(fm: &Frontmatter, body: &str) -> String {
    let mut keys: Vec<&String> = Vec::new();
    for &k in FIELD_ORDER {
        if let Some((rk, _)) = fm.get_key_value(k) {
            keys.push(rk);
        }
    }
    for k in fm.keys() {
        if !FIELD_ORDER.contains(&k.as_str()) {
            keys.push(k);
        }
    }
    let mut lines: Vec<String> = Vec::with_capacity(keys.len() + 4);
    lines.push("---".to_string());
    for k in keys {
        if let Some(val) = fm.get(k) {
            lines.push(format!("{}: {}", k, val.to_rendered()));
        }
    }
    lines.push("---".to_string());
    lines.push(String::new());
    lines.push(body.trim().to_string());
    format!("{}\n", lines.join("\n"))
}
