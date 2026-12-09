use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::frontmatter::{fm_get_str, Frontmatter};

const EN_STOPWORDS_ARR: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "if", "nor", "so", "yet",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "done",
    "will", "would", "could", "should", "may", "might", "can", "must",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "about",
    "into", "through", "during", "above", "below", "between", "out", "off",
    "over", "under", "again", "further", "then", "once", "here", "there",
    "where", "why", "how", "what", "which", "who", "whom", "whose", "when",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "not", "only", "own", "same", "than", "too", "very",
    "just", "that", "this", "these", "those", "because", "as", "until",
    "while", "i", "me", "my", "mine", "myself", "you", "your", "yours",
    "he", "him", "his", "she", "her", "hers", "it", "its", "we", "us",
    "our", "they", "them", "their", "also", "really", "much", "many",
    "like", "get", "got", "go", "went", "going", "said", "say", "says",
    "told", "tell", "asked", "ask", "think", "know", "want", "make",
    "made", "see", "saw", "one", "two", "still", "even", "ever", "never",
    "already", "always", "often", "usually", "well", "back", "now",
    "before", "after", "since",
];

const JP_STOP_BIGRAMS_ARR: &[&str] = &[
    "です", "ます", "して", "した", "いる", "ある", "こと", "もの", "ので",
    "から", "けど", "って", "ない", "よう", "ため", "それ", "これ", "あれ",
    "ここ", "そこ", "でも", "また", "その", "この", "あの", "する", "なる",
    "てい", "のか", "のは", "には", "では", "とは", "への", "まで",
    "より", "だけ", "など", "かも", "だし", "のに",
];

pub fn en_stopwords() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| EN_STOPWORDS_ARR.iter().copied().collect())
}

pub fn jp_stop_bigrams() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| JP_STOP_BIGRAMS_ARR.iter().copied().collect())
}

fn month_map(word: &str) -> Option<&'static str> {
    match word {
        "january" | "jan" => Some("01"),
        "february" | "feb" => Some("02"),
        "march" | "mar" => Some("03"),
        "april" | "apr" => Some("04"),
        "may" => Some("05"),
        "june" | "jun" => Some("06"),
        "july" | "jul" => Some("07"),
        "august" | "aug" => Some("08"),
        "september" | "sep" | "sept" => Some("09"),
        "october" | "oct" => Some("10"),
        "november" | "nov" => Some("11"),
        "december" | "dec" => Some("12"),
        _ => None,
    }
}

fn temporal_en_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:when|date|year|month|day|week|ago|since|until|before|after|first|last|earliest|latest|timeline|long|duration|often|recently|yesterday|tomorrow|january|february|march|april|may|june|july|august|september|october|november|december)\b"
        ).unwrap()
    })
}

fn temporal_jp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:いつ|何年|何月|何日|以前|以降|最初|最後|どれくらい|期間|昨日|先週|先月|去年)").unwrap()
    })
}

fn cjk_run_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\u{3040}-\u{309f}\u{30a0}-\u{30ff}\u{4e00}-\u{9fff}\u{ac00}-\u{d7af}]+").unwrap())
}

fn kanji_kata_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\u{30a0}-\u{30ff}ー]{2,}|[\u{4e00}-\u{9fff}]{2,}").unwrap())
}

fn latin_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9_]+").unwrap())
}

fn cap_entity_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b").unwrap())
}

fn iso_date_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d{4})-(\d{2})(?:-(\d{2}))?\b").unwrap())
}

fn year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b((?:19|20)\d{2})\b").unwrap())
}

fn jp_month_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d{1,2})月").unwrap())
}

pub fn user_turn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^\s*(?:user|ユーザー|ユーザ|人間)\s*[:：]").unwrap())
}

pub fn assistant_turn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^\s*(?:assistant|アシスタント|AI|モデル)\s*[:：]").unwrap())
}

fn new_advice_request_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:(?:can|could|would)\s+you\s+(?:recommend|suggest|give\s+me|help\s+me|share|find)|do\s+you\s+(?:have\s+any|think))\b"
        ).unwrap()
    })
}

fn past_assistant_recall_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:remind\s+me|previous\s+(?:chat|conversation|discussion)|last\s+time|we\s+(?:talked|discussed)|you\s+(?:recommended|suggested|mentioned|told|provided|listed|gave|said))\b"
        ).unwrap()
    })
}

fn ja_past_assistant_recall_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:前回(?:の会話|話した|教えて|おすすめ|提案|挙げた|言った)|前に(?:教えて|おすすめ|提案|挙げた|言った)|さっき(?:教えて|言った)|思い出させて|何を(?:おすすめ|提案|紹介)した)"
        ).unwrap()
    })
}

fn ja_new_advice_request_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:(?:おすすめ|お勧め|オススメ|提案|紹介|アドバイス)(?:して|教えて|ある|ない|できる|ください)|どう思う|どれがいい)").unwrap()
    })
}

fn ja_first_person_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:私|わたし|僕|ぼく|俺|おれ|自分|うち)(?:の|は|が|も|って|を|に)").unwrap())
}

fn ja_second_person_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:あなた|君|きみ|お前|そちら)(?:の|は|が|も|って|を|に)").unwrap())
}

fn clause_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:and|if|when|after|before|while|because|both|versus|vs|or)\b|[,;?!]").unwrap())
}

pub fn speaker_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^([A-Z][A-Za-z0-9_-]{1,24}|[\u{3040}-\u{30ff}\u{3400}-\u{9fff}]{1,12})[:：]\s*(.+)$").unwrap())
}

fn first_person_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:i|i'm|i've|i'd|i'll|my|me|myself)\b").unwrap())
}

fn second_person_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:you|you're|you've|your|yourself)\b").unwrap())
}

fn sent_split_extract_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[.!?\n]+").unwrap())
}

pub fn normalize(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let mut out = String::with_capacity(nfkc.len());
    for ch in nfkc.chars() {
        match ch {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            'İ' => out.push_str("i\u{0307}"),
            'ŉ' => out.push_str("\u{02bc}n"),
            'ǰ' => out.push_str("j\u{030c}"),
            'ﬀ' => out.push_str("ff"),
            'ﬁ' => out.push_str("fi"),
            'ﬂ' => out.push_str("fl"),
            'ﬃ' => out.push_str("ffi"),
            'ﬄ' => out.push_str("ffl"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            _ => {
                for lc in ch.to_lowercase() {
                    if lc == 'ß' {
                        out.push_str("ss");
                    } else if lc == 'ς' {
                        out.push('σ');
                    } else {
                        out.push(lc);
                    }
                }
            }
        }
    }
    out
}

pub fn stem_en(word: &str) -> String {
    let bytes = word.as_bytes();
    let len = bytes.len();
    if len <= 3 || bytes.iter().all(|b| b.is_ascii_digit()) {
        return word.to_string();
    }
    if word.ends_with("ies") && len > 4 {
        return format!("{}y", &word[..len - 3]);
    }
    if word.ends_with("ing") && len > 5 {
        let mut base = &word[..len - 3];
        let bb = base.as_bytes();
        if bb.len() >= 2 && bb[bb.len() - 1] == bb[bb.len() - 2]
            && !matches!(bb[bb.len() - 1], b'l' | b's' | b'z')
        {
            base = &base[..base.len() - 1];
        }
        return base.to_string();
    }
    if word.ends_with("ed") && len > 4 {
        let mut base = &word[..len - 2];
        let bb = base.as_bytes();
        if bb.len() >= 2 && bb[bb.len() - 1] == bb[bb.len() - 2]
            && !matches!(bb[bb.len() - 1], b'l' | b's' | b'z')
        {
            base = &base[..base.len() - 1];
        }
        return base.to_string();
    }
    if word.ends_with("es") && len > 4 && matches!(bytes[len - 3], b's' | b'x' | b'z' | b'h' | b'o') {
        return word[..len - 2].to_string();
    }
    if word.ends_with('s') && !word.ends_with("ss") && len > 3 {
        return word[..len - 1].to_string();
    }
    if word.ends_with("ly") && len > 5 {
        return word[..len - 2].to_string();
    }
    word.to_string()
}

/// Negation words that the standard tokenizer drops as stopwords. They are
/// semantically load-bearing (an affirmative and a negated statement are
/// different evidence), so the dedup tokenizer keeps them, emitted with a
/// `neg:` marker. `stem_en` is the identity on every word in this list.
pub const NEGATION_WORDS: &[&str] = &["no", "not", "never", "nor", "cannot"];

pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_impl(text, false)
}

/// Tokenizer variant for duplicate-evidence decisions: identical to
/// `tokenize`, except single-digit numbers and negation words survive.
/// Dropping them made "$4" vs "$8" (and a negated vs affirmative pair)
/// indistinguishable to the dedup containment rules, which then silently
/// suppressed one of two distinct evidence lines.
pub fn tokenize_dedup(text: &str) -> Vec<String> {
    tokenize_impl(text, true)
}

fn tokenize_impl(text: &str, keep_critical: bool) -> Vec<String> {
    let norm = normalize(text);
    let mut tokens = Vec::new();
    let en_sw = en_stopwords();
    let jp_sw = jp_stop_bigrams();

    for m in latin_word_re().find_iter(&norm) {
        let w = m.as_str();
        if keep_critical
            && (!w.is_empty() && w.bytes().all(|b| b.is_ascii_digit())
                || NEGATION_WORDS.contains(&w))
        {
            if NEGATION_WORDS.contains(&w) {
                // Mark negations on the RAW word: the stemmer maps
                // unrelated words onto negation stems ("noted" -> "not"),
                // so a post-stem check cannot tell them apart.
                tokens.push(format!("neg:{}", stem_en(w)));
            } else {
                tokens.push(stem_en(w));
            }
            continue;
        }
        if w.len() < 2 || en_sw.contains(w) {
            continue;
        }
        tokens.push(stem_en(w));
    }

    for m in cjk_run_re().find_iter(&norm) {
        let run = m.as_str();
        let chars: Vec<char> = run.chars().collect();
        if chars.len() == 1 {
            let ch = chars[0];
            if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
                tokens.push(run.to_string());
            }
            continue;
        }
        for i in 0..chars.len() - 1 {
            let mut bg = String::with_capacity(6);
            bg.push(chars[i]);
            bg.push(chars[i + 1]);
            if !jp_sw.contains(bg.as_str()) {
                tokens.push(bg);
            }
        }
        for cm in kanji_kata_re().find_iter(run) {
            let chunk = cm.as_str();
            if chunk.chars().count() >= 3 {
                tokens.push(chunk.to_string());
            }
        }
    }
    tokens
}

pub fn extract_entities(raw_text: &str) -> HashSet<String> {
    let mut entities = HashSet::new();
    if raw_text.is_empty() {
        return entities;
    }
    let en_sw = en_stopwords();
    let jp_sw = jp_stop_bigrams();

    for sent in sent_split_extract_re().split(raw_text) {
        let sent = sent.trim();
        if sent.is_empty() {
            continue;
        }
        for m in cap_entity_re().find_iter(sent) {
            let phrase = m.as_str();
            let low = phrase.to_lowercase();
            if en_sw.contains(low.as_str()) {
                continue;
            }
            if m.start() == 0 && !phrase.contains(' ') {
                continue;
            }
            entities.insert(low.clone());
            for part in low.split_whitespace() {
                if !en_sw.contains(part) && part.len() >= 3 {
                    entities.insert(stem_en(part));
                }
            }
        }
    }

    let norm = normalize(raw_text);
    for m in kanji_kata_re().find_iter(&norm) {
        let chunk = m.as_str();
        if !jp_sw.contains(chunk) {
            entities.insert(chunk.to_string());
        }
    }
    entities
}

#[derive(Debug, Clone, Default)]
pub struct TemporalSignals {
    pub is_temporal: bool,
    pub years: HashSet<String>,
    pub months: HashSet<String>,
    pub iso_dates: HashSet<String>,
}

pub fn extract_temporal_signals(text: &str) -> TemporalSignals {
    let mut is_temporal = temporal_en_re().is_match(text) || temporal_jp_re().is_match(text);
    let mut years: HashSet<String> = year_re()
        .captures_iter(text)
        .map(|c| c[1].to_string())
        .collect();
    let mut months = HashSet::new();
    let mut iso_dates = HashSet::new();

    for caps in iso_date_re().captures_iter(text) {
        let y = &caps[1];
        let m = &caps[2];
        years.insert(y.to_string());
        months.insert(format!("{}-{}", y, m));
        if let Some(d) = caps.get(3) {
            iso_dates.insert(format!("{}-{}-{}", y, m, d.as_str()));
        }
    }

    let low = normalize(text);
    for m in latin_word_re().find_iter(&low) {
        if let Some(mm) = month_map(m.as_str()) {
            months.insert(mm.to_string());
        }
    }
    for caps in jp_month_re().captures_iter(&low) {
        if let Ok(m_int) = caps[1].parse::<u32>() {
            if (1..=12).contains(&m_int) {
                months.insert(format!("{:02}", m_int));
            }
        }
    }

    if !years.is_empty() || !months.is_empty() || !iso_dates.is_empty() {
        is_temporal = true;
    }
    TemporalSignals {
        is_temporal,
        years,
        months,
        iso_dates,
    }
}

pub fn temporal_match_boost(entry: &Frontmatter, body: &str, signals: &TemporalSignals) -> f64 {
    if !signals.is_temporal {
        return 0.0;
    }
    let evd = fm_get_str(entry, "event_date");
    let mut boost = 0.0;
    if !evd.is_empty() {
        boost += 0.6;
        for d in &signals.iso_dates {
            if evd == d {
                boost += 3.0;
            }
        }
        for m in &signals.months {
            if m.len() == 7 && evd.starts_with(m.as_str()) {
                boost += 2.0;
            } else if m.len() == 2 && evd.get(5..7) == Some(m.as_str()) {
                boost += 1.2;
            }
        }
        for y in &signals.years {
            if evd.starts_with(y.as_str()) {
                boost += 1.5;
            }
        }
    } else {
        let body_low = normalize(body);
        for y in &signals.years {
            if body_low.contains(y.as_str()) {
                boost += 1.0;
            }
        }
        for d in &signals.iso_dates {
            if body_low.contains(d.as_str()) {
                boost += 2.0;
            }
        }
    }
    boost
}

pub fn bm25_scores(
    query_tokens: &[String],
    doc_tokens_map: &HashMap<String, Vec<String>>,
    k1: f64,
    b: f64,
) -> HashMap<String, f64> {
    if query_tokens.is_empty() || doc_tokens_map.is_empty() {
        return HashMap::new();
    }
    let n_docs = doc_tokens_map.len();
    let total_len: usize = doc_tokens_map.values().map(|v| v.len()).sum();
    let avgdl = (total_len as f64) / (n_docs.max(1) as f64);
    if avgdl <= 0.0 {
        return HashMap::new();
    }

    let mut df: HashMap<&str, usize> = HashMap::new();
    let mut tf_maps: HashMap<&str, HashMap<&str, usize>> = HashMap::with_capacity(n_docs);
    for (doc_id, toks) in doc_tokens_map {
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in toks {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        for &t in tf.keys() {
            *df.entry(t).or_insert(0) += 1;
        }
        tf_maps.insert(doc_id.as_str(), tf);
    }

    let mut q_tf: HashMap<&str, usize> = HashMap::new();
    for qt in query_tokens {
        *q_tf.entry(qt.as_str()).or_insert(0) += 1;
    }

    let mut scores = HashMap::new();
    for (doc_id, tf) in tf_maps {
        let dl = doc_tokens_map[doc_id].len() as f64;
        let denom_base = k1 * (1.0 - b + b * (dl / avgdl));
        let mut score = 0.0;
        for (&qt, &q_cnt) in &q_tf {
            let f = match tf.get(qt) {
                Some(&v) if v > 0 => v as f64,
                _ => continue,
            };
            let d_freq = *df.get(qt).unwrap_or(&0) as f64;
            let idf = (((n_docs as f64) - d_freq + 0.5) / (d_freq + 0.5) + 1.0).ln();
            let tf_norm = (f * (k1 + 1.0)) / (f + denom_base);
            score += idf * tf_norm * (1.0 + 0.2 * ((q_cnt as f64) - 1.0));
        }
        if score > 0.0 {
            scores.insert(doc_id.to_string(), score);
        }
    }
    scores
}

pub fn dialogue_role_target(query: &str) -> Option<&'static str> {
    if query.is_empty() {
        return None;
    }
    if past_assistant_recall_re().is_match(query) || ja_past_assistant_recall_re().is_match(query) {
        return Some("assistant");
    }
    if new_advice_request_re().is_match(query) || ja_new_advice_request_re().is_match(query) {
        return Some("user");
    }
    if second_person_re().is_match(query) || ja_second_person_re().is_match(query) {
        return Some("assistant");
    }
    if first_person_re().is_match(query) || ja_first_person_re().is_match(query) {
        return Some("user");
    }
    None
}

/// Exact equivalent of Python's `re.compile(r"(?:(?<=[.!?])\s+|(?<=[。！？])\s*)").split(rest)`
/// filtered for non-empty trimmed segments.
pub fn split_sentences(rest: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = rest.char_indices().collect();
    let n = chars.len();
    let mut start_byte = 0usize;
    let mut i = 0usize;
    while i < n {
        let (bidx, ch) = chars[i];
        let end_of_ch = bidx + ch.len_utf8();
        if matches!(ch, '.' | '!' | '?') {
            let mut j = i + 1;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            if j > i + 1 {
                let seg = rest[start_byte..end_of_ch].trim();
                if !seg.is_empty() {
                    out.push(seg.to_string());
                }
                start_byte = if j < n { chars[j].0 } else { rest.len() };
                i = j;
                continue;
            }
        } else if matches!(ch, '。' | '！' | '？') {
            let mut j = i + 1;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            let seg = rest[start_byte..end_of_ch].trim();
            if !seg.is_empty() {
                out.push(seg.to_string());
            }
            start_byte = if j < n { chars[j].0 } else { rest.len() };
            i = j;
            continue;
        }
        i += 1;
    }
    if start_byte < rest.len() {
        let seg = rest[start_byte..].trim();
        if !seg.is_empty() {
            out.push(seg.to_string());
        }
    }
    out
}

pub fn trim_ultra_long_line(
    line: &str,
    max_tokens: usize,
    query_tokens: Option<&HashSet<String>>,
    idf: Option<&HashMap<String, f64>>,
) -> String {
    if max_tokens == 0 || estimate_tokens(line) <= max_tokens {
        return line.to_string();
    }
    let mut prefix = String::new();
    let mut rest = line;
    if let Some(caps) = speaker_line_re().captures(line) {
        let sp = &caps[1];
        let sp_chars = sp.chars().count();
        let head: String = line.chars().take(sp_chars + 2).collect();
        let sep = if head.contains('：') { "：" } else { ": " };
        prefix = format!("{}{}", sp, sep);
        rest = caps.get(2).map(|m| m.as_str()).unwrap_or("");
    }
    let sents = split_sentences(rest);
    if sents.len() <= 1 {
        let rest_chars: Vec<char> = rest.chars().collect();
        let cjk_cnt = rest_chars
            .iter()
            .filter(|&&ch| ('\u{3000}'..='\u{9fff}').contains(&ch) || ('\u{ac00}'..='\u{d7af}').contains(&ch))
            .count();
        let cjk_ratio = (cjk_cnt as f64) / (rest_chars.len().max(1) as f64);
        let chars_per_tok = 1.0 + 3.0 * (1.0 - cjk_ratio);
        let ptok = estimate_tokens(&prefix);
        let rem_toks = max_tokens.saturating_sub(ptok).max(20);
        let char_cap = ((rem_toks as f64) * chars_per_tok) as usize;
        let char_cap = char_cap.max(40);
        let sliced: String = rest_chars.into_iter().take(char_cap).collect();
        return format!("{}{}...", prefix, sliced.trim_end());
    }

    let mut scored: Vec<(f64, isize, usize)> = Vec::with_capacity(sents.len());
    for (idx, s) in sents.iter().enumerate() {
        let overlap = if let Some(q_set) = query_tokens {
            if !q_set.is_empty() {
                let s_toks: HashSet<String> = tokenize(s).into_iter().collect();
                if let Some(idf_map) = idf {
                    q_set.intersection(&s_toks).map(|t| *idf_map.get(t).unwrap_or(&1.0)).sum()
                } else {
                    q_set.intersection(&s_toks).count() as f64
                }
            } else {
                0.0
            }
        } else {
            0.0
        };
        scored.push((overlap, -(idx as isize), idx));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    let best_i = scored[0].2;
    let mut chosen: BTreeSet<usize> = BTreeSet::new();
    chosen.insert(best_i);
    let mut used = estimate_tokens(&format!("{}{}", prefix, sents[best_i]));
    for delta in 1..sents.len() {
        let cands = [best_i.checked_sub(delta), Some(best_i + delta)];
        for cand_opt in cands {
            if let Some(cand) = cand_opt {
                if cand < sents.len() && !chosen.contains(&cand) {
                    let t = estimate_tokens(&sents[cand]);
                    if used + t <= max_tokens {
                        chosen.insert(cand);
                        used += t;
                    }
                }
            }
        }
    }
    let ordered: Vec<&str> = chosen.iter().map(|&i| sents[i].as_str()).collect();
    let mut parts = String::new();
    for (i, s) in ordered.iter().enumerate() {
        if i > 0 {
            let prev = ordered[i - 1];
            if !(prev.ends_with('。') || prev.ends_with('！') || prev.ends_with('？')) {
                parts.push(' ');
            }
        }
        parts.push_str(s);
    }
    format!("{}{}", prefix, parts)
}

pub fn split_passages_with_spans(
    text: &str,
    window: usize,
    stride: usize,
    max_chars: usize,
) -> Vec<(usize, usize, String)> {
    let lines: Vec<&str> = text
        .lines()
        .map(|ln| ln.trim())
        .filter(|ln| !ln.is_empty())
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let total_chars: usize = lines.iter().map(|ln| ln.chars().count()).sum();
    if lines.len() <= window && (max_chars == 0 || total_chars <= max_chars) {
        return vec![(0, lines.len(), lines.join("\n"))];
    }
    let mut passages = Vec::new();
    let mut i = 0usize;
    let n = lines.len();
    while i < n {
        let mut end = i + 1;
        let mut chars = lines[i].chars().count();
        let lim = n.min(i + window);
        while end < lim {
            let nxt = lines[end].chars().count() + 1;
            if max_chars > 0 && chars + nxt > max_chars {
                break;
            }
            chars += nxt;
            end += 1;
        }
        let chunk = lines[i..end].join("\n");
        if !chunk.is_empty() {
            passages.push((i, end, chunk));
        }
        if end >= n {
            break;
        }
        let step = stride.min((end - i).max(1));
        i += step;
    }
    passages
}

pub fn split_passages(text: &str, window: usize, stride: usize, max_chars: usize) -> Vec<String> {
    split_passages_with_spans(text, window, stride, max_chars)
        .into_iter()
        .map(|(_, _, c)| c)
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn pack_focused_passages(
    body: &str,
    passage_scores_by_idx: &HashMap<usize, f64>,
    max_passages: usize,
    min_lines_to_pack: usize,
    window: usize,
    stride: usize,
    max_entry_tokens: usize,
    query_tokens: Option<&HashSet<String>>,
    idf: Option<&HashMap<String, f64>>,
    preserve_long_turn: bool,
    compact_assistant: bool,
) -> String {
    let lines: Vec<&str> = body
        .lines()
        .map(|ln| ln.trim())
        .filter(|ln| !ln.is_empty())
        .collect();
    let too_many_lines = lines.len() > min_lines_to_pack;
    let too_many_tokens = max_entry_tokens > 0 && estimate_tokens(body) > max_entry_tokens;
    if (!too_many_lines && !too_many_tokens) || passage_scores_by_idx.is_empty() {
        return body.to_string();
    }
    let spans = split_passages_with_spans(body, window, stride, 900);
    if spans.is_empty() {
        return body.to_string();
    }

    let avg_span_lines = (spans.iter().map(|(st, en, _)| en - st).sum::<usize>() as f64) / (spans.len() as f64);
    let single_line_spans = avg_span_lines < 2.0;

    let ranked_idxs: Vec<usize> = if max_entry_tokens > 0 && single_line_spans && compact_assistant {
        let mut user_idxs: Vec<usize> = passage_scores_by_idx
            .iter()
            .filter(|(&idx, &sc)| idx < spans.len() && sc > 0.0 && user_turn_re().is_match(lines[spans[idx].0]))
            .map(|(&idx, _)| idx)
            .collect();
        user_idxs.sort_by(|&a, &b| {
            passage_scores_by_idx[&b]
                .partial_cmp(&passage_scores_by_idx[&a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut asst_idxs: Vec<usize> = passage_scores_by_idx
            .iter()
            .filter(|(&idx, &sc)| idx < spans.len() && sc > 0.0 && !user_turn_re().is_match(lines[spans[idx].0]))
            .map(|(&idx, _)| idx)
            .collect();
        asst_idxs.sort_by(|&a, &b| {
            passage_scores_by_idx[&b]
                .partial_cmp(&passage_scores_by_idx[&a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        if !user_idxs.is_empty() {
            let mut r: Vec<usize> = user_idxs.iter().copied().take(max_passages.max(1)).collect();
            if user_idxs.len() <= 1 && !asst_idxs.is_empty() {
                r.push(asst_idxs[0]);
            }
            r
        } else {
            asst_idxs.into_iter().take(max_passages.max(1)).collect()
        }
    } else {
        let pool_limit = if max_entry_tokens > 0 && single_line_spans {
            (max_passages + 2).max(6)
        } else {
            max_passages.max(1)
        };
        let mut r: Vec<usize> = passage_scores_by_idx
            .iter()
            .filter(|(&idx, &sc)| idx < spans.len() && sc > 0.0)
            .map(|(&idx, _)| idx)
            .collect();
        r.sort_by(|&a, &b| {
            passage_scores_by_idx[&b]
                .partial_cmp(&passage_scores_by_idx[&a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        r.truncate(pool_limit);
        r
    };

    if ranked_idxs.is_empty() {
        return body.to_string();
    }

    let mut chosen_idxs: Vec<usize> = Vec::new();
    let mut acc_lines: BTreeSet<usize> = BTreeSet::new();
    let mut line_caps: Vec<usize> = Vec::new();

    if max_entry_tokens > 0 {
        let per_line_cap = if spans.len() <= 1 {
            max_entry_tokens.max(80)
        } else if preserve_long_turn {
            max_entry_tokens.saturating_sub(60).min(1000).max(80)
        } else {
            (max_entry_tokens / 2).max(80)
        };
        let asst_cap = if compact_assistant { per_line_cap.min(160) } else { per_line_cap };
        line_caps = lines
            .iter()
            .map(|ln| if assistant_turn_re().is_match(ln) { asst_cap } else { per_line_cap })
            .collect();
        let line_cost: Vec<usize> = lines
            .iter()
            .enumerate()
            .map(|(li, ln)| estimate_tokens(ln).min(line_caps[li]))
            .collect();
        for (rank_pos, &idx) in ranked_idxs.iter().enumerate() {
            let (st, en, _) = &spans[idx];
            let span_toks: usize = (*st..*en).map(|li| line_cost[li]).sum();
            if rank_pos >= max_passages && span_toks > 120 {
                continue;
            }
            let mut cand_lines = acc_lines.clone();
            for li in *st..*en {
                cand_lines.insert(li);
            }
            let cand_toks: usize = cand_lines.iter().map(|&li| line_cost[li]).sum();
            if !chosen_idxs.is_empty() && cand_toks > max_entry_tokens {
                continue;
            }
            chosen_idxs.push(idx);
            acc_lines = cand_lines;
        }
        if single_line_spans {
            let mut used_toks: usize = acc_lines.iter().map(|&li| line_cost[li]).sum();
            for &idx in &chosen_idxs {
                let (st, _, _) = spans[idx];
                if st > 0 {
                    let prev_li = st - 1;
                    if !acc_lines.contains(&prev_li)
                        && assistant_turn_re().is_match(lines[st])
                        && user_turn_re().is_match(lines[prev_li])
                    {
                        let c = line_cost[prev_li];
                        if used_toks + c <= max_entry_tokens {
                            acc_lines.insert(prev_li);
                            used_toks += c;
                        }
                    }
                }
            }
        }
    } else {
        for &idx in ranked_idxs.iter().take(max_passages.max(1)) {
            let (st, en, _) = spans[idx];
            chosen_idxs.push(idx);
            for li in st..en {
                acc_lines.insert(li);
            }
        }
    }

    let sorted_lines: Vec<usize> = acc_lines.into_iter().collect();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    let mut cur_st = sorted_lines[0];
    let mut cur_en = cur_st + 1;
    for &li in &sorted_lines[1..] {
        if li <= cur_en + 1 {
            cur_en = li + 1;
        } else {
            merged.push((cur_st, cur_en));
            cur_st = li;
            cur_en = li + 1;
        }
    }
    merged.push((cur_st, cur_en));

    let parts: Vec<String> = if max_entry_tokens > 0 {
        merged
            .into_iter()
            .map(|(st, en)| {
                (st..en)
                    .map(|li| trim_ultra_long_line(lines[li], line_caps[li], query_tokens, idf))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .collect()
    } else {
        merged
            .into_iter()
            .map(|(st, en)| lines[st..en].join("\n"))
            .collect()
    };
    parts.join("\n...\n")
}

fn char_trigrams(word: &str) -> HashSet<String> {
    let padded = format!("^{}$", word);
    let bytes = padded.as_bytes();
    let n = bytes.len().saturating_sub(2).max(1);
    (0..n).map(|i| padded[i..(i + 3).min(bytes.len())].to_string()).collect()
}

fn bounded_edit_distance(a: &str, b: &str, max_dist: usize) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len().abs_diff(bb.len()) > max_dist {
        return max_dist + 1;
    }
    if ab == bb {
        return 0;
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    for (i, &ca) in ab.iter().enumerate() {
        let mut curr = vec![0usize; bb.len() + 1];
        curr[0] = i + 1;
        let mut row_min = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            let val = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            curr[j + 1] = val;
            if val < row_min {
                row_min = val;
            }
        }
        if row_min > max_dist {
            return max_dist + 1;
        }
        prev = curr;
    }
    *prev.last().unwrap()
}

pub fn fuzzy_recover_tokens(
    query_tokens: &[String],
    vocab: &HashSet<String>,
    max_edit: usize,
    min_sim: f64,
) -> HashMap<String, String> {
    if query_tokens.is_empty() || vocab.is_empty() {
        return HashMap::new();
    }
    let mut recovered = HashMap::new();
    let mut ascii_vocab: Option<Vec<&String>> = None;
    let unique_q: BTreeSet<&String> = query_tokens.iter().collect();

    for qt in unique_q {
        if vocab.contains(qt) || qt.len() < 4 || !qt.bytes().all(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        let av = ascii_vocab.get_or_insert_with(|| {
            let mut v: Vec<&String> = vocab
                .iter()
                .filter(|w| w.len() >= 4 && w.bytes().all(|b| b.is_ascii_alphabetic()))
                .collect();
            v.sort();
            v
        });
        let q_tri = char_trigrams(qt);
        let q_bytes = qt.as_bytes();
        let mut best_v: Option<&String> = None;
        let mut best_score = 0.0;
        for &v in av.iter() {
            if v.len().abs_diff(qt.len()) > max_edit {
                continue;
            }
            let v_bytes = v.as_bytes();
            if v_bytes[0] != q_bytes[0] && v_bytes[v_bytes.len() - 1] != q_bytes[q_bytes.len() - 1] {
                continue;
            }
            let v_tri = char_trigrams(v);
            let inter = q_tri.intersection(&v_tri).count();
            if inter == 0 {
                continue;
            }
            let union = q_tri.union(&v_tri).count().max(1);
            let sim = (inter as f64) / (union as f64);
            if sim < min_sim {
                continue;
            }
            let dist = bounded_edit_distance(qt, v, max_edit);
            if dist <= max_edit {
                let score = sim - 0.1 * (dist as f64);
                if score > best_score {
                    best_score = score;
                    best_v = Some(v);
                }
            }
        }
        if let Some(bv) = best_v {
            recovered.insert(qt.clone(), bv.clone());
        }
    }
    recovered
}

pub fn split_query_clauses(raw_query: &str) -> Vec<Vec<String>> {
    if raw_query.is_empty() {
        return Vec::new();
    }
    let parts: Vec<&str> = clause_split_re()
        .split(raw_query)
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 2 {
        return Vec::new();
    }
    let mut clauses = Vec::new();
    for p in parts {
        let toks = tokenize(p);
        if !toks.is_empty() {
            clauses.push(toks);
        }
    }
    if clauses.len() >= 2 { clauses } else { Vec::new() }
}

pub fn speaker_alignment_score(
    passage_text: &str,
    query_entities: &HashSet<String>,
    content_tokens: &HashSet<String>,
) -> f64 {
    if passage_text.is_empty() || query_entities.is_empty() {
        return 0.0;
    }
    let mut score = 0.0;
    let mut matched_speaker = false;
    for line in passage_text.lines() {
        let trimmed = line.trim();
        let caps = match speaker_line_re().captures(trimmed) {
            Some(c) => c,
            None => continue,
        };
        let speaker = caps[1].to_lowercase();
        let utt = &caps[2];
        let utt_toks: HashSet<String> = tokenize(utt).into_iter().collect();
        let content_overlap = if !content_tokens.is_empty() {
            content_tokens.intersection(&utt_toks).count()
        } else {
            0
        };
        if query_entities.contains(&speaker) {
            matched_speaker = true;
            let has_1p = first_person_re().is_match(utt) || ja_first_person_re().is_match(utt);
            if has_1p && content_overlap >= 1 {
                score += 1.0 + 0.35 * (content_overlap.min(3) as f64);
            } else if has_1p {
                score += 0.25;
            } else if content_overlap >= 1 {
                score += 0.45;
            }
        } else if content_overlap >= 1
            && (second_person_re().is_match(utt) || ja_second_person_re().is_match(utt))
        {
            score += 0.30;
        }
    }
    if matched_speaker || score > 0.0 { score } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
pub fn bipartite_ppr_scores(
    seed_passage_scores: &HashMap<(String, usize), f64>,
    passage_tokens: &HashMap<(String, usize), Vec<String>>,
    passage_owner: &HashMap<(String, usize), String>,
    doc_df: &HashMap<String, usize>,
    n_docs: usize,
    query_set: &HashSet<String>,
    max_seeds: usize,
    max_bridge_terms: usize,
) -> (HashMap<String, f64>, HashMap<(String, usize), f64>) {
    if seed_passage_scores.is_empty() || passage_tokens.is_empty() {
        return (HashMap::new(), HashMap::new());
    }
    let mut seeds: Vec<(&(String, usize), f64)> =
        seed_passage_scores.iter().map(|(k, &v)| (k, v)).collect();
    seeds.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(b.0))
    });
    seeds.truncate(max_seeds);
    let total_seed: f64 = seeds.iter().map(|(_, sc)| sc.max(0.0)).sum();
    if total_seed <= 0.0 {
        return (HashMap::new(), HashMap::new());
    }

    let max_df = ((n_docs as f64) * 0.30) as usize;
    let max_df = max_df.max(2);
    let mut term_mass: BTreeMap<String, f64> = BTreeMap::new();
    for (pid, sc) in seeds {
        let w = sc / total_seed;
        if let Some(ptoks) = passage_tokens.get(pid) {
            let uniq: HashSet<&String> = ptoks.iter().collect();
            for tok in uniq {
                if query_set.contains(tok) {
                    continue;
                }
                let d_freq = *doc_df.get(tok).unwrap_or(&1);
                if d_freq > max_df {
                    continue;
                }
                let idf = (((n_docs as f64) - (d_freq as f64) + 0.5) / ((d_freq as f64) + 0.5) + 1.0).ln();
                *term_mass.entry(tok.clone()).or_insert(0.0) += w * idf;
            }
        }
    }
    if term_mass.is_empty() {
        return (HashMap::new(), HashMap::new());
    }
    let mut top_terms: Vec<(String, f64)> = term_mass.into_iter().collect();
    top_terms.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    top_terms.truncate(max_bridge_terms);
    let t_total: f64 = top_terms.iter().map(|(_, v)| *v).sum();
    if t_total <= 0.0 {
        return (HashMap::new(), HashMap::new());
    }
    let bridge: HashMap<String, f64> = top_terms
        .into_iter()
        .map(|(t, v)| (t, v / t_total))
        .collect();

    let mut entry_scores: HashMap<String, f64> = HashMap::new();
    let mut passage_ppr: HashMap<(String, usize), f64> = HashMap::new();
    for (pid, ptoks) in passage_tokens {
        if ptoks.is_empty() {
            continue;
        }
        let p_set: HashSet<&String> = ptoks.iter().collect();
        let mut raw = 0.0;
        let mut hit = false;
        for (bt, &bw) in &bridge {
            if p_set.contains(bt) {
                hit = true;
                let df = *doc_df.get(bt).unwrap_or(&1) as f64;
                let idf = (((n_docs as f64) - df + 0.5) / (df + 0.5) + 1.0).ln();
                raw += bw * idf;
            }
        }
        if !hit {
            continue;
        }
        let val = raw / (ptoks.len() as f64).max(4.0).sqrt();
        passage_ppr.insert(pid.clone(), val);
        if let Some(eid) = passage_owner.get(pid) {
            let cur = entry_scores.entry(eid.clone()).or_insert(0.0);
            if val > *cur {
                *cur = val;
            }
        }
    }
    (entry_scores, passage_ppr)
}

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut cjk = 0usize;
    let mut total = 0usize;
    for ch in text.chars() {
        total += 1;
        if ('\u{3000}'..='\u{9fff}').contains(&ch) || ('\u{ac00}'..='\u{d7af}').contains(&ch) {
            cjk += 1;
        }
    }
    let other = total - cjk;
    (cjk + (other + 3) / 4).max(1)
}

/// Exact o200k_base token count (the tokenizer the 500-token benches are
/// measured with). Used ONLY for budget accounting in the inject packing
/// paths: the heuristic `estimate_tokens` overestimates typical packed
/// bodies by ~13-16% (AvgTok underfill) while underestimating a
/// digit/date-heavy tail by up to ~+20% (MaxTok overshoot), and no scalar
/// correction fixes both ends (Round 2 characterization,
/// neveremem-bench-local/ROUND2-PROGRESS.md). All non-budget semantics
/// (thresholds, scoring, caps) keep using `estimate_tokens`.
pub fn o200k_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    tiktoken_rs::o200k_base_singleton().encode_ordinary(text).len()
}
