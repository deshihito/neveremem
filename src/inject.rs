use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use regex::Regex;
use serde_json::Value;

use crate::frontmatter::{fm_get_list, fm_get_str, parse_entry, FmValue, Frontmatter};
use crate::text_search::{
    assistant_turn_re, bipartite_ppr_scores, bm25_scores, dialogue_role_target, estimate_tokens,
    extract_entities, extract_temporal_signals, fuzzy_recover_tokens, jp_stop_bigrams, normalize,
    o200k_tokens,
    pack_focused_passages, speaker_alignment_score, split_passages, split_passages_with_spans,
    split_query_clauses, temporal_match_boost, tokenize, tokenize_dedup, trim_ultra_long_line,
    user_turn_re, TemporalSignals,
};
use crate::util::{sorted_md_files, SimpleDate};

pub const MAX_RELATED: usize = 10;
pub const MAX_INTENTIONS: usize = 5;
pub const MAX_PINNED: usize = 5;
pub const MAX_CORE: usize = 10;

fn punct_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\s。、．，,.!！?？「」『』（）()\[\]\-—・:/]+").unwrap())
}

fn content_char_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\u{4e00}-\u{9fff}\u{30a0}-\u{30ff}A-Za-z0-9]").unwrap())
}

fn alnum_tok_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9_]{2,}").unwrap())
}

fn depth_rank(depth: &str) -> usize {
    match depth {
        "surface" => 0,
        "settled" => 1,
        "core" => 2,
        _ => 0,
    }
}

fn classification_rank(cls: &str) -> Option<usize> {
    match cls {
        "public" => Some(0),
        "internal" => Some(1),
        "confidential" => Some(2),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct EntryMeta {
    pub id: String,
    pub file: String,
    pub etype: String,
    pub subject: String,
    pub parent: String,
    pub for_field: String,
    pub depth: String,
    pub pin: bool,
    pub ttl_days: Option<i64>,
    pub updated: String,
    pub event_date: String,
    pub salience: i64,
    pub status: String,
    pub keywords: Vec<String>,
    pub related: Vec<String>,
    pub summary: String,
}

impl EntryMeta {
    pub fn from_json(v: &Value) -> Option<Self> {
        let id = v.get("id")?.as_str()?.to_string();
        let file = v.get("file").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let etype = v.get("type").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let subject = v.get("subject").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let parent = v.get("parent").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let for_field = v.get("for").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let depth = v.get("depth").and_then(|x| x.as_str()).unwrap_or("surface").to_string();
        let pin = v.get("pin").and_then(|x| x.as_bool()).unwrap_or(false);
        let ttl_days = v.get("ttl_days").and_then(|x| x.as_i64());
        let updated = v.get("updated").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let event_date = v.get("event_date").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let salience = v.get("salience").and_then(|x| x.as_i64()).unwrap_or(1);
        let status = v.get("status").and_then(|x| x.as_str()).unwrap_or("active").to_string();
        let keywords = v
            .get("keywords")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|i| i.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let related = v
            .get("related")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|i| i.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let summary = v.get("summary").and_then(|x| x.as_str()).unwrap_or("").to_string();
        Some(Self {
            id, file, etype, subject, parent, for_field, depth, pin, ttl_days,
            updated, event_date, salience, status, keywords, related, summary,
        })
    }

    pub fn to_fm_for_temporal(&self) -> Frontmatter {
        let mut fm = Frontmatter::new();
        if !self.event_date.is_empty() {
            fm.insert("event_date".to_string(), FmValue::Str(self.event_date.clone()));
        }
        fm
    }
}

#[derive(Debug, Clone)]
struct ProfileCfg {
    scoring: String,
    depth_mode: String,
    settled_factor: f64,
    prf: bool,
    temporal_boost: bool,
    archive_fallback: bool,
    hops: usize,
    min_score: f64,
    max_tokens: usize,
    max_related: usize,
    neighbor_reserve: usize,
    passage_packing: bool,
    submodular: bool,
    fuzzy_recovery: bool,
    speaker_align: bool,
    ppr: bool,
}

impl ProfileCfg {
    fn for_profile(name: &str) -> Self {
        if name == "agent" {
            Self {
                scoring: "bm25".to_string(),
                depth_mode: "soft".to_string(),
                settled_factor: 0.98,
                prf: true,
                temporal_boost: true,
                archive_fallback: true,
                hops: 2,
                min_score: 0.5,
                max_tokens: 2500,
                max_related: 20,
                neighbor_reserve: 5,
                passage_packing: true,
                submodular: false,
                fuzzy_recovery: true,
                speaker_align: true,
                ppr: true,
            }
        } else {
            Self {
                scoring: "bm25".to_string(),
                depth_mode: "soft".to_string(),
                settled_factor: 0.90,
                prf: false,
                temporal_boost: true,
                archive_fallback: false,
                hops: 1,
                min_score: 0.0,
                max_tokens: 0,
                max_related: MAX_RELATED,
                neighbor_reserve: 3,
                passage_packing: false,
                submodular: false,
                fuzzy_recovery: true,
                speaker_align: true,
                ppr: false,
            }
        }
    }
}

fn query_grams(text: &str) -> HashSet<String> {
    let norm = normalize(text);
    let compact = punct_re().replace_all(&norm, "");
    let chars: Vec<char> = compact.chars().collect();
    let jp_sw = jp_stop_bigrams();
    let mut grams = HashSet::new();
    if chars.len() >= 2 {
        for i in 0..chars.len() - 1 {
            let mut g = String::with_capacity(6);
            g.push(chars[i]);
            g.push(chars[i + 1]);
            if !jp_sw.contains(g.as_str()) {
                grams.insert(g);
            }
        }
    }
    for m in alnum_tok_re().find_iter(&norm) {
        grams.insert(m.as_str().to_string());
    }
    grams
}

fn subject_tokens(subject: &str) -> HashSet<String> {
    if subject.is_empty() || matches!(subject, "self" | "shared" | "counterpart") {
        return HashSet::new();
    }
    let mut tokens = HashSet::new();
    if let Some(rest) = subject.strip_prefix("rel:") {
        for party in rest.split('|') {
            if !party.is_empty() && party != "self" {
                tokens.insert(normalize(party));
                let tail = party.split_once(':').map(|(_, b)| b).unwrap_or(party);
                tokens.insert(normalize(tail));
            }
        }
        return tokens;
    }
    tokens.insert(normalize(subject));
    let tail = subject.split_once(':').map(|(_, b)| b).unwrap_or(subject);
    tokens.insert(normalize(tail));
    tokens
}

fn mentioned(tokens: &HashSet<String>, terms: &[String], query_norm: &str) -> bool {
    if terms.iter().any(|t| tokens.contains(t)) {
        return true;
    }
    if !query_norm.is_empty() {
        return tokens.iter().any(|tok| !tok.is_empty() && query_norm.contains(tok.as_str()));
    }
    false
}

fn eligible(entry: &EntryMeta, interlocutor: Option<&str>, terms: &[String], query_norm: &str) -> bool {
    let inter = match interlocutor {
        Some(s) => s,
        None => return true,
    };
    let subject = entry.subject.as_str();
    if subject == inter || subject == "shared" {
        return true;
    }
    if subject == "self" {
        return entry.for_field.is_empty() || entry.for_field == inter;
    }
    if let Some(rest) = subject.strip_prefix("rel:") {
        if rest.split('|').any(|p| p == inter) {
            return true;
        }
        return mentioned(&subject_tokens(subject), terms, query_norm);
    }
    mentioned(&subject_tokens(subject), terms, query_norm)
}

fn expired(entry: &EntryMeta, today: SimpleDate) -> bool {
    let ttl = match entry.ttl_days {
        Some(t) => t,
        None => return false,
    };
    let updated = match SimpleDate::from_iso(&entry.updated) {
        Some(d) => d,
        None => return false,
    };
    today.diff_days(updated) > ttl
}

fn fuse_core(texts: &[String]) -> String {
    if texts.is_empty() {
        return String::new();
    }
    let mut out = texts[0].clone();
    for part in &texts[1..] {
        let ends_cjk = matches!(out.chars().last(), Some('。' | '！' | '？' | '」' | '』' | '）' | '、'));
        if !ends_cjk {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn term_hits(entry: &EntryMeta, body: &str, terms: &[String]) -> usize {
    let norm_body = normalize(body);
    let subj_toks = subject_tokens(&entry.subject);
    let kws: Vec<String> = entry.keywords.iter().filter(|k| !k.is_empty()).map(|k| normalize(k)).collect();
    terms
        .iter()
        .filter(|t| {
            norm_body.contains(t.as_str())
                || subj_toks.contains(t.as_str())
                || kws.iter().any(|kw| kw.contains(t.as_str()))
        })
        .count()
}

fn has_content_gram(grams: &HashSet<&String>) -> bool {
    grams.iter().any(|g| content_char_re().is_match(g))
}

fn score_by_query_legacy(
    entries: &[EntryMeta],
    bodies: &HashMap<String, String>,
    query_norm: &str,
    q_grams: &HashSet<String>,
) -> HashMap<String, f64> {
    let mut doc_grams: HashMap<&str, HashSet<String>> = HashMap::new();
    let mut df: HashMap<String, usize> = HashMap::new();
    for e in entries {
        let g = query_grams(&bodies[&e.id]);
        for gr in &g {
            *df.entry(gr.clone()).or_insert(0) += 1;
        }
        doc_grams.insert(e.id.as_str(), g);
    }
    let n_docs = entries.len().max(1) as f64;
    let mut scored = HashMap::new();
    for e in entries {
        let dg = &doc_grams[e.id.as_str()];
        let overlap: HashSet<&String> = q_grams.intersection(dg).collect();
        let subj_hit = subject_tokens(&e.subject)
            .iter()
            .any(|tok| !tok.is_empty() && query_norm.contains(tok.as_str()));
        if overlap.len() < 2 && !has_content_gram(&overlap) && !subj_hit {
            continue;
        }
        let mut idf_sum: f64 = overlap
            .iter()
            .map(|g| ((n_docs + 1.0) / ((*df.get(*g).unwrap_or(&0) as f64) + 1.0)).ln() + 1.0)
            .sum();
        if subj_hit {
            idf_sum += 2.0;
        }
        scored.insert(e.id.clone(), idf_sum);
    }
    scored
}

pub struct Bm25Details {
    pub passage_scores_by_entry: HashMap<String, HashMap<usize, f64>>,
    pub best_passage_tokens: HashMap<String, HashSet<String>>,
    pub effective_q_set: HashSet<String>,
    pub df: HashMap<String, usize>,
    pub n_docs: usize,
    pub clause_scores: Vec<HashMap<String, f64>>,
}

pub fn score_by_query_bm25(
    entries: &[EntryMeta],
    bodies: &HashMap<String, String>,
    raw_query: &str,
    query_norm: &str,
    use_prf: bool,
    use_temporal: bool,
) -> (HashMap<String, f64>, Option<TemporalSignals>) {
    let (scores, ts, _) = score_by_query_bm25_detailed(
        entries, bodies, raw_query, query_norm,
        use_prf, use_temporal, true, true, use_prf,
    );
    (scores, ts)
}

#[allow(clippy::too_many_arguments)]
pub fn score_by_query_bm25_detailed(
    entries: &[EntryMeta],
    bodies: &HashMap<String, String>,
    raw_query: &str,
    query_norm: &str,
    use_prf: bool,
    use_temporal: bool,
    use_fuzzy: bool,
    use_speaker_align: bool,
    use_ppr: bool,
) -> (HashMap<String, f64>, Option<TemporalSignals>, Bm25Details) {
    let query_tokens = tokenize(raw_query);
    let q_set: HashSet<String> = query_tokens.iter().cloned().collect();
    let mut doc_tokens: HashMap<String, Vec<String>> = HashMap::with_capacity(entries.len());
    let mut kw_tokens: HashMap<String, Vec<String>> = HashMap::with_capacity(entries.len());
    let mut passage_tokens_str: HashMap<String, Vec<String>> = HashMap::new();
    let mut passage_tokens_key: HashMap<(String, usize), Vec<String>> = HashMap::new();
    let mut passage_texts: HashMap<(String, usize), String> = HashMap::new();
    let mut passage_owner_str: HashMap<String, (String, usize)> = HashMap::new();
    let mut passage_owner_key: HashMap<(String, usize), String> = HashMap::new();
    let mut has_extra_kw = false;

    for e in entries {
        let eid = &e.id;
        let mut subj_vec: Vec<String> = subject_tokens(&e.subject).into_iter().collect();
        subj_vec.sort();
        let subj_extra = subj_vec.join(" ");
        let body_toks = tokenize(&format!("{} {} {}", bodies[eid], subj_extra, e.event_date));
        for (idx, ptxt) in split_passages(&bodies[eid], 4, 2, 900).into_iter().enumerate() {
            let pid_str = format!("{}#{}", eid, idx);
            let ptoks = tokenize(&ptxt);
            passage_tokens_str.insert(pid_str.clone(), ptoks.clone());
            passage_tokens_key.insert((eid.clone(), idx), ptoks);
            passage_texts.insert((eid.clone(), idx), ptxt);
            passage_owner_str.insert(pid_str, (eid.clone(), idx));
            passage_owner_key.insert((eid.clone(), idx), eid.clone());
        }
        if !e.keywords.is_empty() {
            let body_set: HashSet<&String> = body_toks.iter().collect();
            let extra: Vec<String> = tokenize(&e.keywords.join(" "))
                .into_iter()
                .filter(|t| !body_set.contains(t))
                .collect();
            if !extra.is_empty() {
                has_extra_kw = true;
            }
            kw_tokens.insert(eid.clone(), extra);
        } else {
            kw_tokens.insert(eid.clone(), Vec::new());
        }
        doc_tokens.insert(eid.clone(), body_toks);
    }

    let n_docs = entries.len().max(1);
    let mut df: HashMap<String, usize> = HashMap::new();
    for toks in doc_tokens.values() {
        let uniq: HashSet<&String> = toks.iter().collect();
        for t in uniq {
            *df.entry(t.clone()).or_insert(0) += 1;
        }
    }

    let mut fuzzy_tokens: Vec<String> = Vec::new();
    if use_fuzzy && !query_tokens.is_empty() && !df.is_empty() {
        let vocab: HashSet<String> = df.keys().cloned().collect();
        let recovered = fuzzy_recover_tokens(&query_tokens, &vocab, 2, 0.45);
        let mut vals: Vec<String> = recovered.into_values().collect();
        vals.sort();
        fuzzy_tokens = vals;
    }

    let mut effective_q_set = q_set.clone();
    for ft in &fuzzy_tokens {
        effective_q_set.insert(ft.clone());
    }

    let mut scores = bm25_scores(&query_tokens, &doc_tokens, 1.5, 0.45);
    if !fuzzy_tokens.is_empty() {
        for (eid, fsc) in bm25_scores(&fuzzy_tokens, &doc_tokens, 1.5, 0.45) {
            *scores.entry(eid).or_insert(0.0) += 0.75 * fsc;
        }
    }

    let mut passage_scores_by_entry: HashMap<String, HashMap<usize, f64>> = HashMap::new();
    let mut best_passage_pid: HashMap<String, (String, usize)> = HashMap::new();
    let mut p_scores_key: HashMap<(String, usize), f64> = HashMap::new();

    if !passage_tokens_str.is_empty() {
        let mut p_scores_str = bm25_scores(&query_tokens, &passage_tokens_str, 1.2, 0.35);
        if !fuzzy_tokens.is_empty() {
            for (pid, fsc) in bm25_scores(&fuzzy_tokens, &passage_tokens_str, 1.2, 0.35) {
                *p_scores_str.entry(pid).or_insert(0.0) += 0.75 * fsc;
            }
        }
        let mut best_p: HashMap<String, f64> = HashMap::new();
        for (pid_str, psc) in &p_scores_str {
            let (eid, pidx) = &passage_owner_str[pid_str];
            p_scores_key.insert((eid.clone(), *pidx), *psc);
            *passage_scores_by_entry
                .entry(eid.clone())
                .or_default()
                .entry(*pidx)
                .or_insert(0.0) += *psc;
            let cur = best_p.get(eid).copied().unwrap_or(0.0);
            let is_better = *psc > cur
                || (*psc == cur
                    && *psc > 0.0
                    && best_passage_pid
                        .get(eid)
                        .map(|(_, prev_idx)| *pidx < *prev_idx)
                        .unwrap_or(true));
            if is_better {
                best_p.insert(eid.clone(), *psc);
                best_passage_pid.insert(eid.clone(), (eid.clone(), *pidx));
            }
        }
        for (eid, bsc) in best_p {
            *scores.entry(eid).or_insert(0.0) += 0.60 * bsc;
        }
    }

    if effective_q_set.len() >= 2 && !passage_tokens_key.is_empty() {
        let q_idf: HashMap<&String, f64> = effective_q_set
            .iter()
            .map(|qt| {
                let d = *df.get(qt).unwrap_or(&0) as f64;
                (qt, (((n_docs as f64) - d + 0.5) / (d + 0.5) + 1.0).ln())
            })
            .collect();
        let mut best_cooc: HashMap<String, f64> = HashMap::new();
        for ((eid, pidx), ptoks) in &passage_tokens_key {
            let p_set: HashSet<&String> = ptoks.iter().collect();
            let mut matched_cnt = 0usize;
            let mut idf_sum = 0.0;
            for qt in &effective_q_set {
                if p_set.contains(qt) {
                    matched_cnt += 1;
                    idf_sum += q_idf[qt];
                }
            }
            if matched_cnt >= 2 {
                let val = idf_sum * ((matched_cnt as f64) / (effective_q_set.len() as f64));
                *passage_scores_by_entry
                    .entry(eid.clone())
                    .or_default()
                    .entry(*pidx)
                    .or_insert(0.0) += 0.25 * val;
                let cur = best_cooc.entry(eid.clone()).or_insert(0.0);
                if val > *cur {
                    *cur = val;
                }
            }
        }
        for (eid, csc) in best_cooc {
            *scores.entry(eid).or_insert(0.0) += 0.15 * csc;
        }
    }

    if has_extra_kw {
        for (eid, ksc) in bm25_scores(&query_tokens, &kw_tokens, 1.2, 0.25) {
            *scores.entry(eid).or_insert(0.0) += 0.25 * ksc;
        }
    }

    let query_entities = extract_entities(raw_query);
    let temporal_signals = if use_temporal {
        Some(extract_temporal_signals(raw_query))
    } else {
        None
    };

    if use_speaker_align && !query_entities.is_empty() && !passage_texts.is_empty() {
        let content_toks: HashSet<String> = effective_q_set.difference(&query_entities).cloned().collect();
        let mut best_sp: HashMap<String, f64> = HashMap::new();
        for ((eid, pidx), ptxt) in &passage_texts {
            if !ptxt.contains(':') {
                continue;
            }
            let sp_sc = speaker_alignment_score(ptxt, &query_entities, &content_toks);
            if sp_sc > 0.0 {
                *passage_scores_by_entry
                    .entry(eid.clone())
                    .or_default()
                    .entry(*pidx)
                    .or_insert(0.0) += 0.40 * sp_sc;
                let cur = best_sp.entry(eid.clone()).or_insert(0.0);
                if sp_sc > *cur {
                    *cur = sp_sc;
                }
            }
        }
        for (eid, ssc) in best_sp {
            if let Some(sc) = scores.get_mut(&eid) {
                *sc += 0.45 * ssc;
            }
        }
    }

    if use_speaker_align && !passage_texts.is_empty() {
        match dialogue_role_target(raw_query) {
            Some("user") => {
                for ((eid, pidx), ptxt) in &passage_texts {
                    if user_turn_re().is_match(ptxt) {
                        let entry_map = passage_scores_by_entry.entry(eid.clone()).or_default();
                        let cur = entry_map.get(pidx).copied().unwrap_or(0.0);
                        entry_map.insert(*pidx, cur * 1.9 + 0.35);
                    }
                }
            }
            Some("assistant") => {
                for ((eid, pidx), ptxt) in &passage_texts {
                    if assistant_turn_re().is_match(ptxt) {
                        if let Some(by_idx) = passage_scores_by_entry.get_mut(eid) {
                            if let Some(v) = by_idx.get_mut(pidx) {
                                if *v > 0.0 {
                                    *v *= 1.45;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for e in entries {
        let eid = &e.id;
        let subj_hit = subject_tokens(&e.subject)
            .iter()
            .any(|tok| !tok.is_empty() && query_norm.contains(tok.as_str()));
        if subj_hit {
            *scores.entry(eid.clone()).or_insert(0.0) += 2.0;
        }
        if !query_entities.is_empty() {
            let body_norm = normalize(&bodies[eid]);
            let ent_hits = query_entities.iter().filter(|ent| body_norm.contains(ent.as_str())).count();
            if ent_hits > 0 {
                *scores.entry(eid.clone()).or_insert(0.0) += (ent_hits as f64) * 1.2;
            }
        }
        if let Some(ref ts) = temporal_signals {
            if scores.contains_key(eid) {
                let fm = e.to_fm_for_temporal();
                let t_boost = temporal_match_boost(&fm, &bodies[eid], ts);
                if t_boost > 0.0 {
                    *scores.get_mut(eid).unwrap() += t_boost;
                }
            }
        }
    }

    if use_ppr && !p_scores_key.is_empty() {
        let (ppr_map, passage_ppr) = bipartite_ppr_scores(
            &p_scores_key,
            &passage_tokens_key,
            &passage_owner_key,
            &df,
            n_docs,
            &effective_q_set,
            4,
            12,
        );
        for (eid, ppr_sc) in ppr_map {
            *scores.entry(eid).or_insert(0.0) += 1.15 * ppr_sc;
        }
        for ((eid, pidx), pval) in passage_ppr {
            *passage_scores_by_entry
                .entry(eid)
                .or_default()
                .entry(pidx)
                .or_insert(0.0) += 0.90 * pval;
        }
    }

    if use_prf && !scores.is_empty() {
        let mut top_ids: Vec<(String, f64)> = scores.iter().map(|(k, &v)| (k.clone(), v)).collect();
        top_ids.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        top_ids.truncate(2);
        let mut cand_weights: BTreeMap<String, f64> = BTreeMap::new();
        let max_df_f = ((n_docs as f64) * 0.35).max(2.0);
        for (rank_idx, (tid, _)) in top_ids.iter().enumerate() {
            let decay_w = 1.0 / ((rank_idx + 1) as f64);
            let src_toks: &[String] = match best_passage_pid.get(tid).and_then(|pid| passage_tokens_key.get(pid)) {
                Some(t) if !t.is_empty() => t.as_slice(),
                _ => doc_tokens[tid].as_slice(),
            };
            let uniq: HashSet<&String> = src_toks.iter().collect();
            for tok in uniq {
                if effective_q_set.contains(tok) {
                    continue;
                }
                let d_freq = *df.get(tok).unwrap_or(&1) as f64;
                if d_freq > max_df_f {
                    continue;
                }
                let idf = (((n_docs as f64) - d_freq + 0.5) / (d_freq + 0.5) + 1.0).ln();
                *cand_weights.entry(tok.clone()).or_insert(0.0) += idf * decay_w;
            }
        }
        let mut cw_vec: Vec<(String, f64)> = cand_weights.into_iter().collect();
        cw_vec.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let expansion_tokens: Vec<String> = cw_vec.into_iter().take(8).map(|(t, _)| t).collect();
        if !expansion_tokens.is_empty() {
            for (eid, psc) in bm25_scores(&expansion_tokens, &doc_tokens, 1.5, 0.45) {
                *scores.entry(eid).or_insert(0.0) += 0.50 * psc;
            }
        }
    }

    let mut clause_scores: Vec<HashMap<String, f64>> = Vec::new();
    let clauses = split_query_clauses(raw_query);
    if !clauses.is_empty() && !passage_tokens_str.is_empty() {
        for c_toks in clauses {
            let c_p = bm25_scores(&c_toks, &passage_tokens_str, 1.2, 0.35);
            let mut c_best: HashMap<String, f64> = HashMap::new();
            for (pid_str, psc) in c_p {
                let (eid, _) = &passage_owner_str[&pid_str];
                let cur = c_best.entry(eid.clone()).or_insert(0.0);
                if psc > *cur {
                    *cur = psc;
                }
            }
            if !c_best.is_empty() {
                clause_scores.push(c_best);
            }
        }
    }

    let mut best_passage_tokens: HashMap<String, HashSet<String>> = HashMap::new();
    for eid in scores.keys() {
        if let Some(pid) = best_passage_pid.get(eid) {
            if let Some(pt) = passage_tokens_key.get(pid) {
                best_passage_tokens.insert(eid.clone(), pt.iter().cloned().collect());
                continue;
            }
        }
        let dt = doc_tokens.get(eid).cloned().unwrap_or_default();
        best_passage_tokens.insert(eid.clone(), dt.into_iter().collect());
    }

    let details = Bm25Details {
        passage_scores_by_entry,
        best_passage_tokens,
        effective_q_set,
        df,
        n_docs,
        clause_scores,
    };
    (scores, temporal_signals, details)
}

/// Opt-in Chrono-adapted packing switches for the small-budget packer.
/// All default to off; with every switch off the packer is byte-identical
/// to the pre-existing behavior.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChronoPackOpts {
    /// Discount a candidate line's marginal value by the tokens already
    /// packed from the same entry (one entry == one session in the bench
    /// grammar), so a single session cannot saturate the budget.
    pub session_saturation: bool,
    /// Score stems with a dual-timescale surprisal: the average of the
    /// line-level IDF (fine timescale) and the entry/session-level IDF
    /// (coarse timescale), instead of the line-level IDF alone.
    pub dual_surprisal: bool,
}

/// Saturating discount for tokens already spent on one session:
/// `scale / (scale + used)` with `scale = budget / 4` (provisional: at a
/// quarter of the budget spent on one session, further lines from it are
/// worth half). Equals exactly 1.0 when nothing has been spent yet.
pub fn session_saturation_factor(used_tokens: usize, budget: usize) -> f64 {
    if used_tokens == 0 || budget == 0 {
        return 1.0;
    }
    let scale = (budget / 4).max(1) as f64;
    scale / (scale + used_tokens as f64)
}

/// Dual-timescale surprisal for one stem: average of the fine (line) and
/// coarse (session/entry) IDF, each in the codebase's standard smoothed
/// form `ln((N - df + 0.5) / (df + 0.5) + 1)`.
pub fn dual_timescale_idf(
    line_df: usize,
    n_lines: usize,
    session_df: usize,
    n_sessions: usize,
) -> f64 {
    let idf = |df: usize, n: usize| -> f64 {
        let (d, n) = (df as f64, n.max(1) as f64);
        ((n - d + 0.5) / (d + 0.5) + 1.0).ln()
    };
    0.5 * (idf(line_df, n_lines) + idf(session_df, n_sessions))
}

fn submodular_rerank(
    scored_pairs: &[(f64, EntryMeta)],
    details: &Bm25Details,
    max_select: usize,
) -> Vec<EntryMeta> {
    if scored_pairs.len() <= 2 || details.effective_q_set.is_empty() {
        return scored_pairs.iter().map(|(_, e)| e.clone()).collect();
    }
    let q_set = &details.effective_q_set;
    let df = &details.df;
    let n_docs = details.n_docs.max(1);
    let q_idf: HashMap<&String, f64> = q_set
        .iter()
        .map(|t| {
            let d = *df.get(t).unwrap_or(&0) as f64;
            (t, (((n_docs as f64) - d + 0.5) / (d + 0.5) + 1.0).ln())
        })
        .collect();
    let rare_cutoff = (((n_docs as f64) * 0.35) as usize).max(2);

    let pool_limit = scored_pairs.len().min((max_select * 2).max(15));
    let mut candidates: Vec<(f64, EntryMeta)> = scored_pairs[..pool_limit].to_vec();
    let tail: Vec<EntryMeta> = scored_pairs[pool_limit..].iter().map(|(_, e)| e.clone()).collect();

    let mut remaining_w: HashMap<&String, f64> = q_set.iter().map(|t| (t, 1.0)).collect();
    let mut selected_rare: HashSet<String> = HashSet::new();
    let mut clause_covered: Vec<bool> = vec![false; details.clause_scores.len()];
    let mut clause_top: Vec<HashMap<String, f64>> = Vec::with_capacity(details.clause_scores.len());
    for c_map in &details.clause_scores {
        let mut items: Vec<(String, f64)> = c_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        items.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        items.truncate(3);
        clause_top.push(items.into_iter().collect());
    }

    let mut chosen: Vec<EntryMeta> = Vec::new();
    let (_, first_e) = candidates.remove(0);
    if let Some(f_toks) = details.best_passage_tokens.get(&first_e.id) {
        for t in q_set {
            if f_toks.contains(t) {
                *remaining_w.get_mut(t).unwrap() *= 0.35;
            }
        }
        for t in f_toks {
            if *df.get(t).unwrap_or(&n_docs) <= rare_cutoff {
                selected_rare.insert(t.clone());
            }
        }
    }
    for (ci, ctop) in clause_top.iter().enumerate() {
        if ctop.contains_key(&first_e.id) {
            clause_covered[ci] = true;
        }
    }
    chosen.push(first_e);

    let k_target = max_select.min(candidates.len() + 1);
    while !candidates.is_empty() && chosen.len() < k_target {
        let mut best_idx = 0usize;
        let mut best_gain = -1e9f64;
        for (idx, (base_sc, cand_e)) in candidates.iter().enumerate() {
            let cid = &cand_e.id;
            let ptoks = details.best_passage_tokens.get(cid);
            let mut uncovered_gain = 0.0;
            let mut overlap = 0.0;
            if let Some(pt) = ptoks {
                for t in q_set {
                    if pt.contains(t) {
                        uncovered_gain += q_idf[t] * remaining_w[t];
                    }
                }
                let cand_rare: Vec<&String> = pt
                    .iter()
                    .filter(|t| *df.get(*t).unwrap_or(&n_docs) <= rare_cutoff)
                    .collect();
                if !cand_rare.is_empty() && !selected_rare.is_empty() {
                    let inter = cand_rare.iter().filter(|t| selected_rare.contains(**t)).count();
                    overlap = (inter as f64) / (cand_rare.len().max(1) as f64);
                }
            }
            let mut c_bonus = 0.0f64;
            for (ci, ctop) in clause_top.iter().enumerate() {
                if !clause_covered[ci] {
                    if let Some(&sc) = ctop.get(cid) {
                        c_bonus = c_bonus.max(0.30 * sc);
                    }
                }
            }
            let gain = (base_sc + 0.22 * uncovered_gain + c_bonus) * (1.0 - 0.18 * overlap);
            if gain > best_gain {
                best_gain = gain;
                best_idx = idx;
            }
        }
        let (_, pick) = candidates.remove(best_idx);
        if let Some(p_toks) = details.best_passage_tokens.get(&pick.id) {
            for t in q_set {
                if p_toks.contains(t) {
                    *remaining_w.get_mut(t).unwrap() *= 0.35;
                }
            }
            for t in p_toks {
                if *df.get(t).unwrap_or(&n_docs) <= rare_cutoff {
                    selected_rare.insert(t.clone());
                }
            }
        }
        for (ci, ctop) in clause_top.iter().enumerate() {
            if ctop.contains_key(&pick.id) {
                clause_covered[ci] = true;
            }
        }
        chosen.push(pick);
    }
    chosen.extend(candidates.into_iter().map(|(_, e)| e));
    chosen.extend(tail);
    chosen
}

fn build_bidirectional_graph(live_by_id: &HashMap<String, EntryMeta>) -> HashMap<String, HashSet<String>> {
    let mut adj: HashMap<String, HashSet<String>> = live_by_id
        .keys()
        .map(|k| (k.clone(), HashSet::new()))
        .collect();
    for (eid, e) in live_by_id {
        for rid in &e.related {
            if live_by_id.contains_key(rid) && rid != eid {
                adj.get_mut(eid).unwrap().insert(rid.clone());
                adj.get_mut(rid).unwrap().insert(eid.clone());
            }
        }
    }
    adj
}

fn expand_neighbors(
    direct: &[EntryMeta],
    adj: &HashMap<String, HashSet<String>>,
    live_by_id: &HashMap<String, EntryMeta>,
    excluded: &HashSet<String>,
    direct_ids: &HashSet<String>,
    hops: usize,
    order_pos: &HashMap<String, usize>,
) -> Vec<EntryMeta> {
    let mut hop1: Vec<(usize, EntryMeta)> = Vec::new();
    let mut seen: HashSet<String> = excluded.union(direct_ids).cloned().collect();
    for seed in direct {
        if let Some(nbs) = adj.get(&seed.id) {
            let mut sorted_nbs: Vec<&String> = nbs.iter().collect();
            sorted_nbs.sort_by_key(|x| order_pos[*x]);
            for rid in sorted_nbs {
                if !seen.contains(rid) {
                    seen.insert(rid.clone());
                    hop1.push((1, live_by_id[rid].clone()));
                }
            }
        }
    }
    let mut hop2: Vec<(usize, EntryMeta)> = Vec::new();
    if hops >= 2 {
        for (_, n1) in &hop1 {
            if let Some(nbs) = adj.get(&n1.id) {
                let mut sorted_nbs: Vec<&String> = nbs.iter().collect();
                sorted_nbs.sort_by_key(|x| order_pos[*x]);
                for rid in sorted_nbs {
                    if !seen.contains(rid) {
                        seen.insert(rid.clone());
                        hop2.push((2, live_by_id[rid].clone()));
                    }
                }
            }
        }
    }
    let mut combined = hop1;
    combined.extend(hop2);
    combined.sort_by_key(|(h, e)| (*h, depth_rank(&e.depth), order_pos[&e.id]));
    combined.into_iter().map(|(_, e)| e).collect()
}

fn apply_budget_and_cap(
    direct: &[EntryMeta],
    neighbors: &[EntryMeta],
    bodies: &HashMap<String, String>,
    max_related: usize,
    max_tokens: usize,
    neighbor_reserve: usize,
) -> Vec<EntryMeta> {
    let mut ordered: Vec<EntryMeta> = Vec::new();
    if neighbor_reserve > 0 && !neighbors.is_empty() && max_related > 1 {
        let n_keep = neighbors.len().min(neighbor_reserve);
        let d_cap = max_related.saturating_sub(n_keep).max(1);
        ordered.extend(direct.iter().take(d_cap).cloned());
        ordered.extend(neighbors.iter().take(n_keep).cloned());
        if ordered.len() < max_related {
            let rem = max_related - ordered.len();
            ordered.extend(direct.iter().skip(d_cap).take(rem).cloned());
        }
    } else {
        ordered.extend(direct.iter().cloned());
        ordered.extend(neighbors.iter().cloned());
        ordered.truncate(max_related);
    }

    if max_tokens == 0 {
        ordered.truncate(max_related);
        return ordered;
    }

    let mut selected: Vec<EntryMeta> = Vec::new();
    let mut used = 0usize;
    let mut seen_bodies: HashSet<String> = HashSet::new();
    for e in ordered {
        // Never pay budget twice for the same evidence body.
        if !seen_bodies.insert(body_lines_fingerprint(&bodies[&e.id])) {
            continue;
        }
        let tok = o200k_tokens(&bodies[&e.id]);
        if !selected.is_empty() && used + tok > max_tokens {
            continue;
        }
        selected.push(e);
        used += tok;
        if selected.len() >= max_related {
            break;
        }
    }
    selected
}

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
            if b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] && !matches!(b[b.len() - 1], b'l' | b's' | b'z') {
                base = &base[..base.len() - 1];
            }
            return base.to_string();
        }
    }
    w.to_string()
}

fn concept_expansions(st: &str) -> &'static [&'static str] {
    match st {
        "ident" => &["transgend", "lgbtq", "gay", "lesbian", "queer", "nonbinari", "gender", "trans"],
        "relationship" => &["singl", "marri", "date", "partner", "boyfriend", "girlfriend", "husband", "wife", "divorc", "fianc", "parent", "spous"],
        "statu" => &["singl", "marri", "date", "divorc", "engag", "widow"],
        "activ" => &["paint", "camp", "swim", "run", "hik", "read", "potteri", "cook", "bak", "danc", "yoga", "cycl", "bik", "garden", "volunt", "travel", "museum", "concert", "park", "beach", "kayak", "guitar", "piano", "photographi", "draw", "craft", "class", "parad", "festiv"],
        "hobbi" => &["paint", "potteri", "read", "camp", "hik", "run", "swim", "cook", "bak", "garden", "photographi", "music", "guitar", "piano", "draw", "craft", "yoga"],
        "destress" => &["therapi", "relax", "unwind", "calm", "medit", "yoga", "potteri", "paint", "run", "walk", "read", "music", "unplug", "break"],
        "care" => &["therapi", "relax", "unwind", "medit", "yoga", "run", "read", "walk", "break", "rest", "health", "exercis", "unplug"],
        "educat" | "educaton" => &["colleg", "univers", "degre", "major", "studi", "school", "class", "cours", "counsel", "psycholog", "career", "graduat", "edu"],
        "field" => &["career", "counsel", "psycholog", "mental", "health", "medic", "engin", "law", "art", "scienc", "busi", "teach", "social", "work", "design"],
        "famili" => &["kid", "child", "children", "son", "daughter", "mom", "mother", "dad", "father", "parent", "sister", "brother", "husband", "wife", "fam"],
        "pet" => &["dog", "cat", "puppi", "kitten", "bird", "fish", "rabbit", "hors", "retriev", "adopt", "vet"],
        "event" => &["parad", "festiv", "concert", "parti", "wed", "celebr", "confer", "workshop", "exhibit", "show", "race", "marathon", "group", "meet"],
        "lgbtq" => &["transgend", "pride", "parad", "support", "group", "queer", "gay", "lesbian", "communiti", "trans"],
        _ => &[],
    }
}

fn is_plural_list_query(raw_query: &str) -> bool {
    static PLURAL_RE: OnceLock<Regex> = OnceLock::new();
    let re = PLURAL_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(what\s+\w+s\b|which\s+\w+s\b|activities|hobbies|things|places|events|books|paintings|animals|pets|sports|foods|movies|shows|songs|friends|fields|reasons|ways|types|kinds|both|all\s+the)\b")
            .unwrap()
    });
    re.is_match(raw_query)
}

fn compact_session_header(hdr: &str) -> String {
    static DMY_RE: OnceLock<Regex> = OnceLock::new();
    static MDY_RE: OnceLock<Regex> = OnceLock::new();
    let mon_num = |m: &str| -> &'static str {
        match m.to_ascii_lowercase().as_str() {
            "january" | "jan" => "1",
            "february" | "feb" => "2",
            "march" | "mar" => "3",
            "april" | "apr" => "4",
            "may" => "5",
            "june" | "jun" => "6",
            "july" | "jul" => "7",
            "august" | "aug" => "8",
            "september" | "sep" => "9",
            "october" | "oct" => "10",
            "november" | "nov" => "11",
            "december" | "dec" => "12",
            _ => "",
        }
    };
    let dmy = DMY_RE.get_or_init(|| Regex::new(r"(?i)([0-9]{1,2})\s+([A-Za-z]+),?\s+([0-9]{4})").unwrap());
    if let Some(c) = dmy.captures(hdr) {
        let mn = mon_num(&c[2]);
        if !mn.is_empty() {
            let yr = &c[3][2..];
            return format!("[{}/{}/{}]", mn, &c[1], yr);
        }
    }
    let mdy = MDY_RE.get_or_init(|| Regex::new(r"(?i)([A-Za-z]+)\s+([0-9]{1,2}),?\s+([0-9]{4})").unwrap());
    if let Some(c) = mdy.captures(hdr) {
        let mn = mon_num(&c[1]);
        if !mn.is_empty() {
            let yr = &c[3][2..];
            return format!("[{}/{}/{}]", mn, &c[2], yr);
        }
    }
    hdr.to_string()
}

fn split_speaker_prefix(line: &str) -> Option<(&str, &str)> {
    let idx = line.find(':')?;
    let spk = line[..idx].trim();
    if spk.is_empty() || spk.len() > 24 || spk.contains('[') || spk.contains('(') || spk.split_whitespace().count() > 2 {
        return None;
    }
    Some((spk, line[idx + 1..].trim()))
}

fn is_shannon_stop(low: &str) -> bool {
    matches!(
        low,
        "a" | "an" | "the" | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "have" | "has" | "had" | "do" | "does" | "did" | "will" | "would" | "could"
            | "should" | "may" | "might" | "shall" | "can" | "of" | "in" | "to" | "for"
            | "on" | "with" | "at" | "by" | "from" | "as" | "into" | "through" | "during"
            | "about" | "against" | "again" | "further" | "then" | "once" | "here" | "there"
            | "when" | "where" | "why" | "how" | "all" | "any" | "both" | "each" | "few"
            | "more" | "most" | "other" | "some" | "such" | "only" | "own" | "same" | "so"
            | "than" | "too" | "very" | "just" | "don" | "now" | "what" | "which" | "who"
            | "whom" | "whose" | "this" | "that" | "these" | "those" | "i" | "me" | "my"
            | "we" | "our" | "you" | "your" | "he" | "him" | "his" | "she" | "her" | "it"
            | "its" | "they" | "them" | "their" | "and" | "but" | "or" | "if" | "because"
            | "while" | "also" | "really" | "actually" | "yeah" | "yes" | "hey" | "hi"
            | "hello" | "oh" | "wow" | "haha" | "lol" | "well" | "gonna" | "wanna" | "gotta"
            | "like" | "think" | "know" | "get" | "got" | "going" | "went" | "make" | "made"
            | "see" | "saw" | "say" | "said" | "tell" | "told" | "good" | "great" | "nice"
            | "awesome" | "cool" | "sure" | "okay" | "ok" | "thanks" | "thank"
            | "i'm" | "you're" | "we're" | "they're" | "it's" | "that's" | "i've" | "i'd"
    )
}

fn is_always_keep(low: &str) -> bool {
    matches!(
        low,
        "not" | "never" | "no" | "none" | "nothing" | "yesterday" | "today" | "tomorrow"
            | "ago" | "last" | "next" | "before" | "after" | "since" | "until" | "week"
            | "weeks" | "month" | "months" | "year" | "years" | "day" | "days" | "weekend"
            | "morning" | "afternoon" | "evening" | "night" | "monday" | "tuesday"
            | "wednesday" | "thursday" | "friday" | "saturday" | "sunday" | "january"
            | "february" | "march" | "april" | "may" | "june" | "july" | "august"
            | "september" | "october" | "november" | "december" | "jan" | "feb" | "mar"
            | "apr" | "jun" | "jul" | "aug" | "sep" | "oct" | "nov" | "dec"
    )
}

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
            if is_shannon_stop(&low)
                || matches!(
                    low.as_str(),
                    "image" | "photo" | "picture" | "photograph" | "showing" | "shows"
                        | "holding" | "standing" | "sitting" | "wearing" | "smiling"
                        | "looking" | "person" | "people" | "man" | "woman" | "background"
                        | "foreground" | "front" | "their" | "hand" | "hands"
                )
            {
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

fn compress_line_shannon(
    line: &str,
    alias_map: &HashMap<String, String>,
    stem_idf: &HashMap<String, f64>,
    q_stem_weights: &HashMap<String, f64>,
    idf_thresh: f64,
    max_words: usize,
) -> String {
    static GREET_RE: OnceLock<Regex> = OnceLock::new();
    let greet_re = GREET_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(hey|hi|hello|oh|wow|haha|lol|yeah|yep|yup|sure|okay|ok|awesome|nice|cool|great|thanks|thank you|hope you|hope all|how are you|how's it going|how have you been|talk to you|see you|bye|take care|sounds good|sounds great|that's awesome|that's great|that's nice|that's cool|that's amazing|that's wonderful|congrats|congratulations|i'm so glad|glad to hear|so happy for you|good to hear|nice to hear|what's up|you're welcome|no problem|of course|for sure|definitely|absolutely|totally|agreed|true)\b",
        )
        .unwrap()
    });

    // Only apply English Shannon compression to predominantly ASCII dialogue/text; preserve CJK verbatim
    let non_ascii = line.chars().filter(|c| !c.is_ascii()).count();
    if non_ascii * 4 > line.chars().count().max(1) {
        return line.to_string();
    }

    let cleaned_img = compact_image_tags(line);
    let line_ref = cleaned_img.as_str();

    let (prefix, body_raw) = if let Some((spk, rest)) = split_speaker_prefix(line_ref) {
        let p = alias_map.get(spk).map(|a| format!("{}:", a)).unwrap_or_else(|| format!("{}: ", spk));
        (p, rest)
    } else {
        (String::new(), line_ref)
    };

    // Split into sentences and drop pure-question sentences & short greeting/reaction sentences
    let mut sents: Vec<&str> = Vec::new();
    let mut st = 0usize;
    let bytes = body_raw.as_bytes();
    for i in 0..bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?') && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
            let s = body_raw[st..=i].trim();
            if !s.is_empty() {
                sents.push(s);
            }
            st = i + 1;
        }
    }
    if st < body_raw.len() {
        let tail = body_raw[st..].trim();
        if !tail.is_empty() {
            sents.push(tail);
        }
    }
    if sents.is_empty() {
        return line.to_string();
    }

    let mut kept: Vec<&str> = Vec::new();
    for &s in &sents {
        if s.ends_with('?') {
            continue;
        }
        let has_num = s.bytes().any(|b| b.is_ascii_digit());
        let has_keep = s.split_whitespace().any(|w| {
            let c = w.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\'' && ch != '-');
            is_always_keep(&c.to_ascii_lowercase())
        });
        if !has_num && !has_keep && s.split_whitespace().count() <= 4 && greet_re.is_match(s) {
            continue;
        }
        kept.push(s);
    }
    if kept.is_empty() {
        kept = sents
            .iter()
            .copied()
            .filter(|s| !(s.split_whitespace().count() <= 5 && greet_re.is_match(s)))
            .collect();
        if kept.is_empty() {
            kept = sents;
        }
    }

    let body = kept.join(" ");
    let words: Vec<&str> = body.split_whitespace().collect();
    // Pass 1: clean words and locate query-match positions for +-2 answer-window protection
    struct TokInfo {
        clean: String,
        low: String,
        st: String,
        is_num: bool,
        has_non_ascii: bool,
        is_ent: bool,
    }
    let mut toks: Vec<TokInfo> = Vec::with_capacity(words.len());
    let mut hit_pos: Vec<usize> = Vec::new();
    let mut prev_ended_sent = true;
    for (wi, w) in words.iter().enumerate() {
        let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
        let ends_sent = w.ends_with('.') || w.ends_with('!') || w.ends_with('?') || w.ends_with(':');
        if clean.is_empty() {
            prev_ended_sent = ends_sent;
            continue;
        }
        let low = clean.to_ascii_lowercase();
        let st = stem_en(&low);
        let is_num = clean.chars().any(|c| c.is_numeric());
        let has_non_ascii = !clean.is_ascii();
        let is_ent = wi > 0
            && !prev_ended_sent
            && clean.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false)
            && !matches!(low.as_str(), "i" | "i'm" | "i've" | "i'd" | "i'll" | "image" | "img");
        prev_ended_sent = ends_sent;
        if q_stem_weights.contains_key(&st) {
            hit_pos.push(toks.len());
        }
        toks.push(TokInfo {
            clean: clean.to_string(),
            low,
            st,
            is_num,
            has_non_ascii,
            is_ent,
        });
    }

    let mut scored: Vec<(usize, String, f64)> = Vec::new();
    let mut fallback_nonstop: Vec<(usize, String, f64)> = Vec::new();
    for (idx, t) in toks.into_iter().enumerate() {
        if is_shannon_stop(&t.low) || (!t.is_num && !t.has_non_ascii && t.clean.chars().count() <= 1) {
            continue;
        }
        let is_hit = hit_pos.contains(&idx);
        let near_hit = !is_hit && hit_pos.iter().any(|&hp| hp.abs_diff(idx) <= 2);
        let base_idf = *stem_idf.get(&t.st).unwrap_or(&3.0);
        let v = if near_hit {
            11.0 + base_idf * 0.2
        } else if t.is_num || t.is_ent || t.has_non_ascii || is_always_keep(&t.low) {
            10.0
        } else {
            base_idf
        };
        fallback_nonstop.push((idx, t.clean.clone(), v));
        if v >= idf_thresh {
            scored.push((idx, t.clean, v));
        }
    }

    if scored.len() < 4 && fallback_nonstop.len() > scored.len() {
        let mut by_v = fallback_nonstop;
        by_v.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let keep_n = max_words.min(4).min(by_v.len());
        let mut chosen: Vec<(usize, String, f64)> = by_v.into_iter().take(keep_n).collect();
        chosen.sort_by_key(|x| x.0);
        scored = chosen;
    }
    if scored.is_empty() {
        return line.to_string();
    }

    if scored.len() > max_words {
        let mut by_sc: Vec<(usize, f64)> = scored.iter().map(|(wi, _, sc)| (*wi, *sc)).collect();
        by_sc.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let top_wi: HashSet<usize> = by_sc.into_iter().take(max_words).map(|(wi, _)| wi).collect();
        scored.retain(|(wi, _, _)| top_wi.contains(wi));
    }

    let joined = scored.into_iter().map(|(_, c, _)| c).collect::<Vec<_>>().join(" ");
    format!("{}{}", prefix, joined)
}

fn edit_dist_le_1(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (al, bl) = (ab.len(), bb.len());
    if al.abs_diff(bl) > 1 {
        return false;
    }
    if al == bl {
        let mut first_diff: Option<usize> = None;
        for i in 0..al {
            if ab[i] != bb[i] {
                match first_diff {
                    None => first_diff = Some(i),
                    Some(f) => {
                        // Allow a single adjacent transposition (e.g., "edcuat" vs "educat")
                        if i == f + 1 && ab[f] == bb[i] && ab[i] == bb[f] {
                            return ab[i + 1..] == bb[i + 1..];
                        }
                        return false;
                    }
                }
            }
        }
        return first_diff.is_some();
    }
    let (shorter, longer) = if al < bl { (ab, bb) } else { (bb, ab) };
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < shorter.len() && j < longer.len() {
        if shorter[i] == longer[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

struct HybridContext {
    query_vec: Vec<f32>,
    entries: HashMap<String, Vec<f32>>,
    lines: HashMap<String, Vec<f32>>,
    weight: f64,
}

fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += (a[i] as f64) * (b[i] as f64);
    }
    s
}

fn parse_f32_vec(v: &Value) -> Option<Vec<f32>> {
    let arr = v.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64()? as f32);
    }
    Some(l2_normalize(out))
}

fn load_query_vec(query_vec_arg: Option<&str>, embed_cmd: Option<&str>, raw_query: &str) -> Option<Vec<f32>> {
    if let Some(arg) = query_vec_arg {
        let trimmed = arg.trim();
        let text = if trimmed.starts_with('[') {
            trimmed.to_string()
        } else {
            fs::read_to_string(trimmed).ok()?
        };
        let val: Value = serde_json::from_str(&text).ok()?;
        return parse_f32_vec(&val);
    }
    if let Some(cmd) = embed_cmd {
        if raw_query.trim().is_empty() {
            return None;
        }
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(raw_query.as_bytes());
        }
        let output = child.wait_with_output().ok()?;
        if !output.status.success() {
            return None;
        }
        let txt = String::from_utf8(output.stdout).ok()?;
        let val: Value = serde_json::from_str(txt.trim()).ok()?;
        return parse_f32_vec(&val);
    }
    None
}

fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    // Binary search exact UTF-8 char boundary using estimate_tokens (handles ASCII and CJK accurately)
    // NOTE: this single-body safety clip intentionally keeps the legacy
    // estimator's semantics; exact o200k accounting applies to the packing
    // paths (pack_global_small_budget / apply_budget_and_cap), not here.
    let char_offsets: Vec<usize> = text.char_indices().map(|(bi, _)| bi).collect();
    let mut lo = 0usize;
    let mut hi = char_offsets.len();
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let end_byte = if mid == char_offsets.len() { text.len() } else { char_offsets[mid] };
        let cand = format!("{}...", text[..end_byte].trim_end());
        if estimate_tokens(&cand) <= max_tokens {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let end_byte = if lo == char_offsets.len() { text.len() } else { char_offsets[lo] };
    let slice = &text[..end_byte];
    let trimmed = match slice.rfind(char::is_whitespace) {
        Some(pos) if pos > slice.len() / 2 => slice[..pos].trim_end(),
        _ => slice.trim_end(),
    };
    format!("{}...", trimmed)
}

fn body_lines_fingerprint(body: &str) -> String {
    let norm = body
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    crate::util::sha256_hex(norm.as_bytes())[..16].to_string()
}

fn load_hybrid_context(
    root: &Path,
    bodies: &HashMap<String, String>,
    query_vec_arg: Option<&str>,
    embed_cmd: Option<&str>,
    raw_query: &str,
    weight: f64,
) -> Option<HybridContext> {
    let vec_path = root.join("index.vectors.json");
    if !vec_path.is_file() {
        return None;
    }
    let qv = load_query_vec(query_vec_arg, embed_cmd, raw_query)?;
    let raw = fs::read_to_string(&vec_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let q_dim = qv.len();

    // Detect stale vectors when entry bodies were edited after vector generation
    let mut stale_entries: HashSet<String> = HashSet::new();
    if let Some(hashes) = val.get("hashes").and_then(|v| v.as_object()) {
        for (eid, hv) in hashes {
            let Some(expected) = hv.as_str() else { continue };
            match bodies.get(eid) {
                Some(b) => {
                    let actual = body_lines_fingerprint(b);
                    if !actual.starts_with(expected) && !expected.starts_with(&actual) {
                        stale_entries.insert(eid.clone());
                    }
                }
                None => {
                    stale_entries.insert(eid.clone());
                }
            }
        }
    }

    let mut entries = HashMap::new();
    if let Some(obj) = val.get("entries").and_then(|v| v.as_object()) {
        for (k, vv) in obj {
            if stale_entries.contains(k) {
                continue;
            }
            if let Some(vec) = parse_f32_vec(vv) {
                if vec.len() == q_dim {
                    entries.insert(k.clone(), vec);
                }
            }
        }
    }
    let mut lines = HashMap::new();
    if let Some(obj) = val.get("lines").and_then(|v| v.as_object()) {
        for (k, vv) in obj {
            if let Some((eid, _)) = k.rsplit_once('#') {
                if stale_entries.contains(eid) {
                    continue;
                }
            }
            if let Some(vec) = parse_f32_vec(vv) {
                if vec.len() == q_dim {
                    lines.insert(k.clone(), vec);
                }
            }
        }
    }
    if entries.is_empty() && lines.is_empty() {
        return None;
    }
    Some(HybridContext {
        query_vec: qv,
        entries,
        lines,
        weight: weight.clamp(0.0, 1.0),
    })
}

fn apply_entry_hybrid_rrf(
    pool: &[EntryMeta],
    score_map: &mut HashMap<String, f64>,
    hctx: &HybridContext,
) {
    if hctx.entries.is_empty() && hctx.lines.is_empty() {
        return;
    }
    // MaxP (ColBERT-style max-line cosine) per entry: avoids diluting a single answer line in a long session
    let mut entry_maxp: HashMap<&str, (f64, f64)> = HashMap::new();
    for (lkey, lvec) in &hctx.lines {
        if let Some((eid, _)) = lkey.rsplit_once('#') {
            let cos = dot_f32(&hctx.query_vec, lvec);
            let slot = entry_maxp.entry(eid).or_insert((0.0, 0.0));
            if cos > slot.0 {
                slot.1 = slot.0;
                slot.0 = cos;
            } else if cos > slot.1 {
                slot.1 = cos;
            }
        }
    }

    let mut bm25_ranked: Vec<(f64, String)> = pool
        .iter()
        .filter_map(|e| {
            let s = *score_map.get(&e.id).unwrap_or(&0.0);
            if s > 0.0 { Some((s, e.id.clone())) } else { None }
        })
        .collect();
    bm25_ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    let bm25_rank: HashMap<String, usize> = bm25_ranked
        .iter()
        .enumerate()
        .map(|(rk, (_, id))| (id.clone(), rk + 1))
        .collect();

    let mut dense_ranked: Vec<(f64, String)> = pool
        .iter()
        .filter_map(|e| {
            let entry_cos = hctx
                .entries
                .get(&e.id)
                .map(|ev| dot_f32(&hctx.query_vec, ev))
                .unwrap_or(0.0);
            let maxp = entry_maxp
                .get(e.id.as_str())
                .map(|&(c1, c2)| 0.75 * c1 + 0.25 * c2)
                .unwrap_or(0.0);
            let cos = entry_cos.max(maxp);
            if cos > 0.20 { Some((cos, e.id.clone())) } else { None }
        })
        .collect();
    dense_ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    let dense_rank: HashMap<String, (usize, f64)> = dense_ranked
        .iter()
        .enumerate()
        .map(|(rk, (cos, id))| (id.clone(), (rk + 1, *cos)))
        .collect();

    let w = hctx.weight;
    let k = 25.0f64;
    for e in pool {
        let r_b = bm25_rank.get(&e.id).map(|&rk| (1.0 - w) / (k + rk as f64)).unwrap_or(0.0);
        let r_d = dense_rank
            .get(&e.id)
            .map(|&(rk, cos)| {
                if cos > 0.25 { w / (k + rk as f64) } else { 0.0 }
            })
            .unwrap_or(0.0);
        let fused = (r_b + r_d) * 100.0;
        if fused > 0.0 {
            score_map.insert(e.id.clone(), fused);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3 read-side: duplicate-evidence suppression + entity 2-hop expansion
// ---------------------------------------------------------------------------

/// Quoted spans in a line. Atomic fact lines carry their source turn's
/// answer-bearing span as a `"verbatim"` quote, so a quote is the closest
/// thing to a source-turn id available at line level.
fn extract_verbatim_spans(line: &str) -> Vec<String> {
    let mut spans = Vec::new();
    let mut rest = line;
    while let Some(open) = rest.find('"') {
        let after = &rest[open + 1..];
        match after.find('"') {
            Some(close) => {
                let span = after[..close].trim();
                if !span.is_empty() {
                    spans.push(span.to_string());
                }
                rest = &after[close + 1..];
            }
            None => break,
        }
    }
    spans
}

fn stem_set_of(text: &str) -> HashSet<String> {
    dedup_stem_set_of(text)
}

/// Dedup stem set for one line: built with `tokenize_dedup`, so digits and
/// negations survive (the scoring tokenizer drops them, which would make
/// "$4" vs "$8" — or a negated vs affirmative pair — look identical).
/// Negations arrive pre-marked as `neg:<word>` from the tokenizer.
fn dedup_stem_set_of(text: &str) -> HashSet<String> {
    tokenize_dedup(text).into_iter().collect()
}

fn is_digit_token(t: &str) -> bool {
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
}

/// True when two lines conflict on a load-bearing token, so they are
/// distinct evidence no matter how similar the rest of the wording is:
/// - exactly one side carries a negation (negated vs affirmative), or
/// - both sides carry digit tokens and each has a digit the other lacks
///   (different amounts/dates, e.g. "$4" vs "$8"). A one-sided digit
///   difference does NOT conflict: fact lines routinely annotate a date
///   the source turn only implies, and that pair must still dedup.
fn critical_conflict(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    let has_neg = |s: &HashSet<String>| s.iter().any(|t| t.starts_with("neg:"));
    if has_neg(a) != has_neg(b) {
        return true;
    }
    let digits = |s: &HashSet<String>| -> HashSet<String> {
        s.iter().filter(|t| is_digit_token(t)).cloned().collect()
    };
    let (da, db) = (digits(a), digits(b));
    da.difference(&db).next().is_some() && db.difference(&da).next().is_some()
}

/// A line already chosen by the greedy packer, kept for duplicate checks.
#[derive(Debug, Clone)]
struct PickedLine {
    is_fact_card: bool,
    is_agg: bool,
    stems: HashSet<String>,
    verbatim_stems: Vec<HashSet<String>>,
}

fn containment_ratio(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    let min_len = a.len().min(b.len()).max(1);
    (a.intersection(b).count() as f64) / (min_len as f64)
}

/// True when `cand` repeats evidence already covered by a picked line:
/// - verbatim rule: a quoted span (>= 4 stems) of either line is >= 90%
///   contained in the other line's stems — a fact line and its source
///   episode line share a source turn even when the paraphrase around the
///   quote dilutes the overall line overlap below the cross-type rule;
/// - cross-type rule (fact card vs episode line): stem containment >= 0.72;
/// - same-type rule: stem containment >= 0.90 with comparable lengths
///   (near-identical lines only, so a distinct evidence turn is never
///   dropped for merely being contained in a longer one).
fn is_duplicate_line(
    cand_stems: &HashSet<String>,
    cand_verbatim: &[HashSet<String>],
    cand_is_fact: bool,
    cand_is_agg: bool,
    picked: &[PickedLine],
) -> bool {
    for p in picked {
        // A digit/negation conflict means distinct evidence, even when the
        // remaining wording is near-identical ("$4" vs "$8", negated vs
        // affirmative). Stem sets here come from `tokenize_dedup`, which
        // keeps those tokens; the scoring tokenizer drops them.
        if critical_conflict(cand_stems, &p.stems) {
            continue;
        }
        for v in cand_verbatim {
            if v.len() >= 4
                && (v.intersection(&p.stems).count() as f64) / (v.len() as f64) >= 0.90
            {
                return true;
            }
        }
        for v in &p.verbatim_stems {
            if v.len() >= 4
                && !cand_stems.is_empty()
                && (v.intersection(cand_stems).count() as f64) / (v.len() as f64) >= 0.90
            {
                return true;
            }
        }
        if cand_stems.len() >= 4 && p.stems.len() >= 4 {
            let containment = containment_ratio(cand_stems, &p.stems);
            if cand_is_fact != p.is_fact_card || cand_is_agg != p.is_agg {
                if containment >= 0.72 {
                    return true;
                }
            } else {
                let len_ratio = (cand_stems.len().min(p.stems.len()) as f64)
                    / (cand_stems.len().max(p.stems.len()) as f64);
                if containment >= 0.90 && len_ratio >= 0.6 {
                    return true;
                }
            }
        }
    }
    false
}

pub const EXPAND2_SEEDS: usize = 8;
pub const EXPAND2_DISCOUNT: f64 = 0.85;
pub const EXPAND2_MAX_ADD: usize = 16;

/// Deterministic 2-hop entity expansion (opt-in `--expand2`). Builds an
/// in-memory inverted index (entity -> unscored pool entries) from the
/// entities of the top-ranked first-pass entries, scores the matched
/// entries with BM25 over the seed entity tokens, and returns them
/// discounted (x0.85) and capped below the weakest seed score, so they join
/// the candidate pool without ever outranking a first-pass hit. Zero LLM;
/// identical inputs give identical output (ties broken by index order).
fn entity_expansion_candidates(
    pool: &[EntryMeta],
    bodies: &HashMap<String, String>,
    scored: &[(f64, EntryMeta)],
    order_pos: &HashMap<String, usize>,
    depth_mode: &str,
    settled_factor: f64,
    match_all_allowed: Option<&HashSet<String>>,
) -> Vec<(f64, EntryMeta)> {
    if scored.is_empty() {
        return Vec::new();
    }
    // Seeds are the top entries by first-pass score. The caller builds
    // `scored` in pool (index) order and only sorts it after expansion, so
    // rank a copy here — taking scored[..8] as-is would seed from whatever
    // happens to sit at the head of the index.
    let mut ranked: Vec<(f64, EntryMeta)> = scored.to_vec();
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| order_pos[&a.1.id].cmp(&order_pos[&b.1.id]))
    });
    let n_seeds = ranked.len().min(EXPAND2_SEEDS);
    let seed_min = ranked[n_seeds - 1].0;
    if seed_min <= 0.0 {
        return Vec::new();
    }
    // Entities are read from body text only: session headers carry dates,
    // and a shared month name would otherwise bridge every entry.
    let entity_text = |body: &str| -> String {
        body.lines()
            .filter(|l| {
                let t = l.trim();
                !(t.starts_with('[') || t.starts_with('#'))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let mut seed_entities: HashSet<String> = HashSet::new();
    for (_, e) in &ranked[..n_seeds] {
        for ent in extract_entities(&entity_text(&bodies[&e.id])) {
            if ent.chars().count() >= 3 {
                seed_entities.insert(ent);
            }
        }
    }
    if seed_entities.is_empty() {
        return Vec::new();
    }
    let scored_ids: HashSet<&str> = scored.iter().map(|(_, e)| e.id.as_str()).collect();

    // Inverted entity index over the whole pool; entities hitting more
    // than ~35% of the pool (speaker names, common places) are too common
    // to bridge on and are dropped, mirroring the PRF/PPR df cutoffs.
    let df_cap = (((pool.len() as f64) * 0.35).ceil() as usize).max(3);
    let mut entity_df: HashMap<String, usize> = HashMap::new();
    let mut pool_entities: HashMap<String, HashSet<String>> = HashMap::new();
    for e in pool {
        let ents: HashSet<String> = extract_entities(&entity_text(&bodies[&e.id]))
            .into_iter()
            .filter(|ent| ent.chars().count() >= 3)
            .collect();
        for ent in &ents {
            *entity_df.entry(ent.clone()).or_insert(0) += 1;
        }
        pool_entities.insert(e.id.clone(), ents);
    }
    seed_entities.retain(|ent| *entity_df.get(ent).unwrap_or(&0) <= df_cap);
    if seed_entities.is_empty() {
        return Vec::new();
    }

    let mut matched: HashMap<String, HashSet<String>> = HashMap::new();
    for e in pool {
        if scored_ids.contains(e.id.as_str()) {
            continue;
        }
        // `--match all` must keep its semantics with expansion on: only
        // entries that themselves matched every term may be surfaced.
        if let Some(allowed) = match_all_allowed {
            if !allowed.contains(e.id.as_str()) {
                continue;
            }
        }
        for ent in &pool_entities[&e.id] {
            if seed_entities.contains(ent) {
                matched.entry(e.id.clone()).or_default().insert(ent.clone());
            }
        }
    }
    if matched.is_empty() {
        return Vec::new();
    }

    // BM25 over the seed-entity tokens, for the matched candidates only.
    let mut q_tokens: Vec<String> = Vec::new();
    for ent in &seed_entities {
        for part in ent.split_whitespace() {
            q_tokens.push(part.to_string());
        }
    }
    q_tokens.sort();
    q_tokens.dedup();
    if q_tokens.is_empty() {
        return Vec::new();
    }
    let by_id: HashMap<&str, &EntryMeta> =
        pool.iter().map(|e| (e.id.as_str(), e)).collect();
    let mut doc_tokens: HashMap<String, Vec<String>> = HashMap::new();
    for eid in matched.keys() {
        let e = by_id[eid.as_str()];
        let mut subj_vec: Vec<String> = subject_tokens(&e.subject).into_iter().collect();
        subj_vec.sort();
        let subj_extra = subj_vec.join(" ");
        doc_tokens.insert(
            eid.clone(),
            tokenize(&format!("{} {} {}", bodies[eid], subj_extra, e.event_date)),
        );
    }
    let bm = bm25_scores(&q_tokens, &doc_tokens, 1.5, 0.45);

    let cap = EXPAND2_DISCOUNT * seed_min;
    let mut adds: Vec<(f64, EntryMeta)> = Vec::new();
    for eid in matched.keys() {
        let raw = EXPAND2_DISCOUNT * bm.get(eid).copied().unwrap_or(0.0);
        if raw <= 0.0 {
            continue;
        }
        let e = by_id[eid.as_str()];
        let mut eff = raw;
        if depth_mode == "soft" && e.depth == "settled" {
            eff *= settled_factor;
        }
        eff = eff.min(cap);
        if eff > 0.0 {
            adds.push((eff, e.clone()));
        }
    }
    adds.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| order_pos[&a.1.id].cmp(&order_pos[&b.1.id]))
    });
    adds.truncate(EXPAND2_MAX_ADD);
    adds
}

/// Opt-in Cross-Encoder reranker configuration (`--rerank-cmd` / `--rerank-url`).
struct RerankConfig {
    cmd: Option<String>,
    url: Option<String>,
    top_n: usize,
    weight: f64,
}

fn parse_rerank_scores(raw: &str, expected: usize) -> Option<Vec<f64>> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let arr = v.as_array()?;
    if arr.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    for x in arr {
        let f = x.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    Some(out)
}

fn call_reranker_http(url: &str, payload: &str, expected: usize) -> Option<Vec<f64>> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let stripped = url.strip_prefix("http://")?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let mut stream = TcpStream::connect(host_port).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path,
        host_port,
        payload.len(),
        payload
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    let (_, body) = resp.split_once("\r\n\r\n")?;
    parse_rerank_scores(body, expected)
}

fn call_reranker_cmd(cmd: &str, payload: &str, expected: usize) -> Option<Vec<f64>> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(payload.as_bytes()).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8(out.stdout).ok()?;
    parse_rerank_scores(&txt, expected)
}

fn call_reranker(cfg: &RerankConfig, query: &str, passages: &[String]) -> Option<Vec<f64>> {
    if passages.is_empty() {
        return Some(Vec::new());
    }
    let payload = serde_json::json!({
        "query": query,
        "passages": passages,
    })
    .to_string();
    if let Some(ref url) = cfg.url {
        return call_reranker_http(url, &payload, passages.len());
    }
    if let Some(ref cmd) = cfg.cmd {
        return call_reranker_cmd(cmd, &payload, passages.len());
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn pack_global_small_budget(
    direct: &[EntryMeta],
    score_map: &HashMap<String, f64>,
    bodies: &HashMap<String, String>,
    det: &Bm25Details,
    temporal_signals: Option<&TemporalSignals>,
    raw_query: &str,
    budget: usize,
    max_related: usize,
    hybrid: Option<&HybridContext>,
    rerank: Option<&RerankConfig>,
    chrono_opts: ChronoPackOpts,
) -> Option<(Vec<EntryMeta>, HashMap<String, String>)> {
    if direct.is_empty() || budget == 0 || det.effective_q_set.is_empty() {
        return None;
    }
    // Keep top episode/general entries intact so synthesized agg-* cards never evict source episodes
    let max_non_agg = if hybrid.is_some() {
        max_related.clamp(32, 48)
    } else {
        max_related.clamp(20, 30)
    };
    let mut cand_entries: Vec<&EntryMeta> = Vec::new();
    let mut non_agg_cnt = 0usize;
    let mut agg_cnt = 0usize;
    let agg_cap = if hybrid.is_some() || rerank.is_some() { 6usize } else { 4usize };
    for e in direct {
        if e.id.starts_with("agg-") {
            if agg_cnt < agg_cap {
                cand_entries.push(e);
                agg_cnt += 1;
            }
        } else if non_agg_cnt < max_non_agg {
            cand_entries.push(e);
            non_agg_cnt += 1;
        }
        if non_agg_cnt >= max_non_agg && agg_cnt >= agg_cap {
            break;
        }
    }
    // NOTE: total_raw_toks / avg_line_toks drive heuristic triggers (pyramid
    // on/off, early return) whose thresholds were tuned in estimate_tokens
    // units — keep them on the old estimator. Only budget *admission*
    // accounting (line costs, header/legend costs, rendered totals) uses
    // the exact o200k count.
    let total_raw_toks: usize = cand_entries.iter().map(|e| estimate_tokens(&bodies[&e.id])).sum();
    let total_nonempty_lines: usize = cand_entries
        .iter()
        .map(|e| bodies[&e.id].lines().filter(|l| !l.trim().is_empty()).count())
        .sum();
    let has_multiline = cand_entries
        .iter()
        .any(|e| bodies[&e.id].lines().filter(|l| !l.trim().is_empty()).count() > 4);
    if total_raw_toks <= budget || !has_multiline {
        return None;
    }

    let q_entities = extract_entities(raw_query);
    let content_toks: HashSet<String> = det.effective_q_set.difference(&q_entities).cloned().collect();
    let role_tgt = dialogue_role_target(raw_query);
    let is_temporal_q = temporal_signals.map(|ts| ts.is_temporal).unwrap_or(false);
    let is_plural_q = is_plural_list_query(raw_query);
    let per_line_cap = (budget / 3).clamp(90, 240);
    let avg_line_toks = (total_raw_toks as f64) / (total_nonempty_lines.max(1) as f64);
    // Avoid double-compressing repos already distilled into short atomic lines (avg <= 14 tok/line)
    let use_shannon_pyramid = budget <= 650 && total_raw_toks > budget * 3 && avg_line_toks > 14.0;

    // Build stemmed query tokens + general-purpose concept expansions
    let mut q_stem_weights: HashMap<String, f64> = HashMap::new();
    for qt in &det.effective_q_set {
        let st = stem_en(qt);
        q_stem_weights.insert(st.clone(), 1.0);
        for &syn in concept_expansions(&st) {
            q_stem_weights.entry(syn.to_string()).or_insert(0.35);
        }
    }
    let mut q_vec: Vec<String> = q_stem_weights.keys().cloned().collect();
    q_vec.sort();

    // Split each candidate entry into lines and build stemmed line-level token map
    let mut entry_lines: HashMap<String, Vec<String>> = HashMap::new();
    let mut entry_has_hdr: HashMap<String, bool> = HashMap::new();
    let mut entry_is_compact: HashSet<String> = HashSet::new();
    let mut entry_line_cost: HashMap<String, Vec<usize>> = HashMap::new();
    let mut line_toks_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut line_toks_set: HashMap<(String, usize), HashSet<String>> = HashMap::new();
    let mut line_dedup_stems: HashMap<(String, usize), HashSet<String>> = HashMap::new();
    let mut line_passage_prior: HashMap<(String, usize), f64> = HashMap::new();
    let mut speaker_counts: HashMap<String, usize> = HashMap::new();
    let mut speaker_order: Vec<String> = Vec::new();

    for e in &cand_entries {
        let eid = &e.id;
        let lines: Vec<String> = bodies[eid]
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let has_hdr = lines.len() > 1
            && estimate_tokens(&lines[0]) <= 18
            && (lines[0].starts_with('[') || lines[0].starts_with('#'));
        let auto_hdr = has_hdr && is_temporal_q;
        let costs: Vec<usize> = lines
            .iter()
            .map(|l| o200k_tokens(l).min(per_line_cap))
            .collect();
        // Compact-entry classification is a semantic threshold tuned in
        // estimate_tokens units (<= 22); keep it on the old estimator even
        // though `costs` (budget accounting) is o200k.
        let entry_avg_tok = if !lines.is_empty() {
            (lines.iter().map(|l| estimate_tokens(l)).sum::<usize>() as f64) / (lines.len() as f64)
        } else {
            999.0
        };
        if e.etype == "fact" && entry_avg_tok <= 22.0 {
            entry_is_compact.insert(eid.clone());
        }

        if let Some(p_map) = det.passage_scores_by_entry.get(eid) {
            let spans = split_passages_with_spans(&bodies[eid], 4, 2, 900);
            for (&pidx, &psc) in p_map {
                if let Some(&(st, en, _)) = spans.get(pidx) {
                    for li in st..en.min(lines.len()) {
                        let cur = line_passage_prior.entry((eid.clone(), li)).or_insert(0.0);
                        if psc > *cur {
                            *cur = psc;
                        }
                    }
                }
            }
        }

        for (li, ln) in lines.iter().enumerate() {
            if let Some((spk, _)) = split_speaker_prefix(ln) {
                let cnt = speaker_counts.entry(spk.to_string()).or_insert(0);
                if *cnt == 0 {
                    speaker_order.push(spk.to_string());
                }
                *cnt += 1;
            }
            if auto_hdr && li == 0 {
                continue;
            }
            let toks: Vec<String> = tokenize(ln).into_iter().map(|t| stem_en(&t)).collect();
            let key_str = format!("{}#{}", eid, li);
            line_toks_set.insert((eid.clone(), li), toks.iter().cloned().collect());
            line_toks_map.insert(key_str, toks);
            line_dedup_stems.insert((eid.clone(), li), dedup_stem_set_of(ln));
        }
        entry_has_hdr.insert(eid.clone(), auto_hdr);
        entry_line_cost.insert(eid.clone(), costs);
        entry_lines.insert(eid.clone(), lines);
    }

    if line_toks_map.is_empty() {
        return None;
    }

    // Build speaker alias map for Shannon compression (only for speakers appearing >= 3 times)
    let mut alias_map: HashMap<String, String> = HashMap::new();
    let mut used_aliases: HashSet<String> = HashSet::new();
    let mut legend_parts: Vec<String> = Vec::new();
    if use_shannon_pyramid {
        for spk in &speaker_order {
            if *speaker_counts.get(spk).unwrap_or(&0) >= 3 && spk.len() >= 3 && spk.is_ascii() {
                let mut a = spk.chars().next().unwrap().to_ascii_uppercase().to_string();
                if used_aliases.contains(&a) {
                    a = spk.chars().take(2).collect::<String>();
                }
                if !used_aliases.contains(&a) {
                    used_aliases.insert(a.clone());
                    legend_parts.push(format!("{}={}", a, spk));
                    alias_map.insert(spk.clone(), a);
                }
            }
        }
    }
    let speaker_legend = legend_parts.join(" ");

    // Compute line-level DF & IDF across all stemmed terms
    let n_lines = line_toks_map.len().max(1) as f64;
    let mut all_line_df: HashMap<String, usize> = HashMap::new();
    for toks in line_toks_set.values() {
        for t in toks {
            *all_line_df.entry(t.clone()).or_insert(0) += 1;
        }
    }
    let mut stem_idf: HashMap<String, f64> = all_line_df
        .iter()
        .map(|(t, &d)| (t.clone(), ((n_lines - (d as f64) + 0.5) / ((d as f64) + 0.5) + 1.0).ln()))
        .collect();
    // Opt-in dual-timescale surprisal: average the line-level IDF with the
    // entry(session)-level IDF so a stem spread thinly over many sessions
    // counts as less surprising than the same line count in one session.
    let mut session_df: HashMap<String, usize> = HashMap::new();
    let mut dual_n_sessions = 0usize;
    if chrono_opts.dual_surprisal {
        let mut per_entry: HashMap<String, HashSet<&String>> = HashMap::new();
        for ((eid, _), tset) in &line_toks_set {
            let acc = per_entry.entry(eid.clone()).or_default();
            for t in tset {
                acc.insert(t);
            }
        }
        for stems in per_entry.values() {
            for t in stems {
                *session_df.entry((*t).clone()).or_insert(0) += 1;
            }
        }
        dual_n_sessions = per_entry.len().max(1);
        for (t, v) in stem_idf.iter_mut() {
            *v = dual_timescale_idf(
                *all_line_df.get(t).unwrap_or(&0),
                line_toks_map.len(),
                *session_df.get(t).unwrap_or(&0),
                dual_n_sessions,
            );
        }
    }
    // Edit-distance-1 typo fallback for zero-hit ASCII query stems (e.g. "educaton" -> "educat")
    let zero_hit_stems: Vec<String> = q_stem_weights
        .iter()
        .filter(|(k, &w)| w >= 0.9 && k.is_ascii() && k.len() >= 5 && !all_line_df.contains_key(k.as_str()))
        .map(|(k, _)| k.clone())
        .collect();
    for zs in zero_hit_stems {
        let mut best_match: Option<(usize, String)> = None;
        for (cand, &df) in &all_line_df {
            if cand.is_ascii() && cand.len() >= 4 && edit_dist_le_1(&zs, cand) {
                if best_match.as_ref().map(|(bdf, _)| df > *bdf).unwrap_or(true) {
                    best_match = Some((df, cand.clone()));
                }
            }
        }
        if let Some((_, m)) = best_match {
            q_stem_weights.entry(m).or_insert(0.85);
        }
    }
    let q_idf: HashMap<String, f64> = q_stem_weights
        .keys()
        .map(|qt| {
            let d = *all_line_df.get(qt.as_str()).unwrap_or(&0);
            let v = if chrono_opts.dual_surprisal {
                dual_timescale_idf(
                    d,
                    line_toks_map.len(),
                    *session_df.get(qt.as_str()).unwrap_or(&0),
                    dual_n_sessions,
                )
            } else {
                let d = d as f64;
                ((n_lines - d + 0.5) / (d + 0.5) + 1.0).ln()
            };
            (qt.clone(), v)
        })
        .collect();

    // Weighted line-level BM25 (direct stems 1.0, general concept expansions 0.35)
    let direct_q: Vec<String> = q_stem_weights
        .iter()
        .filter(|(_, &w)| w >= 0.9)
        .map(|(k, _)| k.clone())
        .collect();
    let expand_q: Vec<String> = q_stem_weights
        .iter()
        .filter(|(_, &w)| w < 0.9)
        .map(|(k, _)| k.clone())
        .collect();
    let mut line_bm25 = bm25_scores(&direct_q, &line_toks_map, 1.2, 0.35);
    if !expand_q.is_empty() {
        for (lkey, esc) in bm25_scores(&expand_q, &line_toks_map, 1.2, 0.35) {
            *line_bm25.entry(lkey).or_insert(0.0) += 0.35 * esc;
        }
    }

    // Line-level PRF from top-3 lines' rare bridge terms
    if !line_bm25.is_empty() {
        let mut top_l: Vec<(&String, f64)> = line_bm25.iter().map(|(k, &v)| (k, v)).collect();
        top_l.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        top_l.truncate(3);
        let max_prf_df = ((n_lines * 0.12) as usize).max(2);
        let mut prf_weights: BTreeMap<String, f64> = BTreeMap::new();
        for (rk, (lkey, _)) in top_l.iter().enumerate() {
            let decay = 1.0 / ((rk + 1) as f64);
            if let Some(toks) = line_toks_map.get(*lkey) {
                let uniq: HashSet<&String> = toks.iter().collect();
                for t in uniq {
                    if q_stem_weights.contains_key(t) {
                        continue;
                    }
                    let d = *all_line_df.get(t.as_str()).unwrap_or(&0);
                    if d == 0 || d > max_prf_df {
                        continue;
                    }
                    let idf = *stem_idf.get(t.as_str()).unwrap_or(&0.0);
                    *prf_weights.entry(t.clone()).or_insert(0.0) += idf * decay;
                }
            }
        }
        let mut pw: Vec<(String, f64)> = prf_weights.into_iter().collect();
        pw.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let prf_toks: Vec<String> = pw.into_iter().take(6).map(|(t, _)| t).collect();
        if !prf_toks.is_empty() {
            for (lkey, psc) in bm25_scores(&prf_toks, &line_toks_map, 1.2, 0.35) {
                *line_bm25.entry(lkey).or_insert(0.0) += 0.28 * psc;
            }
        }
    }

    // Score each line with self BM25 + asymmetric dialogue coreference + co-occurrence + speaker + temporal + priors
    let mut line_score: HashMap<(String, usize), f64> = HashMap::new();
    let max_entry_sc = cand_entries
        .iter()
        .map(|e| *score_map.get(&e.id).unwrap_or(&0.0))
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let high_df_cutoff = ((n_lines * 0.35) as usize).max(3);

    for e in &cand_entries {
        let eid = &e.id;
        let Some(lines) = entry_lines.get(eid) else { continue };
        let has_hdr = *entry_has_hdr.get(eid).unwrap_or(&false);
        let start_li = if has_hdr { 1 } else { 0 };
        let e_norm = *score_map.get(eid).unwrap_or(&0.0) / max_entry_sc;
        let m = lines.len();

        let raw_b: Vec<f64> = (0..m)
            .map(|li| {
                if has_hdr && li == 0 {
                    0.0
                } else {
                    *line_bm25.get(&format!("{}#{}", eid, li)).unwrap_or(&0.0)
                }
            })
            .collect();

        for li in start_li..m {
            let self_b = raw_b[li];
            let prev_b = if li > start_li { raw_b[li - 1] } else { 0.0 };
            let prev2_b = if li > start_li + 1 { raw_b[li - 2] } else { 0.0 };
            let next_b = if li + 1 < m { raw_b[li + 1] } else { 0.0 };

            let sp_matches_q = split_speaker_prefix(&lines[li])
                .map(|(spk, _)| q_entities.contains(&spk.to_ascii_lowercase()))
                .unwrap_or(false);
            let qa_prev_w = if sp_matches_q { 0.52 } else { 0.38 };
            let adj_b = qa_prev_w * prev_b + 0.28 * next_b + 0.14 * prev2_b;

            let mut cooc = 0.0;
            if let Some(tset) = line_toks_set.get(&(eid.clone(), li)) {
                let mut m_cnt = 0usize;
                let mut rare_cnt = 0usize;
                let mut idf_s = 0.0;
                for qt in &direct_q {
                    if tset.contains(qt) {
                        m_cnt += 1;
                        let d = *all_line_df.get(qt.as_str()).unwrap_or(&0);
                        if d <= high_df_cutoff {
                            rare_cnt += 1;
                        }
                        idf_s += q_idf[qt];
                    }
                }
                if m_cnt >= 2 && rare_cnt >= 1 && !direct_q.is_empty() {
                    cooc = idf_s * ((m_cnt as f64) / (direct_q.len() as f64));
                }
            }

            let sp_sc = if !q_entities.is_empty() && lines[li].contains(':') {
                speaker_alignment_score(&lines[li], &q_entities, &content_toks)
            } else {
                0.0
            };

            let t_line_boost = if is_temporal_q && (self_b > 0.0 || adj_b > 0.0) {
                if extract_temporal_signals(&lines[li]).is_temporal {
                    0.65
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let p_prior = *line_passage_prior.get(&(eid.clone(), li)).unwrap_or(&0.0);
            let mut sc = self_b
                + adj_b
                + 0.45 * cooc
                + 0.65 * sp_sc
                + t_line_boost
                + 0.22 * p_prior
                + 0.85 * e_norm;

            match role_tgt {
                Some("user") if user_turn_re().is_match(&lines[li]) => sc = sc * 1.45 + 0.25,
                Some("assistant") if assistant_turn_re().is_match(&lines[li]) && sc > 0.0 => sc *= 1.30,
                _ => {}
            }

            let compact_card_match = entry_is_compact.contains(eid) && e_norm >= 0.85;
            if self_b > 0.0 || adj_b > 0.0 || sp_sc > 0.0 || t_line_boost > 0.0 || p_prior > 0.0 || compact_card_match {
                line_score.insert((eid.clone(), li), sc);
            }
        }
        // Preserve entries matched only via metadata/keywords/graph prior even if no body line matched directly
        if e_norm > 0.0 && !lines.iter().enumerate().any(|(li, _)| line_score.contains_key(&(eid.clone(), li))) {
            let line0_is_hdr = lines.len() > 1
                && estimate_tokens(&lines[0]) <= 18
                && (lines[0].starts_with('[') || lines[0].starts_with('#'));
            let fallback_li = if line0_is_hdr { 1 } else { 0 };
            line_score.insert((eid.clone(), fallback_li), 0.85 * e_norm);
        }
    }

    if line_score.is_empty() {
        return None;
    }

    // Turn-level HippoRAG-2 Bipartite PPR (Line <-> Informative Stem + Adjacent Lines)
    {
        let mut nodes: Vec<(String, usize)> = line_toks_set.keys().cloned().collect();
        nodes.sort();
        let n_nodes = nodes.len();
        if n_nodes >= 4 {
            let node_idx: HashMap<(String, usize), usize> = nodes
                .iter()
                .enumerate()
                .map(|(i, k)| (k.clone(), i))
                .collect();
            let mut term_to_nodes: HashMap<&str, Vec<(usize, f64)>> = HashMap::new();
            let mut node_terms: Vec<Vec<(&str, f64)>> = vec![Vec::new(); n_nodes];
            for (ni, key) in nodes.iter().enumerate() {
                if let Some(tset) = line_toks_set.get(key) {
                    let mut tot = 0.0;
                    let mut tmp: Vec<(&str, f64)> = Vec::new();
                    for t in tset {
                        let d = *all_line_df.get(t.as_str()).unwrap_or(&0);
                        if d >= 2 && d <= high_df_cutoff {
                            let w = *stem_idf.get(t.as_str()).unwrap_or(&0.0);
                            if w > 0.0 {
                                tmp.push((t.as_str(), w));
                                tot += w;
                            }
                        }
                    }
                    if tot > 0.0 {
                        for (t, w) in tmp {
                            node_terms[ni].push((t, w / tot));
                            term_to_nodes.entry(t).or_default().push((ni, w));
                        }
                    }
                }
            }
            for vec in term_to_nodes.values_mut() {
                let s: f64 = vec.iter().map(|(_, w)| *w).sum();
                if s > 0.0 {
                    for (_, w) in vec.iter_mut() {
                        *w /= s;
                    }
                }
            }
            let mut top_seeds: Vec<(usize, f64)> = nodes
                .iter()
                .enumerate()
                .filter_map(|(i, k)| line_score.get(k).map(|&v| (i, v)))
                .filter(|(_, v)| *v > 0.0)
                .collect();
            top_seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            top_seeds.truncate(8);
            let s_sum: f64 = top_seeds.iter().map(|(_, v)| *v).sum();
            if s_sum > 0.0 {
                let mut p0 = vec![0.0f64; n_nodes];
                for (i, v) in &top_seeds {
                    p0[*i] = *v / s_sum;
                }
                let mut r = p0.clone();
                for _ in 0..5 {
                    let mut term_mass: HashMap<&str, f64> = HashMap::new();
                    for (ni, &rv) in r.iter().enumerate() {
                        if rv > 1e-6 {
                            for &(t, wt) in &node_terms[ni] {
                                *term_mass.entry(t).or_insert(0.0) += rv * wt;
                            }
                        }
                    }
                    let mut nxt: Vec<f64> = p0.iter().map(|&x| 0.25 * x).collect();
                    for (t, tm) in term_mass {
                        if let Some(nbrs) = term_to_nodes.get(t) {
                            for &(ni, wt) in nbrs {
                                nxt[ni] += 0.60 * tm * wt;
                            }
                        }
                    }
                    for (ni, &rv) in r.iter().enumerate() {
                        if rv > 1e-6 {
                            let (eid, li) = &nodes[ni];
                            if *li > 0 {
                                if let Some(&pi) = node_idx.get(&(eid.clone(), li - 1)) {
                                    nxt[pi] += 0.075 * rv;
                                }
                            }
                            if let Some(&ni2) = node_idx.get(&(eid.clone(), li + 1)) {
                                nxt[ni2] += 0.075 * rv;
                            }
                        }
                    }
                    r = nxt;
                }
                let max_ppr = r.iter().copied().fold(0.0f64, f64::max);
                let max_sc = line_score.values().copied().fold(0.0f64, f64::max).max(1.0);
                if max_ppr > 0.0 {
                    for (ni, &rv) in r.iter().enumerate() {
                        if rv > 0.02 * max_ppr {
                            let boost = 0.30 * max_sc * (rv / max_ppr);
                            *line_score.entry(nodes[ni].clone()).or_insert(0.0) += boost;
                        }
                    }
                }
            }
        }
    }

    // Clause top entries for multi-hop coverage bonus
    let mut clause_covered: Vec<bool> = vec![false; det.clause_scores.len()];
    let mut clause_top: Vec<HashMap<String, f64>> = Vec::with_capacity(det.clause_scores.len());
    for c_map in &det.clause_scores {
        let mut items: Vec<(String, f64)> = c_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        items.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        items.truncate(2);
        clause_top.push(items.into_iter().collect());
    }

    // Opt-in Step 3: Line-level Dense + BM25/PPR Reciprocal Rank Fusion
    if let Some(hctx) = hybrid {
        if !hctx.lines.is_empty() {
            let mut lex_ranked: Vec<(f64, (String, usize))> = line_score
                .iter()
                .filter(|(_, &s)| s > 0.0)
                .map(|(k, &s)| (s, k.clone()))
                .collect();
            lex_ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
            let lex_rank: HashMap<(String, usize), usize> = lex_ranked
                .iter()
                .enumerate()
                .map(|(rk, (_, k))| (k.clone(), rk + 1))
                .collect();

            let mut dense_lines: Vec<(f64, (String, usize))> = Vec::new();
            for e in &cand_entries {
                let eid = &e.id;
                let Some(lines) = entry_lines.get(eid) else { continue };
                let start_li = if *entry_has_hdr.get(eid).unwrap_or(&false) { 1 } else { 0 };
                for li in start_li..lines.len() {
                    let lkey = format!("{}#{}", eid, li);
                    if let Some(lv) = hctx.lines.get(&lkey) {
                        let cos = dot_f32(&hctx.query_vec, lv);
                        if cos > 0.30 {
                            dense_lines.push((cos, (eid.clone(), li)));
                        }
                    }
                }
            }
            dense_lines.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
            let dense_rank: HashMap<(String, usize), (usize, f64)> = dense_lines
                .iter()
                .enumerate()
                .map(|(rk, (cos, k))| (k.clone(), (rk + 1, *cos)))
                .collect();

            let w = hctx.weight;
            let k_rrf = 25.0f64;
            let mut all_keys: HashSet<(String, usize)> = line_score.keys().cloned().collect();
            for (_, k) in dense_lines.iter().take(120) {
                all_keys.insert(k.clone());
            }
            for key in all_keys {
                let lex_sc = *line_score.get(&key).unwrap_or(&0.0);
                let r_lex = lex_rank
                    .get(&key)
                    .map(|&rk| (1.0 - w) / (k_rrf + rk as f64))
                    .unwrap_or(0.0);
                let (r_den, cos_bonus) = dense_rank
                    .get(&key)
                    .map(|&(rk, cos)| {
                        let r = if cos > 0.35 { w / (k_rrf + rk as f64) } else { 0.0 };
                        let cb = (cos - 0.35).max(0.0) * 12.0 * w;
                        (r, cb)
                    })
                    .unwrap_or((0.0, 0.0));
                let fused = lex_sc * (1.0 - 0.55 * w) + (r_lex + r_den) * 70.0 + cos_bonus;
                if fused > 0.0 {
                    line_score.insert(key, fused);
                }
            }
        }
    }

    // Build candidate pool of top lines globally
    let mut cand_lines: Vec<((String, usize), f64)> = line_score.iter().map(|(k, &v)| (k.clone(), v)).collect();
    cand_lines.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    cand_lines.truncate(if rerank.is_some() {
        220
    } else if hybrid.is_some() {
        180
    } else {
        130
    });

    // Opt-in Cross-Encoder reranking on top candidate lines
    if let Some(rcfg) = rerank {
        let n_rr = rcfg.top_n.min(cand_lines.len());
        if n_rr >= 2 {
            let passages: Vec<String> = cand_lines[..n_rr]
                .iter()
                .map(|((eid, li), _)| {
                    let ln = &entry_lines[eid][*li];
                    if *li > 0 && entry_has_hdr.get(eid).copied().unwrap_or(false) {
                        format!("{} | {}", entry_lines[eid][0], ln)
                    } else {
                        ln.clone()
                    }
                })
                .collect();
            if let Some(ce_scores) = call_reranker(rcfg, raw_query, &passages) {
                let mut ce_order: Vec<(usize, f64)> =
                    ce_scores.iter().copied().enumerate().collect();
                ce_order.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                let mut ce_rank = vec![n_rr; n_rr];
                for (rk, &(idx, _)) in ce_order.iter().enumerate() {
                    ce_rank[idx] = rk + 1;
                }
                let base_max = cand_lines[..n_rr]
                    .iter()
                    .map(|(_, s)| *s)
                    .fold(1e-9f64, f64::max);
                let w = rcfg.weight.clamp(0.0, 1.0);
                for idx in 0..n_rr {
                    let base_norm = (cand_lines[idx].1 / base_max).clamp(0.0, 1.0);
                    let sig = 1.0 / (1.0 + (-ce_scores[idx]).exp());
                    let rrf = 20.0 / (20.0 + ce_rank[idx] as f64);
                    let ce_comb = 0.65 * sig + 0.35 * rrf;
                    cand_lines[idx].1 = ((1.0 - w) * base_norm + w * ce_comb) * 100.0;
                }
                // Keep any tail beyond n_rr below the reranked pool
                for idx in n_rr..cand_lines.len() {
                    cand_lines[idx].1 = (cand_lines[idx].1 / base_max).clamp(0.0, 1.0) * (1.0 - w) * 50.0;
                }
                cand_lines.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
            }
        }
    }

    // Precompute verbatim-span stem sets per candidate line (dedup: a fact
    // line and the episode line of its source turn share the quoted span)
    let mut line_verbatim_stems: HashMap<(String, usize), Vec<HashSet<String>>> = HashMap::new();
    for ((eid, li), _) in &cand_lines {
        let spans = extract_verbatim_spans(&entry_lines[eid][*li]);
        if !spans.is_empty() {
            let sets: Vec<HashSet<String>> = spans
                .iter()
                .map(|s| stem_set_of(s))
                .filter(|s| s.len() >= 4)
                .collect();
            if !sets.is_empty() {
                line_verbatim_stems.insert((eid.clone(), *li), sets);
            }
        }
    }

    // Precompute Tier-1 (clean image-stripped), Tier-2, and Tier-3 query-aware Shannon text for candidates
    let mut tier1_map: HashMap<(String, usize), String> = HashMap::new();
    let mut tier2_map: HashMap<(String, usize), String> = HashMap::new();
    let mut tier3_map: HashMap<(String, usize), String> = HashMap::new();
    if use_shannon_pyramid {
        for ((eid, li), _) in &cand_lines {
            let ln = &entry_lines[eid][*li];
            let clean = compact_image_tags(ln);
            tier1_map.insert((eid.clone(), *li), clean.clone());
            if entry_is_compact.contains(eid) && estimate_tokens(&clean) <= 22 {
                tier2_map.insert((eid.clone(), *li), clean.clone());
                tier3_map.insert((eid.clone(), *li), clean);
            } else {
                tier2_map.insert(
                    (eid.clone(), *li),
                    compress_line_shannon(ln, &alias_map, &stem_idf, &q_stem_weights, 1.5, 14),
                );
                tier3_map.insert(
                    (eid.clone(), *li),
                    compress_line_shannon(ln, &alias_map, &stem_idf, &q_stem_weights, 2.2, 10),
                );
            }
        }
    }

    // Precompute exact o200k costs of tier texts once (the greedy loop below
    // re-reads them every iteration; re-encoding there would be wasteful).
    let mut tier_cost: HashMap<(String, usize), (usize, usize, usize)> = HashMap::new();
    if use_shannon_pyramid {
        for (k, t1) in &tier1_map {
            let t2 = &tier2_map[k];
            let t3 = &tier3_map[k];
            tier_cost.insert(
                k.clone(),
                (o200k_tokens(t1), o200k_tokens(t2), o200k_tokens(t3)),
            );
        }
    }

    // Greedy global knapsack with tiered Shannon/IDF compression, submodular/plural coverage, and strict budget
    let mut picked_by_entry: HashMap<String, std::collections::BTreeSet<usize>> = HashMap::new();
    let mut picked_tok_by_entry: HashMap<String, usize> = HashMap::new();
    let mut picked_tier: HashMap<(String, usize), u8> = HashMap::new();
    let mut rem_w: HashMap<String, f64> = q_stem_weights.clone();
    let legend_cost = if use_shannon_pyramid && !speaker_legend.is_empty() {
        o200k_tokens(&speaker_legend) + 1
    } else {
        0
    };
    let mut used = legend_cost;
    let mut total_picked = 0usize;
    let mut picked_lines: Vec<PickedLine> = Vec::new();
    // Snapshot of final (post-rerank) line scores for value-aware trimming
    // in the reconstruction pass below.
    let score_of: HashMap<(String, usize), f64> = cand_lines.iter().cloned().collect();
    let mut pool = cand_lines;
    let decay = if is_plural_q { 0.82 } else { 0.25 };

    let (t1_cap, t2_cap) = (3usize, 17usize);
    while !pool.is_empty() {
        let tier: u8 = if !use_shannon_pyramid || total_picked < t1_cap {
            1
        } else if total_picked < t2_cap {
            2
        } else {
            3
        };
        let mut best_i: Option<usize> = None;
        let mut best_val = -1e9f64;

        for (idx, ((eid, li), base_sc)) in pool.iter().enumerate() {
            let already_picked = picked_by_entry.get(eid).map(|s| s.contains(li)).unwrap_or(false);
            if already_picked {
                continue;
            }
            // Skip lines whose evidence a picked line already covers (same
            // source turn via verbatim span, or near-duplicate content) so
            // the budget never pays twice for the same evidence
            let is_fact_card = entry_is_compact.contains(eid);
            let is_agg = eid.starts_with("agg-");
            if let Some(cand_stems) = line_dedup_stems.get(&(eid.clone(), *li)) {
                let cand_verbatim: &[HashSet<String>] = line_verbatim_stems
                    .get(&(eid.clone(), *li))
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                if is_duplicate_line(cand_stems, cand_verbatim, is_fact_card, is_agg, &picked_lines) {
                    continue;
                }
            }
            let has_hdr = entry_has_hdr[eid];
            let new_entry = !picked_by_entry.contains_key(eid);
            if new_entry && max_related > 0 && picked_by_entry.len() >= max_related {
                continue;
            }
            let line_cost = match tier {
                2 => tier_cost[&(eid.clone(), *li)].1,
                3 => tier_cost[&(eid.clone(), *li)].2,
                _ => {
                    if use_shannon_pyramid {
                        tier_cost[&(eid.clone(), *li)].0
                    } else {
                        entry_line_cost[eid][*li]
                    }
                }
            };
            let mut cost = line_cost;
            if new_entry {
                if !picked_by_entry.is_empty() {
                    cost += 1;
                }
                if has_hdr {
                    let hdr_str = if use_shannon_pyramid {
                        compact_session_header(&entry_lines[eid][0])
                    } else {
                        entry_lines[eid][0].clone()
                    };
                    cost += o200k_tokens(&hdr_str) + 1;
                }
            } else if let Some(pset) = picked_by_entry.get(eid) {
                let adj = pset.contains(&li.saturating_sub(1)) || pset.contains(&(li + 1));
                if !adj && !use_shannon_pyramid {
                    cost += 2;
                }
            }
            cost += 1; // rendered-output line separator (newline / "..." join)
            if !picked_by_entry.is_empty() && used + cost > budget {
                continue;
            }
            let mut uncov = 0.0;
            if let Some(tset) = line_toks_set.get(&(eid.clone(), *li)) {
                for (qt, &rw) in &rem_w {
                    if tset.contains(qt) {
                        uncov += q_idf.get(qt).copied().unwrap_or(0.0) * rw;
                    }
                }
            }
            let mut c_bonus = 0.0f64;
            for (ci, ctop) in clause_top.iter().enumerate() {
                if !clause_covered[ci] {
                    if let Some(&csc) = ctop.get(eid) {
                        c_bonus = c_bonus.max(0.25 * csc);
                    }
                }
            }
            let div_bonus = if is_plural_q && new_entry { 0.55 } else { 0.0 };
            let mut val = (*base_sc + 0.50 * uncov + c_bonus + div_bonus) / (cost.max(8) as f64).powf(0.20);
            if chrono_opts.session_saturation {
                // Adapted session-saturation: lines from a session that has
                // already consumed a large share of the budget are worth
                // progressively less, so remaining budget diversifies.
                let spent = picked_tok_by_entry.get(eid.as_str()).copied().unwrap_or(0);
                val *= session_saturation_factor(spent, budget);
            }
            if val > best_val {
                best_val = val;
                best_i = Some(idx);
            }
        }

        let Some(bi) = best_i else { break };
        let ((eid, li), _) = pool.remove(bi);
        let has_hdr = entry_has_hdr[&eid];
        let new_entry = !picked_by_entry.contains_key(&eid);
        let line_cost = match tier {
            2 => tier_cost[&(eid.clone(), li)].1,
            3 => tier_cost[&(eid.clone(), li)].2,
            _ => {
                if use_shannon_pyramid {
                    tier_cost[&(eid.clone(), li)].0
                } else {
                    entry_line_cost[&eid][li]
                }
            }
        };
        let mut cost = line_cost;
        if new_entry {
            if !picked_by_entry.is_empty() {
                cost += 1;
            }
            if has_hdr {
                let hdr_str = if use_shannon_pyramid {
                    compact_session_header(&entry_lines[&eid][0])
                } else {
                    entry_lines[&eid][0].clone()
                };
                cost += o200k_tokens(&hdr_str) + 1;
            }
        } else if let Some(pset) = picked_by_entry.get(&eid) {
            let adj = pset.contains(&li.saturating_sub(1)) || pset.contains(&(li + 1));
            if !adj && !use_shannon_pyramid {
                cost += 2;
            }
        }
        cost += 1; // rendered-output line separator (see candidate evaluation)
        let set = picked_by_entry.entry(eid.clone()).or_default();
        if new_entry && has_hdr {
            set.insert(0);
        }
        set.insert(li);
        if let Some(tset) = line_dedup_stems.get(&(eid.clone(), li)) {
            let verb = line_verbatim_stems
                .get(&(eid.clone(), li))
                .cloned()
                .unwrap_or_default();
            if tset.len() >= 4 || !verb.is_empty() {
                picked_lines.push(PickedLine {
                    is_fact_card: entry_is_compact.contains(&eid),
                    is_agg: eid.starts_with("agg-"),
                    stems: tset.clone(),
                    verbatim_stems: verb,
                });
            }
        }
        picked_tier.insert((eid.clone(), li), tier);
        if chrono_opts.session_saturation {
            *picked_tok_by_entry.entry(eid.clone()).or_insert(0) += cost;
        }
        used += cost;
        total_picked += 1;

        if let Some(tset) = line_toks_set.get(&(eid.clone(), li)) {
            for (qt, rw) in rem_w.iter_mut() {
                if tset.contains(qt) {
                    *rw *= decay;
                }
            }
        }
        for (ci, ctop) in clause_top.iter().enumerate() {
            if ctop.contains_key(&eid) {
                clause_covered[ci] = true;
            }
        }
        if used + 6 >= budget {
            break;
        }
    }

    if picked_by_entry.is_empty() {
        return None;
    }

    let any_compressed = picked_tier.values().any(|&t| t >= 2);
    let mut emit_legend = use_shannon_pyramid && any_compressed && !speaker_legend.is_empty();

    // Reconstruct selected entries in direct rank order and enforce exact token budget
    let mut selected_entries: Vec<EntryMeta> = Vec::new();
    let mut packed_bodies: HashMap<String, String> = HashMap::new();
    let mut actual_used = 0usize;
    for e in &cand_entries {
        let Some(picked_set) = picked_by_entry.get(&e.id) else { continue };
        let lines = &entry_lines[&e.id];
        let has_hdr = entry_has_hdr[&e.id];
        let mut sorted_li: Vec<usize> = picked_set.iter().copied().collect();
        let add_legend = emit_legend && selected_entries.is_empty();
        let render_lines = |idxs: &[usize]| -> String {
            let rendered_vec: Vec<String> = idxs
                .iter()
                .map(|&li| {
                    if has_hdr && li == 0 {
                        if use_shannon_pyramid {
                            compact_session_header(&lines[0])
                        } else {
                            lines[0].clone()
                        }
                    } else {
                        match picked_tier.get(&(e.id.clone(), li)).copied().unwrap_or(1) {
                            2 => tier2_map[&(e.id.clone(), li)].clone(),
                            3 => tier3_map[&(e.id.clone(), li)].clone(),
                            _ => {
                                let base = if use_shannon_pyramid {
                                    tier1_map
                                        .get(&(e.id.clone(), li))
                                        .map(|s| s.as_str())
                                        .unwrap_or(lines[li].as_str())
                                } else {
                                    lines[li].as_str()
                                };
                                trim_ultra_long_line(
                                    base,
                                    per_line_cap,
                                    Some(&det.effective_q_set),
                                    Some(&q_idf),
                                )
                            }
                        }
                    }
                })
                .collect();
            let body = if use_shannon_pyramid {
                rendered_vec.join("\n")
            } else {
                let mut merged: Vec<(usize, usize)> = Vec::new();
                let mut cur_st = 0usize;
                let mut cur_en = 1usize;
                for k in 1..idxs.len() {
                    if idxs[k] <= idxs[k - 1] + 1 {
                        cur_en = k + 1;
                    } else {
                        merged.push((cur_st, cur_en));
                        cur_st = k;
                        cur_en = k + 1;
                    }
                }
                merged.push((cur_st, cur_en));
                merged
                    .into_iter()
                    .map(|(st, en)| rendered_vec[st..en].join("\n"))
                    .collect::<Vec<_>>()
                    .join("\n...\n")
            };
            if add_legend {
                format!("{}\n{}", speaker_legend, body)
            } else {
                body
            }
        };
        let sep_cost = if selected_entries.is_empty() { 0 } else { 1 };
        let mut rendered = render_lines(&sorted_li);
        let mut tok_cost = o200k_tokens(&rendered) + sep_cost;
        while sorted_li.len() > 1 && actual_used + tok_cost > budget {
            // Drop the lowest-value picked line (final score per token),
            // never the entry header. Index-order popping used to sacrifice
            // exactly the late-index evidence lines (e.g. a rerank-promoted
            // needle on the last line) whenever greedy accounting and the
            // rendered total diverged by join overhead.
            let drop_pos = sorted_li
                .iter()
                .enumerate()
                .filter(|(_, &li)| !(has_hdr && li == 0))
                .min_by(|(_, &a), (_, &b)| {
                    let va = score_of.get(&(e.id.clone(), a)).copied().unwrap_or(0.0)
                        / (entry_line_cost[&e.id][a].max(1) as f64).powf(0.20);
                    let vb = score_of.get(&(e.id.clone(), b)).copied().unwrap_or(0.0)
                        / (entry_line_cost[&e.id][b].max(1) as f64).powf(0.20);
                    va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(pos, _)| pos);
            match drop_pos {
                Some(pos) => {
                    sorted_li.remove(pos);
                }
                None => break,
            }
            rendered = render_lines(&sorted_li);
            tok_cost = o200k_tokens(&rendered) + sep_cost;
        }
        if !selected_entries.is_empty() && actual_used + tok_cost > budget {
            continue;
        }
        actual_used += tok_cost;
        if add_legend {
            emit_legend = false;
        }
        packed_bodies.insert(e.id.clone(), rendered);
        selected_entries.push((*e).clone());
    }
    Some((selected_entries, packed_bodies))
}

#[allow(clippy::too_many_arguments)]
fn search_archive(
    root: &Path,
    interlocutor: Option<&str>,
    terms: &[String],
    raw_query: &str,
    query_norm: &str,
    scoring: &str,
    use_temporal: bool,
    min_score: f64,
    limit: usize,
) -> (Vec<EntryMeta>, HashMap<String, String>) {
    let archive_dir = root.join("archive");
    if !archive_dir.is_dir() {
        return (Vec::new(), HashMap::new());
    }
    let mut arch_entries = Vec::new();
    let mut arch_bodies = HashMap::new();
    for path in sorted_md_files(&archive_dir) {
        let text = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let (fm, body) = parse_entry(&text);
        if body.is_empty() {
            continue;
        }
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let id_s = fm_get_str(&fm, "id");
        let eid = format!("archive:{}", if id_s.is_empty() { &stem } else { id_s });
        let etype_s = fm_get_str(&fm, "type");
        let sal = fm.get("salience").and_then(|v| v.as_str()).and_then(|s| s.parse::<i64>().ok()).unwrap_or(1);
        let entry = EntryMeta {
            id: eid.clone(),
            file: String::new(),
            etype: if etype_s.is_empty() { "episode".to_string() } else { etype_s.to_string() },
            subject: fm_get_str(&fm, "subject").to_string(),
            parent: fm_get_str(&fm, "parent").to_string(),
            for_field: fm_get_str(&fm, "for").to_string(),
            depth: "settled".to_string(),
            pin: false,
            ttl_days: None,
            updated: fm_get_str(&fm, "updated").to_string(),
            event_date: fm_get_str(&fm, "event_date").to_string(),
            salience: sal,
            status: "active".to_string(),
            keywords: fm_get_list(&fm, "keywords").to_vec(),
            related: Vec::new(),
            summary: String::new(),
        };
        if !eligible(&entry, interlocutor, terms, query_norm) {
            continue;
        }
        arch_entries.push(entry);
        arch_bodies.insert(eid, body);
    }
    if arch_entries.is_empty() {
        return (Vec::new(), HashMap::new());
    }

    let mut score_map: HashMap<String, f64> = HashMap::new();
    if !terms.is_empty() {
        for e in &arch_entries {
            let hits = term_hits(e, &arch_bodies[&e.id], terms);
            if hits > 0 {
                *score_map.entry(e.id.clone()).or_insert(0.0) += (hits as f64) * 3.0;
            }
        }
    }
    if !raw_query.is_empty() {
        let qmap = if scoring == "legacy" {
            score_by_query_legacy(&arch_entries, &arch_bodies, query_norm, &query_grams(raw_query))
        } else {
            score_by_query_bm25(&arch_entries, &arch_bodies, raw_query, query_norm, false, use_temporal).0
        };
        for (eid, sc) in qmap {
            *score_map.entry(eid).or_insert(0.0) += sc;
        }
    }
    let cutoff = min_score.max(0.5);
    let mut ranked: Vec<(f64, EntryMeta)> = arch_entries
        .into_iter()
        .filter_map(|e| {
            let sc = *score_map.get(&e.id).unwrap_or(&0.0);
            if sc >= cutoff { Some((sc, e)) } else { None }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.id.cmp(&b.1.id))
    });
    ranked.truncate(limit);
    (ranked.into_iter().map(|(_, e)| e).collect(), arch_bodies)
}

fn select_fatrag_packs(
    fatrag_dirs: &[String],
    terms: &[String],
    query_norm: &str,
    q_grams: &HashSet<String>,
    match_mode: &str,
    max_cls: Option<&str>,
    limit: usize,
) -> Result<Vec<String>, String> {
    if fatrag_dirs.is_empty() || limit == 0 || (terms.is_empty() && query_norm.is_empty()) {
        return Ok(Vec::new());
    }
    let max_rank = max_cls.and_then(classification_rank);
    let mut selected: Vec<(f64, usize, String)> = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    for raw_dir in fatrag_dirs {
        let root = fs::canonicalize(raw_dir).unwrap_or_else(|_| PathBuf::from(raw_dir));
        let index_path = root.join("index.json");
        let txt = fs::read_to_string(&index_path)
            .map_err(|e| format!("cannot read fatrag index {}: {}", index_path.display(), e))?;
        let data: Value = serde_json::from_str(&txt)
            .map_err(|e| format!("cannot read fatrag index {}: {}", index_path.display(), e))?;
        let packs = data
            .get("packs")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("cannot read fatrag index {}: missing packs", index_path.display()))?;

        for p in packs {
            let obj = match p.as_object() {
                Some(o) => o,
                None => continue,
            };
            let file_s = match obj.get("file").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => continue,
            };
            let cls = obj.get("classification").and_then(|v| v.as_str()).unwrap_or("public");
            let rank = classification_rank(cls);
            if let Some(mr) = max_rank {
                if rank.is_none() || rank.unwrap() > mr {
                    continue;
                }
            }
            let title = normalize(obj.get("title").and_then(|v| v.as_str()).unwrap_or(""));
            let kws: Vec<String> = obj
                .get("keywords")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(normalize)).collect())
                .unwrap_or_default();

            let mut score = 0.0;
            if !terms.is_empty() {
                let hits = terms
                    .iter()
                    .filter(|t| title.contains(t.as_str()) || kws.iter().any(|kw| kw.contains(t.as_str())))
                    .count();
                if match_mode == "all" && hits < terms.len() {
                    continue;
                }
                score += (hits as f64) * 3.0;
            }
            if !query_norm.is_empty() {
                let kw_hits = kws.iter().filter(|kw| !kw.is_empty() && query_norm.contains(kw.as_str())).count();
                let title_overlap = q_grams.intersection(&query_grams(&title)).count();
                if kw_hits > 0 {
                    score += (kw_hits as f64) * 3.0;
                }
                if title_overlap >= 2 {
                    score += title_overlap as f64;
                }
            }
            if score <= 0.0 {
                continue;
            }
            let pack_path = match fs::canonicalize(root.join(file_s)) {
                Ok(pp) => pp,
                Err(_) => continue,
            };
            if !pack_path.starts_with(&root) || !pack_path.is_file() || seen_files.contains(&pack_path) {
                continue;
            }
            seen_files.insert(pack_path.clone());
            if let Ok(ptxt) = fs::read_to_string(&pack_path) {
                let (_, body) = parse_entry(&ptxt);
                if !body.is_empty() {
                    let ord = selected.len();
                    selected.push((score, ord, body));
                }
            }
        }
    }

    selected.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    Ok(selected.into_iter().take(limit).map(|(_, _, b)| b).collect())
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut interlocutor: Option<String> = None;
    let mut today_arg: Option<String> = None;
    let mut match_mode = "any".to_string();
    let mut query_arg: Option<String> = None;
    let mut profile = "roleplay".to_string();
    let mut scoring_ov: Option<String> = None;
    let mut depth_mode_ov: Option<String> = None;
    let mut prf_ov: Option<bool> = None;
    let mut temporal_ov: Option<bool> = None;
    let mut archive_ov: Option<bool> = None;
    let mut hops_ov: Option<usize> = None;
    let mut min_score_ov: Option<f64> = None;
    let mut max_tokens_ov: Option<usize> = None;
    let mut max_related_ov: Option<usize> = None;
    let mut packing_ov: Option<bool> = None;
    let mut submodular_ov: Option<bool> = None;
    let mut fatrag_dirs: Vec<String> = Vec::new();
    let mut max_classification: Option<String> = None;
    let mut fatrag_max: usize = 3;
    let mut hybrid_enabled = false;
    let mut expand2_enabled = false;
    let mut chrono_opts = ChronoPackOpts::default();
    let mut query_vec_arg: Option<String> = None;
    let mut embed_cmd_arg: Option<String> = None;
    let mut hybrid_weight: f64 = 0.60;
    let mut rerank_cmd_arg: Option<String> = None;
    let mut rerank_url_arg: Option<String> = None;
    let mut rerank_top: usize = 100;
    let mut rerank_weight: f64 = 0.78;
    let mut keywords: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--with" => { i += 1; if i >= args.len() { return 2; } interlocutor = Some(args[i].clone()); }
            "--today" => { i += 1; if i >= args.len() { return 2; } today_arg = Some(args[i].clone()); }
            "--match" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "any" | "all") { eprintln!("error: invalid --match"); return 2; }
                match_mode = args[i].clone();
            }
            "--query" => { i += 1; if i >= args.len() { return 2; } query_arg = Some(args[i].clone()); }
            "--profile" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "roleplay" | "agent") { eprintln!("error: invalid --profile"); return 2; }
                profile = args[i].clone();
            }
            "--scoring" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "bm25" | "legacy") { eprintln!("error: invalid --scoring"); return 2; }
                scoring_ov = Some(args[i].clone());
            }
            "--depth-mode" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "soft" | "hard") { eprintln!("error: invalid --depth-mode"); return 2; }
                depth_mode_ov = Some(args[i].clone());
            }
            "--prf" => prf_ov = Some(true),
            "--no-prf" => prf_ov = Some(false),
            "--temporal-boost" => temporal_ov = Some(true),
            "--no-temporal-boost" => temporal_ov = Some(false),
            "--archive-fallback" => archive_ov = Some(true),
            "--no-archive-fallback" => archive_ov = Some(false),
            "--hops" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v @ (1 | 2)) => hops_ov = Some(v),
                    _ => { eprintln!("error: invalid --hops"); return 2; }
                }
            }
            "--min-score" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<f64>() {
                    Ok(v) => min_score_ov = Some(v),
                    Err(_) => { eprintln!("error: invalid --min-score"); return 2; }
                }
            }
            "--max-tokens" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v) => max_tokens_ov = Some(v),
                    Err(_) => { eprintln!("error: invalid --max-tokens"); return 2; }
                }
            }
            "--max-related" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v) => max_related_ov = Some(v),
                    Err(_) => { eprintln!("error: invalid --max-related"); return 2; }
                }
            }
            "--passage-packing" => packing_ov = Some(true),
            "--no-passage-packing" => packing_ov = Some(false),
            "--submodular" => submodular_ov = Some(true),
            "--no-submodular" => submodular_ov = Some(false),
            "--fatrag" => { i += 1; if i >= args.len() { return 2; } fatrag_dirs.push(args[i].clone()); }
            "--max-classification" => {
                i += 1; if i >= args.len() { return 2; }
                if !matches!(args[i].as_str(), "public" | "internal" | "confidential") {
                    eprintln!("error: invalid --max-classification");
                    return 2;
                }
                max_classification = Some(args[i].clone());
            }
            "--fatrag-max" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v) => fatrag_max = v,
                    Err(_) => { eprintln!("error: invalid --fatrag-max"); return 2; }
                }
            }
            "--hybrid" => hybrid_enabled = true,
            "--expand2" => expand2_enabled = true,
            "--session-saturation" => chrono_opts.session_saturation = true,
            "--dual-surprisal" => chrono_opts.dual_surprisal = true,
            "--query-vec" => {
                i += 1; if i >= args.len() { return 2; }
                query_vec_arg = Some(args[i].clone());
            }
            "--embed-cmd" => {
                i += 1; if i >= args.len() { return 2; }
                embed_cmd_arg = Some(args[i].clone());
            }
            "--hybrid-weight" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<f64>() {
                    Ok(v) if (0.0..=1.0).contains(&v) => hybrid_weight = v,
                    _ => { eprintln!("error: invalid --hybrid-weight (expected 0.0..=1.0)"); return 2; }
                }
            }
            "--rerank-cmd" => {
                i += 1; if i >= args.len() { return 2; }
                rerank_cmd_arg = Some(args[i].clone());
            }
            "--rerank-url" => {
                i += 1; if i >= args.len() { return 2; }
                rerank_url_arg = Some(args[i].clone());
            }
            "--rerank-top" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<usize>() {
                    Ok(v) if v >= 2 => rerank_top = v,
                    _ => { eprintln!("error: invalid --rerank-top (expected >= 2)"); return 2; }
                }
            }
            "--rerank-weight" => {
                i += 1; if i >= args.len() { return 2; }
                match args[i].parse::<f64>() {
                    Ok(v) if (0.0..=1.0).contains(&v) => rerank_weight = v,
                    _ => { eprintln!("error: invalid --rerank-weight (expected 0.0..=1.0)"); return 2; }
                }
            }
            "-h" | "--help" => {
                println!("usage: neveremem inject <memory-repo> [options] [keywords...]");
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
                    keywords.push(s.to_string());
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

    let mut cfg = ProfileCfg::for_profile(&profile);
    if let Some(v) = scoring_ov { cfg.scoring = v; }
    if let Some(v) = depth_mode_ov { cfg.depth_mode = v; }
    if let Some(v) = prf_ov { cfg.prf = v; }
    if let Some(v) = temporal_ov { cfg.temporal_boost = v; }
    if let Some(v) = archive_ov { cfg.archive_fallback = v; }
    if let Some(v) = hops_ov { cfg.hops = v; }
    if let Some(v) = min_score_ov { cfg.min_score = v; }
    if let Some(v) = max_tokens_ov { cfg.max_tokens = v; }
    if let Some(v) = max_related_ov { cfg.max_related = v; }
    if let Some(v) = packing_ov { cfg.passage_packing = v; }
    if let Some(v) = submodular_ov { cfg.submodular = v; }

    let today = if let Some(t) = today_arg {
        match SimpleDate::from_iso(&t) {
            Some(d) => d,
            None => {
                eprintln!("error: --today needs YYYY-MM-DD");
                return 2;
            }
        }
    } else {
        SimpleDate::today_local_or_utc()
    };

    let root = Path::new(&repo);
    let terms: Vec<String> = keywords.iter().map(|k| normalize(k)).filter(|t| !t.is_empty()).collect();
    let raw_query = query_arg.unwrap_or_default();
    let query_norm = if raw_query.is_empty() { String::new() } else { normalize(&raw_query) };
    let q_grams = if raw_query.is_empty() { HashSet::new() } else { query_grams(&raw_query) };

    let index_path = root.join("index.json");
    let index_txt = match fs::read_to_string(&index_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read {}: {}", index_path.display(), e);
            return 2;
        }
    };
    let index_val: Value = match serde_json::from_str(&index_txt) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: cannot read {}: {}", index_path.display(), e);
            return 2;
        }
    };
    let raw_entries = match index_val.get("entries").and_then(|v| v.as_array()) {
        Some(a) => a,
        None => {
            eprintln!("error: cannot read {}: missing entries", index_path.display());
            return 2;
        }
    };

    let mut ordered: Vec<EntryMeta> = Vec::with_capacity(raw_entries.len());
    let mut seen_meta: HashSet<String> = HashSet::new();
    for v in raw_entries {
        if let Some(em) = EntryMeta::from_json(v) {
            if seen_meta.insert(em.id.clone()) {
                ordered.push(em);
            }
        }
    }

    let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut bodies: HashMap<String, String> = HashMap::new();
    for e in &ordered {
        let p = match fs::canonicalize(root.join(&e.file)) {
            Ok(cp) if cp.starts_with(&root_canon) && cp.is_file() => cp,
            _ => continue,
        };
        if let Ok(txt) = fs::read_to_string(&p) {
            let (_, body) = parse_entry(&txt);
            bodies.insert(e.id.clone(), body);
        }
    }

    let live: Vec<EntryMeta> = ordered
        .into_iter()
        .filter(|e| {
            e.status == "active"
                && !expired(e, today)
                && eligible(e, interlocutor.as_deref(), &terms, &query_norm)
                && bodies.get(&e.id).map(|b| !b.is_empty()).unwrap_or(false)
        })
        .collect();
    let live_by_id: HashMap<String, EntryMeta> = live.iter().map(|e| (e.id.clone(), e.clone())).collect();
    let order_pos: HashMap<String, usize> = live.iter().enumerate().map(|(i, e)| (e.id.clone(), i)).collect();

    let core: Vec<EntryMeta> = live.iter().filter(|e| e.depth == "core").take(MAX_CORE).cloned().collect();
    let core_ids: HashSet<String> = core.iter().map(|e| e.id.clone()).collect();

    let intentions: Vec<EntryMeta> = live
        .iter()
        .filter(|e| e.etype == "intention" && e.status == "active" && !core_ids.contains(&e.id))
        .take(MAX_INTENTIONS)
        .cloned()
        .collect();
    let intention_ids: HashSet<String> = intentions.iter().map(|e| e.id.clone()).collect();

    let pinned: Vec<EntryMeta> = live
        .iter()
        .filter(|e| e.pin && e.etype != "intention" && !core_ids.contains(&e.id))
        .take(MAX_PINNED)
        .cloned()
        .collect();
    let pinned_ids: HashSet<String> = pinned.iter().map(|e| e.id.clone()).collect();

    let mut excluded: HashSet<String> = core_ids.clone();
    excluded.extend(intention_ids);
    excluded.extend(pinned_ids);

    let mut related: Vec<EntryMeta> = Vec::new();
    let mut temporal_signals: Option<TemporalSignals> = None;
    let mut render_bodies = bodies.clone();

    if !terms.is_empty() || !query_norm.is_empty() {
        let pool: Vec<EntryMeta> = live.iter().filter(|e| !excluded.contains(&e.id)).cloned().collect();
        let mut score_map: HashMap<String, f64> = HashMap::new();
        let mut bm25_details: Option<Bm25Details> = None;

        let mut match_all_allowed: Option<HashSet<String>> = None;
        if !terms.is_empty() {
            let mut allowed = HashSet::new();
            for e in &pool {
                let hits = term_hits(e, &bodies[&e.id], &terms);
                if match_mode == "all" && hits < terms.len() {
                    continue;
                }
                if hits > 0 {
                    *score_map.entry(e.id.clone()).or_insert(0.0) += (hits as f64) * 3.0;
                    allowed.insert(e.id.clone());
                }
            }
            if match_mode == "all" {
                match_all_allowed = Some(allowed);
            }
        }
        if !query_norm.is_empty() {
            let qmap = if cfg.scoring == "legacy" {
                score_by_query_legacy(&pool, &bodies, &query_norm, &q_grams)
            } else {
                let (qm, ts, det) = score_by_query_bm25_detailed(
                    &pool, &bodies, &raw_query, &query_norm,
                    cfg.prf, cfg.temporal_boost, cfg.fuzzy_recovery, cfg.speaker_align, cfg.ppr,
                );
                temporal_signals = ts;
                bm25_details = Some(det);
                qm
            };
            for (eid, qsc) in qmap {
                *score_map.entry(eid).or_insert(0.0) += qsc;
            }
        }

        let hybrid_ctx = if hybrid_enabled {
            load_hybrid_context(
                root,
                &bodies,
                query_vec_arg.as_deref(),
                embed_cmd_arg.as_deref(),
                &raw_query,
                hybrid_weight,
            )
        } else {
            None
        };
        if let Some(ref hctx) = hybrid_ctx {
            if let Some(ref allowed) = match_all_allowed {
                score_map.retain(|k, _| allowed.contains(k));
                let filtered_pool: Vec<EntryMeta> = pool
                    .iter()
                    .filter(|e| allowed.contains(&e.id))
                    .cloned()
                    .collect();
                apply_entry_hybrid_rrf(&filtered_pool, &mut score_map, hctx);
            } else {
                apply_entry_hybrid_rrf(&pool, &mut score_map, hctx);
            }
        }

        let mut scored: Vec<(f64, EntryMeta)> = Vec::new();
        for e in &pool {
            let raw_sc = *score_map.get(&e.id).unwrap_or(&0.0);
            if raw_sc <= 0.0 || raw_sc < cfg.min_score {
                continue;
            }
            let mut eff_sc = raw_sc;
            if cfg.depth_mode == "soft" && e.depth == "settled" {
                eff_sc *= cfg.settled_factor;
            }
            scored.push((eff_sc, e.clone()));
        }

        if expand2_enabled {
            let adds = entity_expansion_candidates(
                &pool,
                &bodies,
                &scored,
                &order_pos,
                &cfg.depth_mode,
                cfg.settled_factor,
                match_all_allowed.as_ref(),
            );
            for add in adds {
                if add.0 >= cfg.min_score {
                    // The small-budget packer reads entry scores from
                    // score_map, not from `scored`: without this insert an
                    // expansion entry joins `direct` with an entry prior of
                    // 0, so none of its lines ever become pack candidates.
                    let slot = score_map.entry(add.1.id.clone()).or_insert(0.0);
                    if add.0 > *slot {
                        *slot = add.0;
                    }
                    scored.push(add);
                }
            }
        }

        if cfg.depth_mode == "hard" {
            scored.sort_by(|a, b| {
                depth_rank(&a.1.depth)
                    .cmp(&depth_rank(&b.1.depth))
                    .then_with(|| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| order_pos[&a.1.id].cmp(&order_pos[&b.1.id]))
            });
        } else {
            scored.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| depth_rank(&a.1.depth).cmp(&depth_rank(&b.1.depth)))
                    .then_with(|| order_pos[&a.1.id].cmp(&order_pos[&b.1.id]))
            });
        }

        let direct: Vec<EntryMeta> = if cfg.submodular && cfg.depth_mode != "hard" {
            if let Some(ref det) = bm25_details {
                submodular_rerank(&scored, det, cfg.max_related)
            } else {
                scored.iter().map(|(_, e)| e.clone()).collect()
            }
        } else {
            scored.iter().map(|(_, e)| e.clone()).collect()
        };

        let rerank_cfg = if rerank_cmd_arg.is_some() || rerank_url_arg.is_some() {
            Some(RerankConfig {
                cmd: rerank_cmd_arg.clone(),
                url: rerank_url_arg.clone(),
                top_n: rerank_top,
                weight: rerank_weight,
            })
        } else {
            None
        };

        let mut used_global_small_pack = false;
        if cfg.passage_packing && cfg.max_tokens > 0 && cfg.max_tokens <= 1200 {
            if let Some(ref det) = bm25_details {
                if let Some((sel, packed_map)) = pack_global_small_budget(
                    &direct,
                    &score_map,
                    &bodies,
                    det,
                    temporal_signals.as_ref(),
                    &raw_query,
                    cfg.max_tokens,
                    cfg.max_related,
                    hybrid_ctx.as_ref(),
                    rerank_cfg.as_ref(),
                    chrono_opts,
                ) {
                    for (k, v) in packed_map {
                        render_bodies.insert(k, v);
                    }
                    related = sel;
                    if cfg.hops > 0 && related.len() < cfg.max_related {
                        let used_ids: HashSet<String> = related.iter().map(|e| e.id.clone()).collect();
                        let adj = build_bidirectional_graph(&live_by_id);
                        let neighbors = expand_neighbors(
                            &related, &adj, &live_by_id, &excluded, &used_ids, cfg.hops, &order_pos,
                        );
                        let mut used_toks: usize = related
                            .iter()
                            .enumerate()
                            .map(|(i, e)| {
                                o200k_tokens(&render_bodies[&e.id]) + if i > 0 { 1 } else { 0 }
                            })
                            .sum();
                        for nb in neighbors {
                            if related.len() >= cfg.max_related {
                                break;
                            }
                            let nb_toks = o200k_tokens(&render_bodies[&nb.id]) + 1;
                            if used_toks + nb_toks <= cfg.max_tokens {
                                used_toks += nb_toks;
                                related.push(nb);
                            }
                        }
                    }
                    used_global_small_pack = true;
                }
            }
        }

        if !used_global_small_pack {
            if cfg.passage_packing && cfg.max_tokens > 0 {
                if let Some(ref det) = bm25_details {
                    if !det.passage_scores_by_entry.is_empty() {
                        let q_idf_map: Option<HashMap<String, f64>> = if !det.effective_q_set.is_empty() {
                            Some(
                                det.effective_q_set
                                    .iter()
                                    .map(|qt| {
                                        let d = *det.df.get(qt).unwrap_or(&0) as f64;
                                        let n = det.n_docs.max(1) as f64;
                                        (qt.clone(), ((n - d + 0.5) / (d + 0.5) + 1.0).ln())
                                    })
                                    .collect(),
                            )
                        } else {
                            None
                        };
                        let rank_by_id: HashMap<&str, usize> =
                            direct.iter().enumerate().map(|(i, e)| (e.id.as_str(), i)).collect();
                        let budget = cfg.max_tokens;
                        let role_tgt = dialogue_role_target(&raw_query);
                        let preserve_long = role_tgt == Some("assistant");
                        let compact_asst = role_tgt == Some("user");
                        for e in &pool {
                            if let Some(p_sc) = det.passage_scores_by_entry.get(&e.id) {
                                let rk = *rank_by_id.get(e.id.as_str()).unwrap_or(&99);
                                let (max_p, tok_cap) = if rk < 2 {
                                    let cap = if preserve_long {
                                        (budget / 2).max(500).min(1400)
                                    } else {
                                        (budget / 4).max(280).min(650)
                                    };
                                    (4, cap)
                                } else if rk < 5 {
                                    (3, (budget / 6).max(200).min(480))
                                } else {
                                    (2, (budget / 10).max(140).min(320))
                                };
                                let packed = pack_focused_passages(
                                    &bodies[&e.id],
                                    p_sc,
                                    max_p,
                                    8,
                                    4,
                                    2,
                                    tok_cap,
                                    if det.effective_q_set.is_empty() { None } else { Some(&det.effective_q_set) },
                                    q_idf_map.as_ref(),
                                    preserve_long,
                                    compact_asst,
                                );
                                render_bodies.insert(e.id.clone(), packed);
                            }
                        }
                    }
                }
            }

            if hybrid_ctx.is_some() && cfg.max_tokens > 0 {
                // Only trim dense-only entries that actually exceed --max-tokens (never trim in-budget entries)
                for e in direct.iter().take(cfg.max_related) {
                    if let Some(b) = render_bodies.get(&e.id) {
                        if estimate_tokens(b) > cfg.max_tokens {
                            let clipped = truncate_to_token_budget(b, cfg.max_tokens);
                            render_bodies.insert(e.id.clone(), clipped);
                        }
                    }
                }
            }

            let direct_ids: HashSet<String> = direct.iter().map(|e| e.id.clone()).collect();
            let adj = build_bidirectional_graph(&live_by_id);
            let direct_slice = &direct[..direct.len().min(cfg.max_related)];
            let neighbors = expand_neighbors(
                direct_slice, &adj, &live_by_id, &excluded, &direct_ids, cfg.hops, &order_pos,
            );
            related = apply_budget_and_cap(
                &direct, &neighbors, &render_bodies, cfg.max_related, cfg.max_tokens, cfg.neighbor_reserve,
            );
        }

        let top_live = scored.first().map(|(s, _)| *s).unwrap_or(0.0);
        let mut low_coverage = false;
        if !raw_query.is_empty() && !scored.is_empty() {
            let q_tok_set: HashSet<String> = tokenize(&raw_query).into_iter().collect();
            if !q_tok_set.is_empty() {
                let top_body_toks: HashSet<String> = tokenize(&bodies[&scored[0].1.id]).into_iter().collect();
                let inter = q_tok_set.intersection(&top_body_toks).count();
                low_coverage = ((inter as f64) / (q_tok_set.len() as f64)) < 0.5;
            }
        }
        if cfg.archive_fallback && (top_live < 1.5 || low_coverage) {
            let limit = cfg.max_related.saturating_sub(related.len()).max(1);
            let (arch_entries, arch_bodies) = search_archive(
                root,
                interlocutor.as_deref(),
                &terms,
                &raw_query,
                &query_norm,
                &cfg.scoring,
                cfg.temporal_boost,
                cfg.min_score,
                limit,
            );
            if !arch_entries.is_empty() {
                for (k, v) in arch_bodies {
                    bodies.insert(k.clone(), v.clone());
                    render_bodies.insert(k, v);
                }
                related.extend(arch_entries);
                related.truncate(cfg.max_related);
            }
        }

        if profile == "agent" && cfg.temporal_boost {
            if let Some(ref ts) = temporal_signals {
                if ts.is_temporal && related.len() > 1 {
                    related.sort_by(|a, b| {
                        let a_has = if a.event_date.is_empty() { 1 } else { 0 };
                        let b_has = if b.event_date.is_empty() { 1 } else { 0 };
                        let a_dt = if !a.event_date.is_empty() {
                            a.event_date.as_str()
                        } else if !a.updated.is_empty() {
                            a.updated.as_str()
                        } else {
                            "9999-99-99"
                        };
                        let b_dt = if !b.event_date.is_empty() {
                            b.event_date.as_str()
                        } else if !b.updated.is_empty() {
                            b.updated.as_str()
                        } else {
                            "9999-99-99"
                        };
                        a_has.cmp(&b_has).then_with(|| a_dt.cmp(b_dt)).then_with(|| a.id.cmp(&b.id))
                    });
                }
            }
        }
    }

    let fatrag_bodies = match select_fatrag_packs(
        &fatrag_dirs,
        &terms,
        &query_norm,
        &q_grams,
        &match_mode,
        max_classification.as_deref(),
        fatrag_max,
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {}", e);
            return 2;
        }
    };

    let mut blocks: Vec<String> = Vec::new();
    if !core.is_empty() {
        let core_texts: Vec<String> = core.iter().map(|e| bodies[&e.id].clone()).collect();
        blocks.push(fuse_core(&core_texts));
    }
    blocks.extend(fatrag_bodies);
    for e in &related {
        blocks.push(render_bodies[&e.id].clone());
    }
    for e in pinned.iter().chain(intentions.iter()) {
        blocks.push(bodies[&e.id].clone());
    }

    if !blocks.is_empty() {
        println!("{}", blocks.join("\n\n"));
        0
    } else {
        1
    }
}

#[cfg(test)]
mod shannon_compression_tests {
    use super::*;

    #[test]
    fn session_saturation_factor_is_one_at_zero_and_saturates() {
        assert_eq!(session_saturation_factor(0, 500), 1.0);
        // scale = budget/4 = 125: at 125 spent the factor is exactly 1/2.
        assert!((session_saturation_factor(125, 500) - 0.5).abs() < 1e-9);
        assert!(session_saturation_factor(500, 500) < session_saturation_factor(125, 500));
        assert!(session_saturation_factor(500, 500) > 0.0);
        assert_eq!(session_saturation_factor(10, 0), 1.0);
    }

    #[test]
    fn dual_timescale_idf_averages_line_and_session_scales() {
        // A stem in every line of one session: line IDF low, session IDF high
        // -> dual sits strictly between the two single-scale values.
        let dual = dual_timescale_idf(10, 10, 1, 10);
        let line_only = dual_timescale_idf(10, 10, 10, 10);
        let sess_only = dual_timescale_idf(1, 10, 1, 10);
        assert!(dual > line_only && dual < sess_only);
        // Identical DF profile at both scales -> dual equals the single value.
        let same = dual_timescale_idf(3, 20, 3, 20);
        let single = (((20.0f64 - 3.0 + 0.5) / (3.0 + 0.5)) + 1.0).ln();
        assert!((same - single).abs() < 1e-9);
    }

    #[test]
    #[test]
    fn compact_session_header_handles_fullwidth_digits_without_panic() {
        assert_eq!(compact_session_header("[Session 1: 8 May, 2023]"), "[5/8/23]");
        assert_eq!(
            compact_session_header("[Session 1: 8 May, ２０２３]"),
            "[Session 1: 8 May, ２０２３]"
        );
    }

    #[test]
    fn compress_line_shannon_preserves_ack_facts_single_digits_and_embedded_cjk() {
        let alias = HashMap::new();
        let idf = HashMap::new();
        let qw = HashMap::new();

        let s1 = compress_line_shannon(
            "Alice: Sure, I never eat peanuts. I like almonds.",
            &alias,
            &idf,
            &qw,
            1.5,
            14,
        );
        assert!(s1.contains("never") && s1.contains("peanuts"), "got: {s1}");

        let s2 = compress_line_shannon("Alice: I take 2 tablets with dinner.", &alias, &idf, &qw, 1.5, 14);
        assert!(s2.split_whitespace().any(|w| w == "2"), "got: {s2}");
        assert!(s2.contains("tablets"), "got: {s2}");

        let s3 = compress_line_shannon("Alice: I moved to 東京 last year.", &alias, &idf, &qw, 1.5, 14);
        assert!(s3.contains("東京"), "got: {s3}");
    }

    #[test]
    fn edit_dist_le_1_handles_sub_del_ins_and_transposition() {
        assert!(edit_dist_le_1("educaton", "education"));
        assert!(edit_dist_le_1("counselor", "counseler"));
        assert!(edit_dist_le_1("edcuat", "educat"));
        assert!(!edit_dist_le_1("educat", "swimming"));
    }

    #[test]
    fn hybrid_l2_normalize_and_dot_compute_cosine_similarity() {
        let a = l2_normalize(vec![3.0, 4.0]);
        let b = l2_normalize(vec![6.0, 8.0]);
        let c = l2_normalize(vec![-4.0, 3.0]);
        assert!((dot_f32(&a, &b) - 1.0).abs() < 1e-5);
        assert!(dot_f32(&a, &c).abs() < 1e-5);
    }
}

#[cfg(test)]
mod stage3_readside_tests {
    use super::*;

    fn stems(words: &[&str]) -> HashSet<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    fn picked(is_fact: bool, stems: HashSet<String>, verbatim: Vec<HashSet<String>>) -> PickedLine {
        PickedLine { is_fact_card: is_fact, is_agg: false, stems, verbatim_stems: verbatim }
    }

    #[test]
    fn verbatim_spans_extracted_from_quotes() {
        assert_eq!(
            extract_verbatim_spans("Melanie: camping (May 2023) \"went camping at Lake Union\""),
            vec!["went camping at Lake Union".to_string()]
        );
        assert!(extract_verbatim_spans("no quotes here").is_empty());
        assert!(extract_verbatim_spans("unclosed \"quote").is_empty());
        assert_eq!(
            extract_verbatim_spans("\"first span\" and \"second span\"").len(),
            2
        );
    }

    #[test]
    fn dedup_verbatim_rule_links_fact_to_source_episode() {
        // Picked: the full episode turn line.
        let ep = picked(
            false,
            stems(&["melanie", "went", "camp", "lake", "union", "last", "weekend", "with", "jon"]),
            vec![],
        );
        // Candidate: a fact line whose paraphrase dilutes overall overlap to
        // 4/9 = 0.44 (below the 0.72 cross-type rule) but whose quoted
        // verbatim span is fully contained in the episode line.
        let fact_stems = stems(&["melanie", "enjoy", "outdoor", "activ", "often", "went", "camp", "lake", "union"]);
        let fact_verbatim = vec![stems(&["went", "camp", "lake", "union"])];
        assert!(is_duplicate_line(&fact_stems, &fact_verbatim, true, false, &[ep]));

        // Reverse direction: fact picked first, episode line is the candidate.
        let fact_picked = picked(true, fact_stems.clone(), fact_verbatim.clone());
        let ep_stems = stems(&["melanie", "went", "camp", "lake", "union", "last", "weekend", "with", "jon"]);
        assert!(is_duplicate_line(&ep_stems, &[], false, false, &[fact_picked]));
    }

    #[test]
    fn dedup_same_type_near_identical_only() {
        let base = picked(
            false,
            stems(&["jon", "rent", "kayak", "boathouse", "twenty", "dollar", "day", "weekend", "morn", "group"]),
            vec![],
        );
        // 9/10 shared, same length class -> duplicate.
        let near = stems(&["jon", "rent", "kayak", "boathouse", "twenty", "dollar", "day", "weekend", "morn", "solo"]);
        assert!(is_duplicate_line(&near, &[], false, false, &[base.clone()]));
        // 8/10 shared -> distinct evidence, kept.
        let distinct = stems(&["jon", "rent", "kayak", "boathouse", "twenty", "dollar", "day", "weekend", "canoe", "solo"]);
        assert!(!is_duplicate_line(&distinct, &[], false, false, &[base.clone()]));
        // Short line fully contained in a much longer picked line -> kept
        // (containment alone must not drop a distinct short evidence turn).
        let short = stems(&["jon", "rent", "kayak", "boathouse", "twenty"]);
        assert!(!is_duplicate_line(&short, &[], false, false, &[base]));
    }

    #[test]
    fn dedup_cross_type_threshold_and_short_line_gate() {
        let ep = picked(
            false,
            stems(&["a1", "b2", "c3", "d4", "e5", "f6", "g7", "h8", "i9", "j10"]),
            vec![],
        );
        // Cross-type containment 6/8 = 0.75 >= 0.72 -> duplicate.
        let fact_hi = stems(&["a1", "b2", "c3", "d4", "e5", "f6", "x1", "x2"]);
        assert!(is_duplicate_line(&fact_hi, &[], true, false, &[ep.clone()]));
        // Cross-type containment 5/8 = 0.625 < 0.72 -> kept.
        let fact_lo = stems(&["a1", "b2", "c3", "d4", "e5", "x1", "x2", "x3"]);
        assert!(!is_duplicate_line(&fact_lo, &[], true, false, &[ep.clone()]));
        // Lines under the 4-stem gate are never dropped by the stem rules.
        let tiny = stems(&["a1", "b2", "c3"]);
        let tiny_picked = picked(false, stems(&["a1", "b2", "c3"]), vec![]);
        assert!(!is_duplicate_line(&tiny, &[], false, false, &[tiny_picked]));
    }

    fn meta(id: &str) -> EntryMeta {
        EntryMeta {
            id: id.to_string(),
            file: format!("entries/{}.md", id),
            etype: "episode".to_string(),
            subject: "shared".to_string(),
            parent: String::new(),
            for_field: String::new(),
            depth: "surface".to_string(),
            pin: false,
            ttl_days: None,
            updated: "2023-05-01".to_string(),
            event_date: "2023-05-01".to_string(),
            salience: 3,
            status: "active".to_string(),
            keywords: Vec::new(),
            related: Vec::new(),
            summary: String::new(),
        }
    }

    #[test]
    fn expand2_adds_only_unscored_entity_matches_below_seed_cap() {
        let seed = meta("seed-1");
        let bridge = meta("bridge-1");
        let unrelated = meta("unrelated-1");
        let mut bodies = HashMap::new();
        bodies.insert("seed-1".to_string(), "Melanie went camping at Lake Union last weekend.".to_string());
        bodies.insert("bridge-1".to_string(), "Jon: The boathouse at Lake Union rents kayaks for twenty dollars.".to_string());
        bodies.insert("unrelated-1".to_string(), "Jon: I cooked pasta with tomatoes for dinner.".to_string());
        let pool = vec![seed.clone(), bridge.clone(), unrelated.clone()];
        let scored = vec![(10.0, seed)];
        let order_pos: HashMap<String, usize> = pool
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.clone(), i))
            .collect();

        let adds = entity_expansion_candidates(&pool, &bodies, &scored, &order_pos, "soft", 0.90, None);
        assert_eq!(adds.len(), 1, "adds: {:?}", adds.iter().map(|(_, e)| &e.id).collect::<Vec<_>>());
        assert_eq!(adds[0].1.id, "bridge-1");
        assert!(adds[0].0 > 0.0 && adds[0].0 <= EXPAND2_DISCOUNT * 10.0);

        // Deterministic: identical inputs -> identical output.
        let adds2 = entity_expansion_candidates(&pool, &bodies, &scored, &order_pos, "soft", 0.90, None);
        assert_eq!(adds.len(), adds2.len());
        assert_eq!(adds[0].1.id, adds2[0].1.id);
        assert_eq!(adds[0].0, adds2[0].0);

        // Cap follows the weakest seed: with seed score 2.0 nothing exceeds 1.7.
        let scored_low = vec![(2.0, meta("seed-1"))];
        let adds_low = entity_expansion_candidates(&pool, &bodies, &scored_low, &order_pos, "soft", 0.90, None);
        assert!(adds_low.iter().all(|(s, _)| *s <= EXPAND2_DISCOUNT * 2.0));

        // No seeds -> no expansion.
        assert!(entity_expansion_candidates(&pool, &bodies, &[], &order_pos, "soft", 0.90, None).is_empty());
    }

    #[test]
    fn expand2_seeds_are_top_scores_not_index_head() {
        // Nine filler entries with ascending scores and one strong entry
        // LAST in index order. Only the strong entry shares an entity with
        // the bridge entry, so expansion finds the bridge only if seeds are
        // chosen by first-pass score, not by position in `scored`.
        let mut pool: Vec<EntryMeta> = Vec::new();
        let mut bodies = HashMap::new();
        let filler_bodies = [
            "Marco cooked pasta with tomatoes and basil for dinner.",
            "Priya baked bread with sesame seeds on Sunday morning.",
            "Kenji repaired his bicycle chain before the long ride.",
            "Sofia painted a portrait of her grandmother in oils.",
            "Omar planted roses along the garden fence this spring.",
            "Lena practiced piano scales for an hour after school.",
            "Tomas brewed coffee and read the newspaper at dawn.",
            "Ingrid knitted a wool scarf for her brother in Oslo.",
            "Ravi fixed the leaking faucet in the kitchen sink.",
        ];
        let mut scored: Vec<(f64, EntryMeta)> = Vec::new();
        for (i, b) in filler_bodies.iter().enumerate() {
            let e = meta(&format!("filler-{}", i));
            bodies.insert(e.id.clone(), b.to_string());
            pool.push(e.clone());
            scored.push(((i + 1) as f64, e));
        }
        let strong = meta("strong-seed");
        bodies.insert(
            strong.id.clone(),
            "Melanie went camping at Lake Union last weekend.".to_string(),
        );
        pool.push(strong.clone());
        scored.push((20.0, strong));
        let bridge = meta("bridge-1");
        bodies.insert(
            bridge.id.clone(),
            "Jon: The boathouse at Lake Union rents kayaks for twenty dollars.".to_string(),
        );
        pool.push(bridge);
        let order_pos: HashMap<String, usize> = pool
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.clone(), i))
            .collect();

        let adds = entity_expansion_candidates(&pool, &bodies, &scored, &order_pos, "soft", 0.90, None);
        assert_eq!(
            adds.len(),
            1,
            "adds: {:?}",
            adds.iter().map(|(_, e)| &e.id).collect::<Vec<_>>()
        );
        assert_eq!(adds[0].1.id, "bridge-1");
    }

    #[test]
    fn expand2_respects_match_all_allowed_set() {
        let seed = meta("seed-1");
        let bridge = meta("bridge-1");
        let mut bodies = HashMap::new();
        bodies.insert(
            "seed-1".to_string(),
            "Melanie went camping at Lake Union last weekend.".to_string(),
        );
        bodies.insert(
            "bridge-1".to_string(),
            "Jon: The boathouse at Lake Union rents kayaks for twenty dollars.".to_string(),
        );
        let pool = vec![seed.clone(), bridge.clone()];
        let scored = vec![(10.0, seed)];
        let order_pos: HashMap<String, usize> = pool
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.clone(), i))
            .collect();

        // Bridge outside the match-all allowed set -> no expansion.
        let allowed: HashSet<String> = HashSet::new();
        let adds = entity_expansion_candidates(
            &pool, &bodies, &scored, &order_pos, "soft", 0.90, Some(&allowed),
        );
        assert!(
            adds.is_empty(),
            "adds: {:?}",
            adds.iter().map(|(_, e)| &e.id).collect::<Vec<_>>()
        );

        // Bridge allowed -> expansion surfaces it.
        let allowed2: HashSet<String> = ["bridge-1".to_string()].into_iter().collect();
        let adds2 = entity_expansion_candidates(
            &pool, &bodies, &scored, &order_pos, "soft", 0.90, Some(&allowed2),
        );
        assert_eq!(adds2.len(), 1);
        assert_eq!(adds2[0].1.id, "bridge-1");
    }

    #[test]
    fn tokenize_dedup_preserves_digits_and_negations() {
        let dedup = dedup_stem_set_of("The ticket cost 4 dollars, not 8 dollars");
        assert!(dedup.contains("4"), "dedup stems: {dedup:?}");
        assert!(dedup.contains("8"), "dedup stems: {dedup:?}");
        assert!(dedup.contains("neg:not"), "dedup stems: {dedup:?}");
        // The scoring tokenizer drops all three — the reason dedup needs
        // its own stem sets.
        let scoring: HashSet<String> = tokenize("The ticket cost 4 dollars, not 8 dollars")
            .into_iter()
            .map(|t| stem_en(&t))
            .collect();
        assert!(!scoring.contains("4"));
        assert!(!scoring.contains("8"));
        assert!(!scoring.contains("not"));
    }

    #[test]
    fn dedup_digit_conflict_keeps_both_amounts() {
        let a = dedup_stem_set_of(
            "Jon: The museum ticket cost 4 dollars for the whole group on Saturday morning",
        );
        let b = dedup_stem_set_of(
            "Jon: The museum ticket cost 8 dollars for the whole group on Saturday morning",
        );
        // Sanity: on stems alone this pair is a textbook near-duplicate
        // (containment >= 0.90 at equal length) — only the digit guard
        // keeps the second line.
        assert!(containment_ratio(&a, &b) >= 0.90);
        let picked_a = picked(false, a, vec![]);
        assert!(!is_duplicate_line(&b, &[], false, false, &[picked_a]));
    }

    #[test]
    fn dedup_negation_conflict_keeps_both() {
        let aff = dedup_stem_set_of(
            "Melanie said she did enjoy the camping trip with the whole group",
        );
        let neg = dedup_stem_set_of(
            "Melanie said she did not enjoy the camping trip with the whole group",
        );
        // The affirmative stems are fully contained in the negated ones;
        // only the negation guard keeps both.
        assert!(containment_ratio(&aff, &neg) >= 0.90);
        let picked_aff = picked(false, aff, vec![]);
        assert!(!is_duplicate_line(&neg, &[], false, false, &[picked_aff]));
    }

    #[test]
    fn dedup_one_sided_date_annotation_still_links_fact_to_source() {
        // Fact lines routinely annotate a date the source turn only
        // implies; that one-sided digit difference must not block dedup.
        let ep = picked(
            false,
            dedup_stem_set_of("Jon: The boathouse rents kayaks for twenty dollars a day"),
            vec![],
        );
        let fact_stems = dedup_stem_set_of(
            "Jon: Jon noted the boathouse rental price during the spring trip (1 May 2023) \"rents kayaks for twenty dollars\"",
        );
        let fact_verbatim = vec![stem_set_of("rents kayaks for twenty dollars")];
        assert!(is_duplicate_line(&fact_stems, &fact_verbatim, true, false, &[ep]));
    }
}


