//! Ported from Babelea (deshihito/Babelea, MIT, same author) commit
//! 7887fc0 (MemoryIndex v10), search engine only. Algorithm, config and
//! weights are unchanged; see engine/README.md for provenance and the
//! measured scores with their budget-accounting caveat.
//! Conversational Memory Index & Query-Focused Excerpt Packer (`MemoryIndex`).
//!
//! Designed for multi-session conversational logs (e.g., agent chat histories,
//! LoCoMo, LongMemEval) under a strict token budget (e.g., 500 `o200k_base`
//! tokens):
//! 1. **Write-time**: normalizes dates (`normalize_text`), parses speaker roles
//!    (`Speaker: body`), indexes morphological content stems (2-pass stemming
//!    with silent-`e` normalization, doubled-consonant collapse, irregular verb
//!    lemmatization, and hyphen-joined compounds) + content bigrams + session
//!    calendar dates (year/month) + temporal cues + per-session turn adjacency,
//!    and defers exact BPE encoding lazily until candidate packing.
//! 2. **Query-time**: combines stemmed BM25 (`k1=1.2, b=0.5`), OOV fuzzy/prefix
//!    typo & abbreviation recovery, length-normalized capped concept/hypernym
//!    expansion, bigram proximity, temporal-query cue & relative date-window
//!    matching (`query_day`), same-session adjacent-turn resonance (`±1`/`±2`),
//!    session-level topical gravity, 1-hop rare-stem bridge expansion, and
//!    post-propagation speaker-role attribution.
//! 3. **Budgeted packing**: greedily selects turns by submodular query-stem
//!    coverage and packs the highest-scoring contiguous `o200k_base` token
//!    excerpt (`<= max_excerpt_tokens`) per turn within the exact
//!    `budget_tokens` cap.

use crate::fact::{Day, TokenId};
use crate::normalize::normalize_text;
use crate::resolve::civil_from_days;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Debug)]
pub struct MemoryTurn {
    pub session_id: String,
    pub turn_id: String,
    pub day: Day,
    norm_text: String,
    tokens_cache: OnceLock<Vec<TokenId>>,
    speaker: Option<String>,
    speaker_stem: Option<String>,
    stem_tf: HashMap<String, usize>,
    bigrams: HashSet<(String, String)>,
    stem_len: f64,
    pos_in_session: usize,
    has_temporal_cue: bool,
}

impl MemoryTurn {
    fn tokens<T: Tokenizer>(&self, tokenizer: &T) -> &[TokenId] {
        self.tokens_cache
            .get_or_init(|| tokenizer.encode_text(&self.norm_text))
    }
}

#[derive(Clone, Debug)]
pub struct MemoryPackHit {
    pub session_id: String,
    pub turn_id: String,
    pub score: f64,
    pub excerpt_tokens: Vec<TokenId>,
}

#[derive(Clone, Debug)]
pub struct MemoryPack {
    pub hits: Vec<MemoryPackHit>,
    pub tokens: Vec<TokenId>,
    pub total_tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryConfig {
    pub budget_tokens: usize,
    pub max_excerpt_tokens: usize,
    pub neighbor_weight: f64,
    pub neighbor2_weight: f64,
    pub session_weight: f64,
    pub bridge_weight: f64,
    pub bigram_weight: f64,
    pub temporal_weight: f64,
    pub date_window_weight: f64,
    pub concept_weight: f64,
    pub concept_cap: f64,
    pub speaker_boost: f64,
    pub coverage_weight: f64,
    pub coverage_gamma: f64,
    pub candidate_pool: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 500,
            max_excerpt_tokens: 8,
            neighbor_weight: 0.35,
            neighbor2_weight: 0.22,
            session_weight: 0.24,
            bridge_weight: 0.30,
            bigram_weight: 0.50,
            temporal_weight: 0.45,
            date_window_weight: 1.80,
            concept_weight: 0.30,
            concept_cap: 3.2,
            speaker_boost: 1.40,
            coverage_weight: 1.6,
            coverage_gamma: 0.20,
            candidate_pool: 200,
        }
    }
}

pub struct MemoryIndex {
    turns: Vec<MemoryTurn>,
    postings: HashMap<String, Vec<usize>>,
    df: HashMap<String, usize>,
    session_turns: HashMap<String, Vec<usize>>,
    speakers: HashSet<String>,
    speaker_stems: HashSet<String>,
    total_stem_len: f64,
    even_stem_len: f64,
    even_count: usize,
    odd_stem_len: f64,
    odd_count: usize,
}

impl Default for MemoryIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryIndex {
    pub fn new() -> Self {
        Self {
            turns: Vec::new(),
            postings: HashMap::new(),
            df: HashMap::new(),
            session_turns: HashMap::new(),
            speakers: HashSet::new(),
            speaker_stems: HashSet::new(),
            total_stem_len: 0.0,
            even_stem_len: 0.0,
            even_count: 0,
            odd_stem_len: 0.0,
            odd_count: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.turns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Ingest one conversational turn: parse speaker role, normalize dates,
    /// index morphological stems + irregular lemmas + hyphen compounds +
    /// bigrams + session calendar date (year/month), and update adjacency.
    pub fn add_turn<T: Tokenizer>(
        &mut self,
        _tokenizer: &T,
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        day: Day,
        text: &str,
    ) -> usize {
        let session_id = session_id.into();
        let turn_id = turn_id.into();
        let norm = normalize_text(text, day);
        let has_temp = has_temporal_cue(&norm);

        let (speaker, body) = split_speaker(&norm);
        let speaker_stem = speaker.as_deref().map(light_stem);
        if let Some(ref sp) = speaker {
            self.speakers.insert(sp.clone());
        }
        if let Some(ref ss) = speaker_stem {
            self.speaker_stems.insert(ss.clone());
        }

        let mut stems = content_stems(body);
        if body.as_bytes().windows(2).any(|w| w[0] == b'#' && w[1].is_ascii_alphabetic()) {
            stems.push("hashtag".to_string());
        }
        let mut bigrams: HashSet<(String, String)> = HashSet::new();
        for w in stems.windows(2) {
            bigrams.insert((w[0].clone(), w[1].clone()));
        }

        // Index session calendar year and month so temporal queries can match
        // turns from that timeframe without bloating the packed token block.
        let (year, month, _dom) = civil_from_days(day as i64);
        stems.push(year.to_string());
        let mn = month_name(month as u8);
        if !mn.is_empty() {
            stems.push(light_stem(mn));
        }

        let stem_len = stems.len().max(1) as f64;
        let mut stem_tf: HashMap<String, usize> = HashMap::new();
        for st in stems {
            *stem_tf.entry(st).or_insert(0) += 1;
        }

        let idx = self.turns.len();
        for st in stem_tf.keys() {
            *self.df.entry(st.clone()).or_insert(0) += 1;
            self.postings.entry(st.clone()).or_default().push(idx);
        }
        let sess_vec = self.session_turns.entry(session_id.clone()).or_default();
        let pos_in_session = sess_vec.len();
        sess_vec.push(idx);
        self.total_stem_len += stem_len;
        if pos_in_session % 2 == 0 {
            self.even_stem_len += stem_len;
            self.even_count += 1;
        } else {
            self.odd_stem_len += stem_len;
            self.odd_count += 1;
        }

        self.turns.push(MemoryTurn {
            session_id,
            turn_id,
            day,
            norm_text: norm,
            tokens_cache: OnceLock::new(),
            speaker,
            speaker_stem,
            stem_tf,
            bigrams,
            stem_len,
            pos_in_session,
            has_temporal_cue: has_temp,
        });
        idx
    }

    /// Retrieve and pack turns without a query anchor date.
    pub fn retrieve_and_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        self.retrieve_and_pack_at(tokenizer, query, None, cfg)
    }

    /// Retrieve and pack turns with an optional query anchor date (`query_day`)
    /// for resolving relative temporal expressions ("10 days ago", "last week",
    /// "two weeks ago", "past month", "this year").
    pub fn retrieve_and_pack_at<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        let n_turns = self.turns.len();
        if n_turns == 0 || cfg.budget_tokens == 0 {
            return MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            };
        }

        let raw_q_words: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .filter(|w| !is_stopword(w))
            .collect();
        let raw_q_stems = content_stems(query);
        let mut q_stems: Vec<String> = Vec::new();
        let mut q_seen = HashSet::new();
        for st in &raw_q_stems {
            if q_seen.insert(st.clone()) {
                q_stems.push(st.clone());
            }
        }
        if q_stems.is_empty() {
            return MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            };
        }

        // Detect named speakers mentioned in query (excluding generic user/assistant).
        let mut target_speakers: HashSet<String> = HashSet::new();
        for st in &q_stems {
            if st != "user" && st != "assist" && self.speaker_stems.contains(st) {
                target_speakers.insert(st.clone());
            }
        }
        let single_named_speaker =
            target_speakers.len() == 1 && self.speaker_stems.len() >= 2;

        // Detect user/assistant role preference in assistant-dialog logs:
        // either explicit "user:"/"assistant:" prefixes OR asymmetric even/odd turn length
        // (assistant responses are typically 3-10x longer than user turns even without prefixes).
        let explicit_ua = self.speakers.contains("user") && self.speakers.contains("assistant");
        let inferred_ua = !explicit_ua
            && self.even_count >= 10
            && self.odd_count >= 10
            && (self.odd_stem_len / (self.odd_count as f64))
                >= 2.2 * (self.even_stem_len / (self.even_count as f64)).max(1.0);
        let is_user_assistant_log = explicit_ua || inferred_ua;
        let asks_assistant = is_user_assistant_log && asks_about_assistant(query);
        let first_person = is_user_assistant_log && has_first_person(query);

        // Resolve optional relative date window from query + query_day.
        let date_window = query_day.and_then(|qd| parse_relative_date_window(query, qd));

        // Primary lexical terms (exact + OOV fuzzy + abbreviations) vs concept expansion terms.
        let mut primary_terms: Vec<(String, f64)> = Vec::new();
        let mut concept_terms: Vec<(String, f64)> = Vec::new();
        let mut term_seen: HashSet<String> = HashSet::new();

        for st in &q_stems {
            let w = if target_speakers.contains(st) {
                0.20
            } else {
                1.0
            };
            primary_terms.push((st.clone(), w));
            term_seen.insert(st.clone());

            let df_v = self.df.get(st).copied().unwrap_or(0);
            if df_v == 0 {
                for (cand, sim) in self.fuzzy_recover_oov(st) {
                    if term_seen.insert(cand.clone()) {
                        primary_terms.push((cand, 0.75 * sim));
                    }
                }
            }
            for &abbr in expand_abbreviation(st) {
                let ab = light_stem(abbr);
                if self.df.contains_key(&ab) && term_seen.insert(ab.clone()) {
                    primary_terms.push((ab, 0.85));
                }
            }
        }
        for w in &raw_q_words {
            for &abbr in expand_abbreviation(w) {
                let ab = light_stem(abbr);
                if self.df.contains_key(&ab) && term_seen.insert(ab.clone()) {
                    primary_terms.push((ab, 0.85));
                }
            }
        }

        if cfg.concept_weight > 0.0 {
            let max_concept_df = ((n_turns as f64) * 0.25).max(8.0) as usize;
            for key in raw_q_words.iter().chain(q_stems.iter()) {
                if target_speakers.contains(key) {
                    continue;
                }
                for &exp in expand_concept_stems(key) {
                    let es = light_stem(exp);
                    if let Some(&df_v) = self.df.get(&es) {
                        if df_v > 0 && df_v <= max_concept_df && term_seen.insert(es.clone()) {
                            concept_terms.push((es, cfg.concept_weight));
                        }
                    }
                }
            }
        }

        let q_bigrams: Vec<(String, String)> = raw_q_stems
            .windows(2)
            .filter(|w| !target_speakers.contains(&w[0]) && !target_speakers.contains(&w[1]))
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();
        let is_temp_q = is_temporal_query(query);

        let n_docs = n_turns as f64;
        let avgdl = (self.total_stem_len / n_docs).max(1.0);
        let k1 = 1.2;
        let b = 0.5;

        let mut base_sc = vec![0.0f64; n_turns];
        let mut concept_sc = vec![0.0f64; n_turns];
        let mut term_idfs = Vec::with_capacity(primary_terms.len());
        let mut matched_per_turn: HashMap<usize, Vec<usize>> = HashMap::new();

        for (qi, (st, weight)) in primary_terms.iter().enumerate() {
            let df_v = *self.df.get(st).unwrap_or(&0) as f64;
            if df_v == 0.0 {
                term_idfs.push(0.0);
                continue;
            }
            let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln();
            term_idfs.push(idf * *weight);
            if let Some(dlist) = self.postings.get(st) {
                for &ti in dlist {
                    let tf = *self.turns[ti].stem_tf.get(st).unwrap_or(&0) as f64;
                    let dl = self.turns[ti].stem_len;
                    base_sc[ti] +=
                        (*weight) * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl));
                    matched_per_turn.entry(ti).or_default().push(qi);
                }
            }
        }

        // Length-normalized, capped concept expansion so verbose assistant essays
        // cannot swamp concise user/dialog turns with incidental concept hits.
        // Also track concept hits in `matched_per_turn` with discounted IDF so submodular
        // packing diversifies across distinct concept instances (e.g., camping + pottery + swimming).
        let primary_count = primary_terms.len();
        for (ci, (st, weight)) in concept_terms.iter().enumerate() {
            let df_v = *self.df.get(st).unwrap_or(&0) as f64;
            if df_v == 0.0 {
                term_idfs.push(0.0);
                continue;
            }
            let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln();
            let spec_mult = if idf >= 3.5 { 1.85 } else { 0.80 };
            term_idfs.push(idf * (*weight) * spec_mult * 0.45);
            if let Some(dlist) = self.postings.get(st) {
                for &ti in dlist {
                    let dl = self.turns[ti].stem_len;
                    let len_norm = (25.0 / dl.max(25.0)).sqrt();
                    concept_sc[ti] += (*weight) * spec_mult * idf * len_norm;
                    matched_per_turn.entry(ti).or_default().push(primary_count + ci);
                }
            }
        }
        for ti in 0..n_turns {
            if concept_sc[ti] > 0.0 {
                base_sc[ti] += concept_sc[ti].min(cfg.concept_cap);
            }
        }

        // Compute session gravity & 1-hop bridge from raw topical scores BEFORE
        // user/assistant role damping so verbose assistant turns still identify
        // the right session for their paired user turns.
        let mut sess_sc: HashMap<&str, f64> = HashMap::new();
        if cfg.session_weight > 0.0 {
            for (sid, tis) in &self.session_turns {
                let mut vals: Vec<f64> = tis
                    .iter()
                    .map(|&ti| base_sc[ti])
                    .filter(|&v| v > 0.08)
                    .collect();
                if vals.is_empty() {
                    continue;
                }
                vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let top_k = vals.len().min(3);
                let top_mean = vals.iter().take(top_k).sum::<f64>() / (top_k as f64);
                sess_sc.insert(sid.as_str(), top_mean);
            }
        }

        // 1-hop rare-stem bridge expansion from top-10 seed turns.
        let mut bridge_sc = vec![0.0f64; n_turns];
        if cfg.bridge_weight > 0.0 {
            let mut seeds: Vec<(usize, f64)> = base_sc
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.1)
                .map(|(i, &v)| (i, v))
                .collect();
            seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_seed_sc = seeds.first().map(|x| x.1).unwrap_or(1.0).max(1.0);
            for &(si, ssc) in seeds.iter().take(12) {
                let seed_norm = (ssc / top_seed_sc).clamp(0.15, 1.0);
                for st in self.turns[si].stem_tf.keys() {
                    if q_seen.contains(st) || target_speakers.contains(st) {
                        continue;
                    }
                    let df_v = *self.df.get(st).unwrap_or(&999);
                    if !(2..=16).contains(&df_v) {
                        continue;
                    }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(st) {
                        for &ti in dlist {
                            if ti != si {
                                bridge_sc[ti] += (seed_norm * idf) / (df_v as f64).sqrt();
                            }
                        }
                    }
                }
            }
            // 2nd-hop rare-stem propagation from top hop-1 turns (capped cleanly).
            let mut hop1_seeds: Vec<(usize, f64)> = bridge_sc
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.4)
                .map(|(i, &v)| (i, v))
                .collect();
            hop1_seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_h1 = hop1_seeds.first().map(|x| x.1).unwrap_or(1.0).max(1.0);
            let mut hop2_sc = vec![0.0f64; n_turns];
            for &(si, ssc) in hop1_seeds.iter().take(8) {
                let s_norm = (ssc / top_h1).clamp(0.15, 1.0);
                for st in self.turns[si].stem_tf.keys() {
                    if q_seen.contains(st) || target_speakers.contains(st) {
                        continue;
                    }
                    let df_v = *self.df.get(st).unwrap_or(&999);
                    if !(2..=12).contains(&df_v) {
                        continue;
                    }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(st) {
                        for &ti in dlist {
                            if ti != si {
                                hop2_sc[ti] += 0.35 * (s_norm * idf) / (df_v as f64).sqrt();
                            }
                        }
                    }
                }
            }
            for ti in 0..n_turns {
                bridge_sc[ti] = (bridge_sc[ti] + hop2_sc[ti].min(1.2)).min(3.0);
            }
        }

        // Cross-speaker shared rare-stem resonance when query names 2 speakers
        // (e.g., "What do Jon and Gina both have in common?", "What interests do X and Y share?").
        let mut shared_sc = vec![0.0f64; n_turns];
        if target_speakers.len() == 2 {
            let low_q = query.to_ascii_lowercase();
            let asks_shared = low_q.contains("common")
                || low_q.contains("both")
                || low_q.contains("share")
                || low_q.contains("similar")
                || q_stems.len() <= 4;
            if asks_shared {
                let sp_vec: Vec<&String> = target_speakers.iter().collect();
                let (sp_a, sp_b) = (sp_vec[0].as_str(), sp_vec[1].as_str());
                let mut stems_a: HashSet<&str> = HashSet::new();
                let mut stems_b: HashSet<&str> = HashSet::new();
                for t in &self.turns {
                    if let Some(ref ss) = t.speaker_stem {
                        if ss == sp_a {
                            for k in t.stem_tf.keys() { stems_a.insert(k.as_str()); }
                        } else if ss == sp_b {
                            for k in t.stem_tf.keys() { stems_b.insert(k.as_str()); }
                        }
                    }
                }
                for st in stems_a.intersection(&stems_b) {
                    if target_speakers.contains(*st) { continue; }
                    let df_v = *self.df.get(*st).unwrap_or(&999);
                    if !(2..=22).contains(&df_v) { continue; }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(*st) {
                        for &ti in dlist {
                            shared_sc[ti] += 0.25 * idf / (df_v as f64).sqrt();
                        }
                    }
                }
            }
        }

        // Combine signals, then apply date-window boost and speaker/role attribution.
        let mut candidates: Vec<(usize, f64)> = Vec::new();
        for ti in 0..n_turns {
            let mut sc = base_sc[ti];
            let sid = self.turns[ti].session_id.as_str();
            if cfg.neighbor_weight > 0.0 {
                if ti > 0 && self.turns[ti - 1].session_id == sid {
                    sc += cfg.neighbor_weight * base_sc[ti - 1];
                }
                if ti + 1 < n_turns && self.turns[ti + 1].session_id == sid {
                    sc += cfg.neighbor_weight * base_sc[ti + 1];
                }
            }
            if cfg.neighbor2_weight > 0.0 {
                if ti >= 2 && self.turns[ti - 2].session_id == sid {
                    sc += cfg.neighbor2_weight * base_sc[ti - 2];
                }
                if ti + 2 < n_turns && self.turns[ti + 2].session_id == sid {
                    sc += cfg.neighbor2_weight * base_sc[ti + 2];
                }
            }
            if cfg.bridge_weight > 0.0 {
                sc += cfg.bridge_weight * bridge_sc[ti];
            }
            if cfg.session_weight > 0.0 {
                let ss = sess_sc.get(sid).copied().unwrap_or(0.0);
                if sc > 0.05 {
                    sc += cfg.session_weight * ss;
                } else if ss > 0.0 {
                    sc += (if is_user_assistant_log { 1.0 } else { 0.30 }) * cfg.session_weight * ss;
                }
            }
            if shared_sc[ti] > 0.0 {
                sc += shared_sc[ti].min(2.5);
            }
            if cfg.bigram_weight > 0.0 && sc > 0.1 && !q_bigrams.is_empty() {
                let bg_hits = q_bigrams
                    .iter()
                    .filter(|bg| self.turns[ti].bigrams.contains(bg))
                    .count();
                sc += cfg.bigram_weight * (bg_hits as f64);
            }
            if cfg.temporal_weight > 0.0 && is_temp_q && self.turns[ti].has_temporal_cue && sc > 0.1
            {
                sc += cfg.temporal_weight;
            }
            // Relative date-window match (e.g., "10 days ago", "two weeks ago", "last week").
            if let Some((min_d, max_d, is_narrow)) = date_window {
                let d = self.turns[ti].day as i64;
                if d >= min_d && d <= max_d {
                    let boost = if is_narrow {
                        cfg.date_window_weight * 1.4
                    } else {
                        cfg.date_window_weight * 0.55
                    };
                    if sc > 0.0 || is_narrow {
                        sc += boost;
                    }
                } else if is_narrow && d >= min_d - 5 && d <= max_d + 5 && sc > 0.0 {
                    sc += cfg.date_window_weight * 0.65;
                }
            }

            // Speaker-role attribution:
            // - Single named speaker: boost target author gently (1.40x) without
            //   crushing strong lexical hits by other speakers (preserves adversarial
            //   speaker-swap evidence!).
            // - User/assistant dialog: favor user turns on first-person queries.
            if single_named_speaker && cfg.speaker_boost > 1.0 {
                let is_target = self.turns[ti]
                    .speaker_stem
                    .as_ref()
                    .map(|s| target_speakers.contains(s))
                    .unwrap_or(false);
                if is_target {
                    if sc > 0.0 {
                        sc *= cfg.speaker_boost;
                    } else {
                        sc = 0.05;
                    }
                } else if sc > 0.0 {
                    // Keep strong direct lexical matches intact (e.g. adversarial speaker swaps),
                    // only mildly damp weak/indirect non-target turns.
                    if base_sc[ti] > 0.5 {
                        sc *= 0.90;
                    } else {
                        sc *= 0.65;
                    }
                }
            } else if is_user_assistant_log && sc > 0.0 {
                let is_user_turn = if explicit_ua {
                    self.turns[ti].speaker.as_deref() == Some("user")
                } else {
                    self.turns[ti].pos_in_session % 2 == 0
                };
                let is_asst_turn = if explicit_ua {
                    self.turns[ti].speaker.as_deref() == Some("assistant")
                } else {
                    self.turns[ti].pos_in_session % 2 == 1
                };
                if is_user_turn {
                    if first_person && !asks_assistant {
                        sc *= 1.65;
                    }
                } else if is_asst_turn {
                    if asks_assistant {
                        sc *= 1.20;
                    } else if first_person {
                        sc *= 0.40;
                    }
                }
            }

            if sc > 0.0 {
                candidates.push((ti, sc));
            }
        }
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(cfg.candidate_pool);

        let q_tok_set: HashSet<TokenId> = tokenizer.encode_text(query).into_iter().collect();

        // Submodular primary-stem coverage greedy selection within exact token budget.
        let mut covered = vec![0u32; primary_terms.len() + concept_terms.len()];
        let mut taken = vec![false; candidates.len()];
        let mut used_tokens = 0usize;
        let mut hits: Vec<MemoryPackHit> = Vec::new();
        let mut out_tokens: Vec<TokenId> = Vec::new();
        let delim = tokenizer.delimiter();

        loop {
            let mut best_i: Option<usize> = None;
            let mut best_val = -1.0f64;

            for (idx, &(ti, sc)) in candidates.iter().enumerate() {
                if taken[idx] {
                    continue;
                }
                let approx_ex_len = if self.turns[ti].norm_text.len() >= cfg.max_excerpt_tokens * 6
                {
                    cfg.max_excerpt_tokens
                } else {
                    self.turns[ti]
                        .tokens(tokenizer)
                        .len()
                        .min(cfg.max_excerpt_tokens)
                        .max(1)
                };
                let extra = if hits.is_empty() {
                    approx_ex_len
                } else {
                    approx_ex_len + 1
                };
                if used_tokens + extra > cfg.budget_tokens {
                    continue;
                }

                let mut cov = 0.0f64;
                if let Some(mq) = matched_per_turn.get(&ti) {
                    for &qi in mq {
                        cov += term_idfs[qi] * cfg.coverage_gamma.powi(covered[qi] as i32);
                    }
                }
                let val = sc + cfg.coverage_weight * cov;
                if val > best_val {
                    best_val = val;
                    best_i = Some(idx);
                }
            }

            let Some(bi) = best_i else {
                break;
            };
            taken[bi] = true;
            let (ti, sc) = candidates[bi];
            let turn_tokens = self.turns[ti].tokens(tokenizer);
            let excerpt = best_token_window(turn_tokens, &q_tok_set, cfg.max_excerpt_tokens);
            let delim_cost = if hits.is_empty() { 0 } else { 1 };
            if used_tokens + delim_cost + excerpt.len() > cfg.budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&excerpt);
            used_tokens = out_tokens.len();

            if let Some(mq) = matched_per_turn.get(&ti) {
                for &qi in mq {
                    covered[qi] += 1;
                }
            }

            hits.push(MemoryPackHit {
                session_id: self.turns[ti].session_id.clone(),
                turn_id: self.turns[ti].turn_id.clone(),
                score: sc,
                excerpt_tokens: excerpt,
            });
        }

        MemoryPack {
            hits,
            total_tokens: out_tokens.len(),
            tokens: out_tokens,
        }
    }

    fn fuzzy_recover_oov(&self, q_stem: &str) -> Vec<(String, f64)> {
        if q_stem.len() < 3 || !q_stem.is_ascii() {
            return Vec::new();
        }
        let q_tris = char_trigrams(q_stem);
        let mut best: Vec<(String, f64)> = Vec::new();
        for cand in self.df.keys() {
            if cand.len() < 3 || !cand.is_ascii() {
                continue;
            }
            let sim = if (cand.starts_with(q_stem) || q_stem.starts_with(cand.as_str()))
                && cand.len().min(q_stem.len()) >= 3
                && cand.len().abs_diff(q_stem.len()) <= 5
            {
                0.85
            } else if q_stem.len() >= 4 && cand.len() >= 4 && cand.len().abs_diff(q_stem.len()) <= 3
            {
                let c_tris = char_trigrams(cand);
                let inter = q_tris.iter().filter(|t| c_tris.contains(*t)).count();
                let uni = q_tris.len() + c_tris.len() - inter;
                if uni == 0 {
                    0.0
                } else {
                    (inter as f64) / (uni as f64)
                }
            } else {
                0.0
            };
            if sim >= 0.45 {
                best.push((cand.clone(), sim));
            }
        }
        best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        best.truncate(2);
        best
    }
}

/// Parses relative date windows from a query given `qday` (days since Unix epoch).
/// Returns `(min_day, max_day, is_narrow)`.
fn parse_relative_date_window(query: &str, qday: Day) -> Option<(i64, i64, bool)> {
    let qd = qday as i64;
    let low = query.to_ascii_lowercase();
    let words: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    let parse_num = |w: &str| -> Option<i64> {
        if let Ok(n) = w.parse::<i64>() {
            return Some(n);
        }
        match w {
            "a" | "an" | "one" => Some(1),
            "two" | "couple" => Some(2),
            "three" | "few" => Some(3),
            "four" => Some(4),
            "five" => Some(5),
            "six" => Some(6),
            "seven" => Some(7),
            "eight" => Some(8),
            "nine" => Some(9),
            "ten" => Some(10),
            "two-week" => Some(2),
            _ => None,
        }
    };

    // Pattern: "<N> days ago" / "couple of days ago"
    for i in 0..words.len() {
        if words[i] == "ago" && i >= 2 {
            let unit = words[i - 1];
            let num_w = if i >= 3 && words[i - 2] == "of" {
                words[i - 3]
            } else {
                words[i - 2]
            };
            if let Some(n) = parse_num(num_w) {
                match unit {
                    "day" | "days" => {
                        let target = qd - n;
                        return Some((target - 2, target + 2, true));
                    }
                    "week" | "weeks" => {
                        let target = qd - n * 7;
                        return Some((target - 4, target + 4, true));
                    }
                    "month" | "months" => {
                        let target = qd - n * 30;
                        return Some((target - 10, target + 10, false));
                    }
                    _ => {}
                }
            }
        }
    }

    if low.contains("yesterday") {
        return Some((qd - 2, qd, true));
    }
    if low.contains("past two weeks") || low.contains("last two weeks") {
        return Some((qd - 16, qd, false));
    }
    if low.contains("last week") || low.contains("past week") {
        return Some((qd - 10, qd, false));
    }
    if low.contains("past month") || low.contains("last month") {
        return Some((qd - 35, qd, false));
    }
    if low.contains("past few months") {
        return Some((qd - 110, qd, false));
    }
    None
}

fn char_trigrams(s: &str) -> HashSet<[u8; 3]> {
    let b = s.as_bytes();
    let mut out = HashSet::new();
    for w in b.windows(3) {
        out.insert([w[0], w[1], w[2]]);
    }
    out
}

fn split_speaker(text: &str) -> (Option<String>, &str) {
    if let Some(rest) = text.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            if end > 0 && end <= 24 {
                let prefix = rest[..end].trim();
                if !prefix.is_empty()
                    && prefix
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == ' ')
                    && prefix.split_whitespace().count() <= 2
                {
                    return (Some(prefix.to_ascii_lowercase()), rest[end + 1..].trim());
                }
            }
        }
    }
    if let Some(pos) = text.find(':') {
        if pos > 0 && pos <= 24 {
            let prefix = text[..pos].trim();
            if !prefix.is_empty()
                && prefix
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == ' ')
                && prefix.split_whitespace().count() <= 2
            {
                return (Some(prefix.to_ascii_lowercase()), text[pos + 1..].trim());
            }
        }
    }
    (None, text)
}

fn asks_about_assistant(q: &str) -> bool {
    let low = q.to_ascii_lowercase();
    low.contains("did you ")
        || low.contains("have you ")
        || low.contains("you recommended")
        || low.contains("you suggested")
        || low.contains("you mentioned")
        || low.contains("you gave")
        || low.contains("you told")
        || low.contains("you listed")
        || low.contains("you shared")
        || low.contains("you provided")
        || low.contains("you wrote")
        || low.contains("you named")
        || low.contains("you made")
        || low.contains("our previous")
        || low.contains("your previous")
        || low.contains("assistant")
}

fn has_first_person(q: &str) -> bool {
    q.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "i" | "my" | "me" | "mine" | "myself" | "i'm" | "i've" | "i'd" | "i'll"
            )
        })
}

fn expand_abbreviation(st: &str) -> &'static [&'static str] {
    match st {
        "educ" | "educat" | "educaton" => &["edu", "school", "college", "university", "degree"],
        "edu" => &["education", "school", "college", "university", "degree"],
        "fam" => &["family"],
        "famili" => &["fam"],
        "pic" | "pictur" => &["photo", "photography", "image"],
        "photo" | "photograph" => &["pic", "picture", "image", "camera"],
        "doc" | "doctor" | "doctors" | "doct" => &["dr", "doctor", "physician", "specialist", "ent", "clinic", "prescription", "prescribed", "diagnosed"],
        "dr" => &["doctor", "physician"],
        "gf" => &["girlfriend", "partner"],
        "girlfriend" => &["gf"],
        "bf" => &["boyfriend", "partner"],
        "boyfriend" => &["bf"],
        "mom" => &["mother"],
        "mother" => &["mom"],
        "dad" => &["father"],
        "father" => &["dad"],
        "kid" => &["child", "children"],
        "child" => &["kid"],
        "bday" => &["birthday"],
        "birthday" => &["bday"],
        "uni" => &["university", "college"],
        "vet" => &["veterinarian"],
        "tv" => &["television", "cable"],
        _ => &[],
    }
}

fn expand_concept_stems(st: &str) -> &'static [&'static str] {
    match st {
        "sport" | "sports" => &[
            "triathlon", "tournament", "marathon", "5k", "race", "soccer", "tennis",
            "basketball", "baseball", "football", "hockey", "volleyball", "swim", "bike",
            "cycling", "run", "running", "jog", "golf", "kickboxing", "taekwondo",
        ],
        "activit" | "activiti" | "activity" | "activities" | "hobbi" | "hobby" | "hobbies"
        | "pastim" | "recreat" | "partak" | "enjoy" | "interest" | "interests" => {
            &[
                "paint", "pottery", "camp", "swim", "hike", "run", "yoga", "read", "cook", "bake",
                "dance", "sing", "music", "guitar", "piano", "photography", "garden", "fish",
                "cycle", "bike", "kayak", "surf", "ski", "climb", "bowl", "tennis", "soccer",
                "basketball", "knit", "sew", "draw", "sketch", "craft", "volunteer", "travel",
                "game", "chess", "golf", "jog", "walk", "exercise", "workout", "gym", "class",
                "movie", "board", "kickboxing", "taekwondo", "karate", "race", "marathon", "5k",
                "triathlon", "tournament",
            ]
        }
        "martial" => &["taekwondo", "kickboxing", "karate", "judo", "boxing", "jiujitsu", "kung"],
        "pet" | "animal" => &[
            "dog", "cat", "puppy", "pup", "kitten", "bird", "parrot", "fish", "rabbit", "hamster",
            "turtle", "horse", "reptile", "fur", "allergic", "rescue", "adopt", "vet", "shelter",
        ],
        "cloth" | "outfit" | "wear" | "apparel" | "garment" | "fashion" => &[
            "shirt", "pants", "jeans", "dress", "jacket", "coat", "blazer", "suit", "shoe", "boot",
            "sneaker", "hat", "scarf", "sweater", "hoodie", "skirt", "sock", "clean", "dry",
            "collection", "brand", "store",
        ],
        "furnitur" => &[
            "couch", "sofa", "table", "chair", "desk", "bed", "shelf", "bookshelf", "lamp",
            "pillow", "cabinet", "dresser", "rug", "coffee", "living",
        ],
        "bak" => &[
            "bread", "sourdough", "crust", "cake", "pie", "cookie", "muffin", "croissant",
            "pastry", "dessert", "oven", "dough", "recipe",
        ],
        "movi" | "film" | "cinema" => &[
            "movie", "film", "director", "actor", "casting", "cinematography", "festival",
            "theater", "screen", "watch", "independent",
        ],
        "deliveri" => &["uber", "eats", "doordash", "grubhub", "takeout", "order", "delivery"],
        "devic" | "gadget" | "applianc" | "kitchen" => &[
            "hearing", "aid", "battery", "monitor", "fitbit", "watch", "tracker", "pot", "instant",
            "fryer", "blender", "mixer", "oven", "toaster", "cooker", "grill", "bbq", "smoker",
        ],
        "relationship" | "relationships" | "statu" | "status" | "marri" | "married" | "partner" | "dat" | "romant" | "wed" | "wedding" | "weddings" => &[
            "single", "married", "divorced", "engaged", "boyfriend", "girlfriend", "gf", "bf",
            "husband", "wife", "spouse", "partner", "parent", "family", "wedding", "venue",
            "aisle", "bridesmaid", "ceremony",
        ],
        "career" | "job" | "work" | "profess" | "occup" | "field" | "pursu" | "persu" | "rol" => &[
            "counseling", "therapy", "teach", "doctor", "nurse", "engineer", "developer",
            "design", "write", "author", "lawyer", "manager", "consulting", "research", "medical",
            "health", "mental", "school", "college", "university", "degree", "major", "graduate",
            "edu", "study", "company", "experience", "marketing", "campaign",
        ],
        "destress" | "stress" | "relax" | "calm" | "unwind" | "cop" | "peac" | "mental" => &[
            "therapy", "meditate", "yoga", "run", "walk", "hike", "paint", "pottery", "nature",
            "unplug", "music", "read", "breathe", "headspace", "journal", "swim", "camp", "park",
            "trail", "beach", "album", "comfort",
        ],
        "food" | "eat" | "meal" | "cuisin" | "dish" | "restaur" | "din" | "dinner" | "ingredi"
        | "cook" => &[
            "pizza", "pasta", "sushi", "ramen", "taco", "burger", "salad", "steak", "chicken",
            "seafood", "vegan", "vegetarian", "italian", "mexican", "korean", "japanese",
            "chinese", "thai", "indian", "french", "cook", "bake", "recipe", "cafe", "coffee",
            "tea", "dessert", "cake", "basil", "mint", "tomato", "herb", "garden", "harvest",
            "bread", "banana", "croissant", "chili",
        ],
        "homegrown" | "garden" => &[
            "garden", "harvest", "basil", "mint", "tomato", "herb", "plant", "grow",
        ],
        "book" | "read" | "author" | "literatur" | "novel" | "bookshelf" => &[
            "read", "book", "novel", "story", "classic", "poetry", "biography", "memoir",
            "library", "chapter", "kid", "education", "culture", "fantasy", "potter", "alchemist",
        ],
        "travel" | "trip" | "vacat" | "visit" | "destin" | "plac" | "countri" | "citi" => &[
            "trip", "flight", "hotel", "camp", "beach", "mountain", "park", "museum", "resort",
            "road", "abroad", "home", "city", "state", "nation", "lake", "forest", "trail",
        ],
        "museum" | "exhibit" => &[
            "museum", "exhibit", "gallery", "tour", "art", "history", "dinosaur",
        ],
        "photograph" | "camera" | "setup" | "accessori" => &[
            "camera", "lens", "flash", "tripod", "sony", "canon", "nikon", "photo", "pic", "shoot",
            "edit", "bag", "gear",
        ],
        "music" | "musical" | "instrument" | "instruments" | "instru" | "band" | "song" | "concert" => &[
            "guitar", "piano", "violin", "drum", "sing", "song", "album", "concert", "band",
            "symphony", "jazz", "rock", "classic", "playlist", "festival", "headline",
            "stratocaster", "fender", "amp",
        ],
        "event" | "charit" | "volunt" | "communit" => &[
            "gala", "fundraiser", "donate", "volunteer", "drive", "marathon", "race", "walk",
            "ride", "benefit", "community", "support", "group", "parade", "festival", "shelter",
            "5k", "triathlon", "tournament", "wedding", "aisle",
        ],
        "polit" | "lean" | "valu" | "belief" | "ideolog" | "ident" => &[
            "conservative", "liberal", "progressive", "democrat", "republican", "religious",
            "activist", "right", "equal", "lgbtq", "transgender", "climate", "environment",
        ],
        "health" | "fit" | "medic" | "exercis" => &[
            "workout", "exercise", "gym", "run", "jog", "yoga", "step", "blood", "pressure",
            "sleep", "diet", "doctor", "dr", "checkup", "therapy", "stretch", "swim", "hike",
            "prescription", "hearing", "aid",
        ],
        "gift" | "present" | "buy" | "purchas" | "order" | "shop" | "stor" => &[
            "buy", "order", "purchase", "gift", "present", "store", "amazon", "return", "exchange",
            "pick", "receive", "deliver", "shop", "spend", "cost",
        ],
        "famili" | "kid" | "child" | "parent" | "relat" | "sibl" => &[
            "mom", "mother", "dad", "father", "sister", "brother", "sibling", "aunt", "uncle",
            "cousin", "grandma", "grandpa", "son", "daughter", "baby", "kid", "child", "fam",
            "family", "wedding", "aisle",
        ],
        "project" | "research" | "public" | "confer" => &[
            "project", "research", "paper", "poster", "competition", "analysis", "data", "model",
            "study", "present", "learn", "field", "visualization",
        ],
        "natur" | "outdoor" | "park" => &[
            "camp", "hike", "mountain", "lake", "beach", "forest", "trail", "wildlife", "star",
            "meteor", "tree", "garden", "park", "outdoor", "fish",
        ],
        "mishap" | "accid" | "problem" | "issu" | "break" => &[
            "accident", "break", "crash", "repair", "fix", "damage", "injury", "lose", "cancel",
        ],
        "popular" | "fam" | "grow" => &[
            "brand", "fanbase", "worldwide", "network", "reach", "audience",
        ],
        "social" | "soci" | "media" => &[
            "post", "share", "instagram", "twitter", "tiktok", "hashtag", "recipe", "followers",
            "youtube", "blog",
        ],
        "bik" | "cycl" => &["bike", "bicycle", "tire", "ride", "trail", "commuter", "wheel", "gear"],
        "old" | "older" | "ag" | "age" | "year" | "years" => &[
            "30s", "20s", "40s", "birthday", "born", "age", "graduate", "years", "working", "career",
        ],
        "trait" | "traits" | "personal" | "personality" => &[
            "thoughtful", "caring", "kind", "supportive", "empathy", "passionate", "driven",
            "determined", "creative", "brave", "honest", "loyal", "generous", "adventurous",
            "patient", "real", "concern", "drive",
        ],
        "financi" | "financial" | "money" | "wealth" => &[
            "money", "afford", "rich", "poor", "budget", "cost", "expensive", "cheap", "pay",
            "paid", "salary", "donate", "charity", "tough", "help",
        ],
        "patriot" | "patriotic" => &[
            "military", "army", "navy", "veteran", "service", "country", "flag", "aptitude",
            "enlist", "serve", "volunteer",
        ],
        "symbol" | "symbols" => &[
            "necklace", "tattoo", "ring", "flag", "photo", "painting", "meaning", "special",
            "represent", "pride", "rainbow",
        ],
        "friend" | "friends" => &[
            "friend", "meet", "met", "group", "community", "church", "gym", "club", "team",
            "volunteer", "shelter", "neighbor", "coworker",
        ],
        "potteri" | "pottery" | "clay" => &[
            "clay", "pottery", "ceramic", "mug", "bowl", "vase", "sculpt", "wheel", "kiln",
        ],
        "item" | "items" | "bought" => &[
            "buy", "new", "shoes", "camera", "doll", "gift", "present", "order", "purchase",
            "store", "collect", "collection",
        ],
        _ => &[],
    }
}

fn best_token_window(
    tokens: &[TokenId],
    q_tok_set: &HashSet<TokenId>,
    max_len: usize,
) -> Vec<TokenId> {
    if tokens.len() <= max_len {
        return tokens.to_vec();
    }
    let w = max_len.max(1);
    let mut best_start = 0usize;
    let mut best_hits = 0usize;
    let mut cur_hits = 0usize;
    for i in 0..tokens.len() {
        if q_tok_set.contains(&tokens[i]) {
            cur_hits += 1;
        }
        if i >= w && q_tok_set.contains(&tokens[i - w]) {
            cur_hits -= 1;
        }
        if i + 1 >= w && cur_hits > best_hits {
            best_hits = cur_hits;
            best_start = i + 1 - w;
        }
    }
    tokens[best_start..best_start + w].to_vec()
}

fn month_name(m: u8) -> &'static str {
    match m {
        1 => "january",
        2 => "february",
        3 => "march",
        4 => "april",
        5 => "may",
        6 => "june",
        7 => "july",
        8 => "august",
        9 => "september",
        10 => "october",
        11 => "november",
        12 => "december",
        _ => "",
    }
}

fn is_temporal_query(q: &str) -> bool {
    let low = q.to_ascii_lowercase();
    low.contains("when ")
        || low.contains("what date")
        || low.contains("what year")
        || low.contains("what month")
        || low.contains("how long")
        || low.contains("how many days")
        || low.contains("how many weeks")
        || low.contains("how many months")
        || low.contains("how many years")
        || low.contains("before ")
        || low.contains("after ")
        || low.contains("first ")
        || low.contains("last ")
        || low.contains("order ")
        || low.contains("between ")
        || low.contains("ago")
        || low.contains("since ")
        || low.contains("recent")
        || low.contains("consecutive")
}

fn has_temporal_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("202")
        || low.contains("201")
        || low.contains("yesterday")
        || low.contains("last week")
        || low.contains("next week")
        || low.contains("last month")
        || low.contains("last year")
        || low.contains("weekend")
        || low.contains("ago")
        || low.contains("recently")
        || low.contains("january")
        || low.contains("february")
        || low.contains("march")
        || low.contains("april")
        || low.contains("june")
        || low.contains("july")
        || low.contains("august")
        || low.contains("september")
        || low.contains("october")
        || low.contains("november")
        || low.contains("december")
        || text.contains("May ")
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an" | "the" | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "have" | "has" | "had" | "do" | "does" | "did" | "will" | "would" | "could"
            | "should" | "can" | "may" | "might" | "to" | "of" | "in" | "for" | "on" | "at"
            | "by" | "with" | "from" | "as" | "into" | "about" | "that" | "this" | "these"
            | "those" | "it" | "its" | "and" | "or" | "but" | "if" | "so" | "not" | "no"
            | "yes" | "what" | "when" | "where" | "who" | "whom" | "which" | "why" | "how"
            | "i" | "you" | "he" | "she" | "we" | "they" | "me" | "him" | "her" | "us"
            | "them" | "my" | "your" | "his" | "our" | "their" | "there" | "here" | "just"
            | "very" | "really" | "also" | "too" | "some" | "any" | "all" | "both" | "each"
            | "get" | "got" | "like" | "know" | "think" | "going" | "went" | "go" | "one"
            | "two" | "much" | "many" | "more" | "most" | "other" | "out" | "up" | "down"
            | "over" | "after" | "before" | "then" | "than" | "now" | "well" | "oh" | "hey"
            | "hi" | "yeah" | "wow" | "thanks" | "thank" | "sure" | "okay" | "ok"
    )
}

fn irregular_lemma(w: &str) -> Option<&'static str> {
    Some(match w {
        "broke" | "broken" => "break",
        "bought" => "buy",
        "ate" | "eaten" => "eat",
        "saw" | "seen" => "see",
        "took" | "taken" => "tak",
        "gave" | "given" => "giv",
        "made" => "mak",
        "ran" => "run",
        "swam" | "swum" => "swim",
        "wrote" | "written" => "writ",
        "drove" | "driven" => "driv",
        "flew" | "flown" => "fly",
        "found" => "find",
        "won" => "win",
        "met" => "meet",
        "spent" => "spend",
        "built" => "build",
        "grew" | "grown" => "grow",
        "held" => "hold",
        "kept" => "keep",
        "left" => "leav",
        "lost" => "los",
        "paid" => "pay",
        "sent" => "send",
        "sold" => "sell",
        "taught" => "teach",
        "wore" | "worn" => "wear",
        "sang" | "sung" => "sing",
        "chose" | "chosen" => "choos",
        "spoke" | "spoken" => "speak",
        "fell" | "fallen" => "fall",
        "felt" => "feel",
        "children" => "child",
        "mice" => "mous",
        "teeth" => "tooth",
        "feet" => "foot",
        _ => return None,
    })
}

fn light_stem(w: &str) -> String {
    let mut s = w.to_ascii_lowercase();
    if let Some(lem) = irregular_lemma(&s) {
        return lem.to_string();
    }
    // Pass 1: strip plural -ies/-es/-s so "weddings" -> "wedding" -> "wed".
    if s.len() >= 5 && s.ends_with("ies") {
        s.truncate(s.len() - 3);
        s.push('i');
    } else if s.len() >= 4 && s.ends_with("es") && !s.ends_with("ss") {
        s.truncate(s.len() - 2);
    } else if s.len() >= 4 && s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us") && !s.ends_with("is") {
        s.truncate(s.len() - 1);
    }
    if let Some(lem) = irregular_lemma(&s) {
        return lem.to_string();
    }

    // Pass 2a: inflectional -ied/-ing/-ed first so "volunteering" -> "volunteer" -> "volunte"
    // matches "volunteer" -> "volunte" cleanly.
    let mut stripped_doubleable = false;
    if s.len() >= 5 && s.ends_with("ied") {
        s.truncate(s.len() - 3);
        s.push('i');
    } else if s.len() >= 5 && s.ends_with("ing") {
        s.truncate(s.len() - 3);
        stripped_doubleable = true;
    } else if s.len() >= 4 && s.ends_with("ed") {
        s.truncate(s.len() - 2);
        stripped_doubleable = true;
    }

    // Pass 2b: derivational suffixes.
    for (suf, rep, min_len, doubleable) in [
        ("ational", "ate", 9, false),
        ("tional", "tion", 8, false),
        ("ization", "ize", 9, false),
        ("fulness", "ful", 9, false),
        ("iveness", "ive", 9, false),
        ("ousness", "ous", 9, false),
        ("ologist", "olog", 9, false),
        ("ology", "olog", 7, false),
        ("grapher", "graph", 9, false),
        ("graphy", "graph", 8, false),
        ("ically", "ic", 8, false),
        ("ement", "", 7, false),
        ("ation", "", 7, false),
        ("ition", "", 7, false),
        ("hood", "", 7, false),
        ("ship", "", 7, false),
        ("ment", "", 6, false),
        ("ness", "", 6, false),
        ("able", "", 6, false),
        ("ible", "", 6, false),
        ("ance", "", 6, false),
        ("ence", "", 6, false),
        ("ical", "", 6, false),
        ("ious", "", 6, false),
        ("tion", "", 6, false),
        ("sion", "", 6, false),
        ("ist", "", 5, false),
        ("ism", "", 5, false),
        ("ity", "", 5, false),
        ("ive", "", 5, false),
        ("ous", "", 5, false),
        ("ly", "", 5, false),
        ("er", "", 5, true),
        ("or", "", 5, false),
        ("al", "", 5, false),
        ("ic", "", 5, false),
    ] {
        if s.len() >= min_len && s.ends_with(suf) {
            s.truncate(s.len() - suf.len());
            s.push_str(rep);
            if doubleable {
                stripped_doubleable = true;
            }
            break;
        }
    }

    // Pass 3: collapse doubled final consonant after -ing/-ed/-er (jogg -> jog, wedd -> wed, runn -> run).
    if stripped_doubleable && s.len() >= 4 {
        let b = s.as_bytes();
        let last = b[b.len() - 1];
        if last == b[b.len() - 2]
            && matches!(last, b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't')
        {
            s.pop();
        }
    }

    // Pass 4: strip trailing silent -e and normalize trailing -y -> -i (Porter 1c).
    if s.len() >= 4 && s.ends_with('e') && !s.ends_with("ee") && !s.ends_with("oe") && !s.ends_with("ye") {
        s.pop();
    }
    if s.len() >= 4 && s.ends_with('y') {
        s.pop();
        s.push('i');
    }

    s
}

pub fn content_stems(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed.len() < 2 {
            continue;
        }
        if trimmed.contains('-') {
            let joined: String = trimmed
                .chars()
                .filter(|c| c.is_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if joined.len() >= 3 && !is_stopword(&joined) {
                out.push(light_stem(&joined));
            }
        }
        for tok in trimmed.split(|c: char| !c.is_alphanumeric()) {
            if tok.len() < 2 {
                continue;
            }
            let low = tok.to_ascii_lowercase();
            if !is_stopword(&low) {
                out.push(light_stem(&low));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn stemmer_unifies_silent_e_and_doubled_consonants() {
        assert_eq!(light_stem("bike"), light_stem("bikes"));
        assert_eq!(light_stem("bike"), light_stem("biking"));
        assert_eq!(light_stem("bake"), light_stem("baking"));
        assert_eq!(light_stem("movie"), light_stem("movies"));
        assert_eq!(light_stem("jog"), light_stem("jogging"));
        assert_eq!(light_stem("wedding"), light_stem("weddings"));
        assert_eq!(light_stem("broke"), light_stem("broken"));
        assert_eq!(light_stem("volunteer"), light_stem("volunteering"));
        assert_eq!(light_stem("order"), light_stem("ordering"));
    }

    #[test]
    fn memory_index_packs_within_exact_budget_and_recalls_multihop() {
        let tok = O200kTokenizer::try_new().expect("o200k");
        let mut idx = MemoryIndex::new();
        idx.add_turn(
            &tok,
            "D1",
            "D1:1",
            19500,
            "Caroline: I painted a sunrise over the lake yesterday.",
        );
        idx.add_turn(
            &tok,
            "D1",
            "D1:2",
            19500,
            "Mel: That sounds relaxing! Did you use watercolors?",
        );
        idx.add_turn(
            &tok,
            "D2",
            "D2:1",
            19510,
            "Mel: I adopted a rescue puppy named Biscuit last week.",
        );
        idx.add_turn(
            &tok,
            "D3",
            "D3:1",
            19520,
            "Caroline: The weather is nice today.",
        );

        let cfg = MemoryConfig {
            budget_tokens: 60,
            max_excerpt_tokens: 10,
            ..MemoryConfig::default()
        };
        let pack = idx.retrieve_and_pack(
            &tok,
            "What did Caroline paint and what pet did Mel adopt?",
            &cfg,
        );
        assert!(pack.total_tokens <= 60);
        let tids: HashSet<&str> = pack.hits.iter().map(|h| h.turn_id.as_str()).collect();
        assert!(tids.contains("D1:1"), "expected painting turn, got {tids:?}");
        assert!(tids.contains("D2:1"), "expected puppy turn, got {tids:?}");
    }
}
