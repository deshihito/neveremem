"""Deterministic multilingual tokenization, BM25, and temporal parsing (stdlib only).

Shared by inject.py, find_duplicates.py, and consolidation assist scripts.
No external dependencies, no embeddings, no LLMs.
"""
import math
import re
import unicodedata

EN_STOPWORDS = frozenset({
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
})

JP_STOP_BIGRAMS = frozenset({
    "です", "ます", "して", "した", "いる", "ある", "こと", "もの", "ので",
    "から", "けど", "って", "ない", "よう", "ため", "それ", "これ", "あれ",
    "ここ", "そこ", "でも", "また", "その", "この", "あの", "する", "なる",
    "てい", "って", "のか", "のは", "には", "では", "とは", "への", "まで",
    "より", "だけ", "など", "かも", "だし", "けど", "のに",
})

MONTH_MAP = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}

TEMPORAL_EN_RE = re.compile(
    r"\b(?:when|date|year|month|day|week|ago|since|until|before|after|"
    r"first|last|earliest|latest|timeline|long|duration|often|recently|"
    r"yesterday|tomorrow|january|february|march|april|may|june|july|"
    r"august|september|october|november|december)\b",
    re.IGNORECASE,
)
TEMPORAL_JP_RE = re.compile(
    r"(?:いつ|何年|何月|何日|以前|以降|最初|最後|どれくらい|期間|昨日|先週|先月|去年)"
)

CJK_RUN_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\uac00-\ud7af]+")
KANJI_KATA_RE = re.compile(r"[\u30a0-\u30ffー]{2,}|[\u4e00-\u9fff]{2,}")
LATIN_WORD_RE = re.compile(r"[a-z0-9_]+")
CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})(?:-(\d{2}))?\b")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
JP_MONTH_RE = re.compile(r"(\d{1,2})月")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def stem_en(word):
    """Lightweight deterministic English suffix stripper."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxzho":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    if word.endswith("ly") and len(word) > 5:
        return word[:-2]
    return word


def tokenize(text):
    """Return list of normalized tokens (preserving TF for BM25).

    - Latin words: stopword-filtered + lightweight stem.
    - CJK runs: character 2-grams (excluding JP stopwords) + kanji/katakana chunks.
    """
    norm = normalize(text)
    tokens = []

    for w in LATIN_WORD_RE.findall(norm):
        if len(w) < 2:
            continue
        if w in EN_STOPWORDS:
            continue
        tokens.append(stem_en(w))

    for run in CJK_RUN_RE.findall(norm):
        if len(run) == 1:
            if "\u4e00" <= run <= "\u9fff":
                tokens.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in JP_STOP_BIGRAMS:
                tokens.append(bg)
        for chunk in KANJI_KATA_RE.findall(run):
            if len(chunk) >= 3:
                tokens.append(chunk)

    return tokens


def extract_entities(raw_text):
    """Extract normalized candidate entity strings (proper nouns, CJK nouns)."""
    entities = set()
    if not raw_text:
        return entities

    # Split into sentences so sentence-initial capitalized words aren't blindly entities
    sentences = re.split(r"[.!?\n]+", raw_text)
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        for m in CAP_ENTITY_RE.finditer(sent):
            phrase = m.group(0)
            low = phrase.casefold()
            if low in EN_STOPWORDS:
                continue
            # Single word at very start of sentence: keep only if it's not a common word
            if m.start() == 0 and " " not in phrase:
                continue
            entities.add(low)
            for part in low.split():
                if part not in EN_STOPWORDS and len(part) >= 3:
                    entities.add(stem_en(part))

    norm = normalize(raw_text)
    for chunk in KANJI_KATA_RE.findall(norm):
        if chunk not in JP_STOP_BIGRAMS:
            entities.add(chunk)
    return entities


def extract_temporal_signals(text):
    """Detect temporal query intent and extract explicit years/months/dates."""
    is_temporal = bool(TEMPORAL_EN_RE.search(text) or TEMPORAL_JP_RE.search(text))
    years = set(YEAR_RE.findall(text))
    months = set()
    iso_dates = set()

    for y, m, d in ISO_DATE_RE.findall(text):
        years.add(y)
        months.add(f"{y}-{m}")
        if d:
            iso_dates.add(f"{y}-{m}-{d}")

    low = normalize(text)
    for word in LATIN_WORD_RE.findall(low):
        if word in MONTH_MAP:
            months.add(MONTH_MAP[word])
    for m_str in JP_MONTH_RE.findall(low):
        m_int = int(m_str)
        if 1 <= m_int <= 12:
            months.add(f"{m_int:02d}")

    if years or months or iso_dates:
        is_temporal = True
    return {
        "is_temporal": is_temporal,
        "years": years,
        "months": months,
        "iso_dates": iso_dates,
    }


def temporal_match_boost(entry, body, signals):
    """Return additive score boost when entry date matches temporal query signals."""
    if not signals or not signals["is_temporal"]:
        return 0.0
    evd = str(entry.get("event_date", "") or "")
    boost = 0.0

    # Entries with an explicit event_date or date mention in body are more relevant to temporal queries
    if evd:
        boost += 0.6
        for d in signals["iso_dates"]:
            if evd == d:
                boost += 3.0
        for m in signals["months"]:
            if len(m) == 7 and evd.startswith(m):
                boost += 2.0
            elif len(m) == 2 and len(evd) >= 7 and evd[5:7] == m:
                boost += 1.2
        for y in signals["years"]:
            if evd.startswith(y):
                boost += 1.5
    else:
        # Check body for matching year/month
        body_low = normalize(body)
        for y in signals["years"]:
            if y in body_low:
                boost += 1.0
        for d in signals["iso_dates"]:
            if d in body_low:
                boost += 2.0

    return boost


def bm25_scores(query_tokens, doc_tokens_map, k1=1.5, b=0.75):
    """Compute Okapi BM25 scores for all docs with >= 1 matching token."""
    if not query_tokens or not doc_tokens_map:
        return {}

    n_docs = len(doc_tokens_map)
    total_len = sum(len(toks) for toks in doc_tokens_map.values())
    avgdl = total_len / max(1, n_docs)
    if avgdl <= 0:
        return {}

    df = {}
    tf_maps = {}
    for doc_id, toks in doc_tokens_map.items():
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        tf_maps[doc_id] = tf
        for t in tf:
            df[t] = df.get(t, 0) + 1

    # Query term weights (handle repeated terms softly)
    q_tf = {}
    for qt in query_tokens:
        q_tf[qt] = q_tf.get(qt, 0) + 1

    scores = {}
    for doc_id, tf in tf_maps.items():
        dl = len(doc_tokens_map[doc_id])
        denom_base = k1 * (1.0 - b + b * (dl / avgdl))
        score = 0.0
        for qt, q_cnt in q_tf.items():
            f = tf.get(qt, 0)
            if f == 0:
                continue
            d_freq = df.get(qt, 0)
            idf = math.log((n_docs - d_freq + 0.5) / (d_freq + 0.5) + 1.0)
            tf_norm = (f * (k1 + 1.0)) / (f + denom_base)
            score += idf * tf_norm * (1.0 + 0.2 * (q_cnt - 1))
        if score > 0.0:
            scores[doc_id] = score
    return scores


SENTENCE_SPLIT_RE = re.compile(r"(?:(?<=[.!?])\s+|(?<=[。！？])\s*)")
USER_TURN_RE = re.compile(
    r"^\s*(?:user|ユーザー|ユーザ|人間)\s*[:：]", re.IGNORECASE
)
ASSISTANT_TURN_RE = re.compile(
    r"^\s*(?:assistant|アシスタント|AI|モデル)\s*[:：]", re.IGNORECASE
)
NEW_ADVICE_REQUEST_RE = re.compile(
    r"\b(?:(?:can|could|would)\s+you\s+(?:recommend|suggest|give\s+me|help\s+me|share|find)|"
    r"do\s+you\s+(?:have\s+any|think))\b",
    re.IGNORECASE,
)
PAST_ASSISTANT_RECALL_RE = re.compile(
    r"\b(?:remind\s+me|previous\s+(?:chat|conversation|discussion)|last\s+time|"
    r"we\s+(?:talked|discussed)|you\s+(?:recommended|suggested|mentioned|told|provided|listed|gave|said))\b",
    re.IGNORECASE,
)
JA_PAST_ASSISTANT_RECALL_RE = re.compile(
    r"(?:前回(?:の会話|話した|教えて|おすすめ|提案|挙げた|言った)|"
    r"前に(?:教えて|おすすめ|提案|挙げた|言った)|"
    r"さっき(?:教えて|言った)|思い出させて|"
    r"何を(?:おすすめ|提案|紹介)した)"
)
JA_NEW_ADVICE_REQUEST_RE = re.compile(
    r"(?:(?:おすすめ|お勧め|オススメ|提案|紹介|アドバイス)(?:して|教えて|ある|ない|できる|ください)|"
    r"どう思う|どれがいい)"
)
JA_FIRST_PERSON_RE = re.compile(
    r"(?:私|わたし|僕|ぼく|俺|おれ|自分|うち)(?:の|は|が|も|って|を|に)"
)
JA_SECOND_PERSON_RE = re.compile(
    r"(?:あなた|君|きみ|お前|そちら)(?:の|は|が|も|って|を|に)"
)


def dialogue_role_target(query):
    """Infer whether a dialogue query targets 'user' (1st-person) or 'assistant' (2nd-person)."""
    if not query:
        return None
    if PAST_ASSISTANT_RECALL_RE.search(query) or JA_PAST_ASSISTANT_RECALL_RE.search(query):
        return "assistant"
    if NEW_ADVICE_REQUEST_RE.search(query) or JA_NEW_ADVICE_REQUEST_RE.search(query):
        return "user"
    if SECOND_PERSON_RE.search(query) or JA_SECOND_PERSON_RE.search(query):
        return "assistant"
    if FIRST_PERSON_RE.search(query) or JA_FIRST_PERSON_RE.search(query):
        return "user"
    return None


def _trim_ultra_long_line(line, max_tokens, query_tokens=None, idf=None):
    """Extract the highest-matching sentence window from an ultra-long single line."""
    if max_tokens <= 0 or estimate_tokens(line) <= max_tokens:
        return line
    prefix = ""
    rest = line
    m = SPEAKER_LINE_RE.match(line)
    if m:
        sep = "：" if "：" in line[:len(m.group(1)) + 2] else ": "
        prefix = f"{m.group(1)}{sep}"
        rest = m.group(2)
    sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(rest) if s.strip()]
    if len(sents) <= 1:
        # Hard char fallback preserving prefix (account for CJK 1-char ~= 1-tok density)
        cjk_cnt = sum(1 for ch in rest if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
        cjk_ratio = cjk_cnt / max(1, len(rest))
        chars_per_tok = 1.0 + 3.0 * (1.0 - cjk_ratio)
        rem_toks = max(20, max_tokens - estimate_tokens(prefix))
        char_cap = max(40, int(rem_toks * chars_per_tok))
        return prefix + rest[:char_cap].rstrip() + "..."
    q_set = set(query_tokens) if query_tokens else set()
    scored = []
    for idx, s in enumerate(sents):
        if q_set:
            hits = q_set & set(tokenize(s))
            overlap = sum(idf.get(t, 1.0) for t in hits) if idf else float(len(hits))
        else:
            overlap = 0.0
        scored.append((overlap, -idx, idx))
    scored.sort(reverse=True)
    # Pick best sentence and expand symmetrically within max_tokens
    best_i = scored[0][2]
    chosen = {best_i}
    used = estimate_tokens(prefix + sents[best_i])
    for delta in range(1, len(sents)):
        for cand in (best_i - delta, best_i + delta):
            if 0 <= cand < len(sents) and cand not in chosen:
                t = estimate_tokens(sents[cand])
                if used + t <= max_tokens:
                    chosen.add(cand)
                    used += t
    ordered = [sents[i] for i in sorted(chosen)]
    # Join CJK sentences without inserting extraneous ASCII spaces
    parts = []
    for i, s in enumerate(ordered):
        if i > 0 and not ordered[i - 1].endswith(("。", "！", "？")):
            parts.append(" ")
        parts.append(s)
    return prefix + "".join(parts)


def split_passages(text, window=4, stride=2, max_chars=900):
    """Split multi-line text into overlapping local line windows.

    Short entries (<= window non-empty lines and <= max_chars) return a single
    passage so concise neveremem entries incur no extra chunking overhead.
    """
    return [chunk for _, _, chunk in split_passages_with_spans(
        text, window=window, stride=stride, max_chars=max_chars)]


def split_passages_with_spans(text, window=4, stride=2, max_chars=900):
    """Return list of (start_line, end_line, chunk_text) for non-empty lines.

    Respects both line window size and max_chars so ultra-long dialogue turns
    (e.g. 500-1500 token assistant responses) do not bloat a passage window.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return []
    total_chars = sum(len(ln) for ln in lines)
    if len(lines) <= window and (max_chars <= 0 or total_chars <= max_chars):
        return [(0, len(lines), "\n".join(lines))]
    passages = []
    i = 0
    n = len(lines)
    while i < n:
        end = i + 1
        chars = len(lines[i])
        while end < min(n, i + window):
            nxt = len(lines[end]) + 1
            if max_chars > 0 and chars + nxt > max_chars:
                break
            chars += nxt
            end += 1
        chunk = "\n".join(lines[i:end])
        if chunk:
            passages.append((i, end, chunk))
        if end >= n:
            break
        step = min(stride, max(1, end - i))
        i += step
    return passages


def pack_focused_passages(body, passage_scores_by_idx, max_passages=2,
                          min_lines_to_pack=8, window=4, stride=2,
                          max_entry_tokens=0, query_tokens=None, idf=None,
                          preserve_long_turn=False, compact_assistant=False):
    """Distill a long multi-line entry to its highest-scoring local passages.

    Concise entries (<= min_lines_to_pack non-empty lines and within
    max_entry_tokens) are returned verbatim so canonical neveremem entries
    (50-500 chars) are never altered.
    """
    lines = [ln.strip() for ln in (body or "").splitlines() if ln.strip()]
    too_many_lines = len(lines) > min_lines_to_pack
    too_many_tokens = max_entry_tokens > 0 and estimate_tokens(body) > max_entry_tokens
    if (not too_many_lines and not too_many_tokens) or not passage_scores_by_idx:
        return body
    spans = split_passages_with_spans(body, window=window, stride=stride)
    if not spans:
        return body

    # When ultra-long turns forced 1-line spans (avg < 2 lines/span), consider
    # extra positive-scoring spans so concise dialogue turns can fill budget
    # alongside trimmed long turns. Multi-line windows keep exact max_passages
    # so normal entries stay compact under tight global budgets.
    avg_span_lines = sum(en - st for st, en, _ in spans) / len(spans)
    single_line_spans = avg_span_lines < 2.0
    if max_entry_tokens > 0 and single_line_spans and compact_assistant:
        # For user-targeted transcripts with 1-line spans, prioritize concise
        # User turns ahead of bloated Assistant essays while keeping per-entry
        # size compact so multi-session queries still fit many sessions in budget.
        user_idxs = sorted(
            (idx for idx in passage_scores_by_idx
             if 0 <= idx < len(spans) and passage_scores_by_idx[idx] > 0.0
             and USER_TURN_RE.match(lines[spans[idx][0]])),
            key=lambda i: (-passage_scores_by_idx[i], i),
        )
        asst_idxs = sorted(
            (idx for idx in passage_scores_by_idx
             if 0 <= idx < len(spans) and passage_scores_by_idx[idx] > 0.0
             and not USER_TURN_RE.match(lines[spans[idx][0]])),
            key=lambda i: (-passage_scores_by_idx[i], i),
        )
        if user_idxs:
            ranked_idxs = user_idxs[:max(1, max_passages)]
            if len(user_idxs) <= 1 and asst_idxs:
                ranked_idxs.append(asst_idxs[0])
        else:
            ranked_idxs = asst_idxs[:max(1, max_passages)]
    else:
        pool_limit = (
            max(max_passages + 2, 6)
            if (max_entry_tokens > 0 and single_line_spans)
            else max(1, max_passages)
        )
        ranked_idxs = sorted(
            (idx for idx in passage_scores_by_idx
             if 0 <= idx < len(spans) and passage_scores_by_idx[idx] > 0.0),
            key=lambda i: (-passage_scores_by_idx[i], i),
        )[:pool_limit]
    if not ranked_idxs:
        return body

    # Select spans in score order while staying within max_entry_tokens (always keep #1).
    # Estimate ultra-long lines using their post-trim cap so a long answer turn is not
    # dropped before sentence extraction can shrink it to fit.
    chosen_idxs = []
    acc_lines = set()
    if max_entry_tokens > 0:
        if len(spans) <= 1:
            per_line_cap = max(80, max_entry_tokens)
        elif preserve_long_turn:
            per_line_cap = max(80, min(1000, max_entry_tokens - 60))
        else:
            per_line_cap = max(80, max_entry_tokens // 2)
        asst_cap = min(per_line_cap, 160) if compact_assistant else per_line_cap
        line_caps = [
            asst_cap if ASSISTANT_TURN_RE.match(ln) else per_line_cap
            for ln in lines
        ]
        line_cost = [min(estimate_tokens(ln), line_caps[li]) for li, ln in enumerate(lines)]
        for rank_pos, idx in enumerate(ranked_idxs):
            st, en, _ = spans[idx]
            span_toks = sum(line_cost[li] for li in range(st, en))
            # Beyond max_passages, only pack concise turns (<=120 tok) so
            # bloated long essays never consume global budget needed by other entries.
            if rank_pos >= max_passages and span_toks > 120:
                continue
            cand_lines = acc_lines | set(range(st, en))
            cand_toks = sum(line_cost[li] for li in cand_lines)
            if chosen_idxs and cand_toks > max_entry_tokens:
                continue
            chosen_idxs.append(idx)
            acc_lines = cand_lines
        # QA-pair continuity for single-line dialogue spans: when an Assistant
        # turn is selected, attach its immediately preceding User prompt if it
        # fits within max_entry_tokens (cheap ~50 tok, prevents orphan replies).
        if single_line_spans:
            used_toks = sum(line_cost[li] for li in acc_lines)
            for idx in chosen_idxs:
                st, _en, _ = spans[idx]
                prev_li = st - 1
                if (prev_li >= 0 and prev_li not in acc_lines
                        and ASSISTANT_TURN_RE.match(lines[st])
                        and USER_TURN_RE.match(lines[prev_li])):
                    c = line_cost[prev_li]
                    if used_toks + c <= max_entry_tokens:
                        acc_lines.add(prev_li)
                        used_toks += c
    else:
        chosen_idxs = ranked_idxs[:max(1, max_passages)]
        per_line_cap = 0
        for idx in chosen_idxs:
            st, en, _ = spans[idx]
            acc_lines.update(range(st, en))

    # Merge contiguous line indices into ordered [st, en) intervals
    sorted_lines = sorted(acc_lines)
    merged = []
    cur_st = sorted_lines[0]
    cur_en = cur_st + 1
    for li in sorted_lines[1:]:
        if li <= cur_en + 1:
            cur_en = li + 1
        else:
            merged.append((cur_st, cur_en))
            cur_st = li
            cur_en = li + 1
    merged.append((cur_st, cur_en))

    if max_entry_tokens > 0:
        parts = []
        for st, en in merged:
            seg_lines = [
                _trim_ultra_long_line(lines[li], line_caps[li], query_tokens, idf=idf)
                for li in range(st, en)
            ]
            parts.append("\n".join(seg_lines))
    else:
        parts = ["\n".join(lines[st:en]) for st, en in merged]
    return "\n...\n".join(parts)


def _char_trigrams(word):
    padded = f"^{word}$"
    return {padded[i:i + 3] for i in range(max(1, len(padded) - 2))}


def _bounded_edit_distance(a, b, max_dist=2):
    """Return Levenshtein distance if <= max_dist, else max_dist + 1."""
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


def fuzzy_recover_tokens(query_tokens, vocab, max_edit=2, min_sim=0.45):
    """Recover zero-DF query typos/inflections from corpus vocabulary via char 3-grams.

    Returns dict {missing_query_token: best_corpus_token}.
    """
    if not query_tokens or not vocab:
        return {}
    vocab_set = set(vocab)
    recovered = {}
    ascii_vocab = None
    for qt in set(query_tokens):
        if qt in vocab_set or len(qt) < 4 or not (qt.isascii() and qt.isalpha()):
            continue
        if ascii_vocab is None:
            ascii_vocab = [
                v for v in vocab_set
                if len(v) >= 4 and v.isascii() and v.isalpha()
            ]
        q_tri = _char_trigrams(qt)
        best_v = None
        best_score = 0.0
        for v in ascii_vocab:
            if abs(len(v) - len(qt)) > max_edit:
                continue
            if v[0] != qt[0] and v[-1] != qt[-1]:
                continue
            v_tri = _char_trigrams(v)
            inter = len(q_tri & v_tri)
            if inter == 0:
                continue
            sim = inter / max(1, len(q_tri | v_tri))
            if sim < min_sim:
                continue
            dist = _bounded_edit_distance(qt, v, max_dist=max_edit)
            if dist <= max_edit:
                score = sim - 0.1 * dist
                if score > best_score:
                    best_score = score
                    best_v = v
        if best_v is not None:
            recovered[qt] = best_v
    return recovered


CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:and|if|when|after|before|while|because|both|versus|vs|or)\b|[,;?!]",
    re.IGNORECASE,
)


def split_query_clauses(raw_query):
    """Split a compound query into distinct aspect token lists when >= 2 clauses exist."""
    if not raw_query:
        return []
    parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(raw_query) if p.strip()]
    if len(parts) < 2:
        return []
    clauses = []
    for p in parts:
        toks = tokenize(p)
        if toks:
            clauses.append(toks)
    return clauses if len(clauses) >= 2 else []


SPEAKER_LINE_RE = re.compile(
    r"^([A-Z][A-Za-z0-9_-]{1,24}|[\u3040-\u30ff\u3400-\u9fff]{1,12})[:：]\s*(.+)$"
)
FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|myself)\b", re.IGNORECASE)
SECOND_PERSON_RE = re.compile(r"\b(?:you|you're|you've|your|yourself)\b", re.IGNORECASE)


def speaker_alignment_score(passage_text, query_entities, content_tokens):
    """Score how strongly a dialogue passage is attributed to a queried protagonist.

    Solves the IDF-collapse problem in two-party dialogues where speaker names
    appear in every entry and standard BM25 cannot tell who a line is about.
    """
    if not passage_text or not query_entities:
        return 0.0
    score = 0.0
    matched_speaker = False
    for line in passage_text.splitlines():
        m = SPEAKER_LINE_RE.match(line.strip())
        if not m:
            continue
        speaker = m.group(1).casefold()
        utt = m.group(2)
        utt_toks = set(tokenize(utt))
        content_overlap = len(content_tokens & utt_toks) if content_tokens else 0
        if speaker in query_entities:
            matched_speaker = True
            has_1p = bool(FIRST_PERSON_RE.search(utt) or JA_FIRST_PERSON_RE.search(utt))
            if has_1p and content_overlap >= 1:
                score += 1.0 + 0.35 * min(content_overlap, 3)
            elif has_1p:
                score += 0.25
            elif content_overlap >= 1:
                score += 0.45
        elif content_overlap >= 1 and (SECOND_PERSON_RE.search(utt) or JA_SECOND_PERSON_RE.search(utt)):
            score += 0.30
    return score if matched_speaker or score > 0.0 else 0.0


def bipartite_ppr_scores(seed_passage_scores, passage_tokens, passage_owner,
                         doc_df, n_docs, query_set, max_seeds=4,
                         max_bridge_terms=12, return_passage_scores=False):
    """2-step deterministic Personalized PageRank on (Passage <-> RareTerm <-> Passage).

    Extracts bridge terms strictly from top winning local passages rather than
    whole documents, avoiding chatter dilution while bridging multi-hop evidence.
    """
    if not seed_passage_scores or not passage_tokens:
        return ({}, {}) if return_passage_scores else {}
    top_seeds = sorted(
        seed_passage_scores.items(), key=lambda kv: (-kv[1], kv[0])
    )[:max_seeds]
    total_seed = sum(max(0.0, sc) for _, sc in top_seeds)
    if total_seed <= 0.0:
        return ({}, {}) if return_passage_scores else {}

    max_df = max(2, int(n_docs * 0.30))
    term_mass = {}
    for pid, sc in top_seeds:
        w = sc / total_seed
        for tok in set(passage_tokens.get(pid, ())):
            if tok in query_set:
                continue
            d_freq = doc_df.get(tok, 1)
            if d_freq > max_df:
                continue
            idf = math.log((n_docs - d_freq + 0.5) / (d_freq + 0.5) + 1.0)
            term_mass[tok] = term_mass.get(tok, 0.0) + w * idf

    if not term_mass:
        return ({}, {}) if return_passage_scores else {}
    top_terms = sorted(
        term_mass.items(), key=lambda kv: (-kv[1], kv[0])
    )[:max_bridge_terms]
    t_total = sum(v for _, v in top_terms)
    if t_total <= 0.0:
        return ({}, {}) if return_passage_scores else {}
    bridge = {t: v / t_total for t, v in top_terms}
    bridge_set = set(bridge)

    # Propagate back to passages -> aggregate max per owner entry
    entry_scores = {}
    passage_ppr = {}
    for pid, ptoks in passage_tokens.items():
        if not ptoks:
            continue
        p_set = set(ptoks)
        hit = bridge_set & p_set
        if not hit:
            continue
        raw = sum(bridge[t] * math.log((n_docs - doc_df.get(t, 1) + 0.5) / (doc_df.get(t, 1) + 0.5) + 1.0)
                  for t in hit)
        val = raw / math.sqrt(max(4.0, float(len(ptoks))))
        passage_ppr[pid] = val
        eid = passage_owner[pid]
        if val > entry_scores.get(eid, 0.0):
            entry_scores[eid] = val
    if return_passage_scores:
        return entry_scores, passage_ppr
    return entry_scores


def estimate_tokens(text):
    """Deterministic approximate token count (no external tokenizer)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    other = len(text) - cjk
    return max(1, cjk + (other + 3) // 4)
