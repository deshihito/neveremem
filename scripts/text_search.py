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


def split_passages(text, window=4, stride=2):
    """Split multi-line text into overlapping local line windows.

    Short entries (<= window non-empty lines) return a single passage so
    concise neveremem entries incur no extra chunking overhead.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return []
    if len(lines) <= window:
        return ["\n".join(lines)]
    passages = []
    for i in range(0, len(lines), stride):
        chunk = "\n".join(lines[i:i + window])
        if chunk:
            passages.append(chunk)
        if i + window >= len(lines):
            break
    return passages


def estimate_tokens(text):
    """Deterministic approximate token count (no external tokenizer)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    other = len(text) - cjk
    return max(1, cjk + (other + 3) // 4)
