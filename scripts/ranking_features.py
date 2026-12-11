"""Feature transformations shared by the final models and the ensemble experiment."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

import numpy as np
import pandas as pd
from snowballstemmer import stemmer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

KEY = ["search_id", "item_id"]
TEXT = ["query", "title"]
CATEGORICAL = ["category", "location_id"]
NUMERIC = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
BASE_FEATURES = NUMERIC + CATEGORICAL
GROUP_FEATURES = [
    "search_size", "pctr_rank", "age_rank", "price_rank",
    "pctr_minus_median", "log_price_minus_median",
]
TEXT_FEATURES = [
    "query_words", "title_words", "query_word_coverage", "query_prefix_coverage",
    "word_jaccard", "query_phrase_in_title", "query_number_coverage",
]
ENRICHED_FEATURES = BASE_FEATURES + GROUP_FEATURES + TEXT_FEATURES
DTYPES = {
    **dict.fromkeys(KEY + TEXT + CATEGORICAL, "object"),
    **dict.fromkeys(NUMERIC, "float32"),
    "pctr": "float64", "day": "int8", "target": "int8",
}


def read_data(filename, columns):
    return pd.read_csv(
        DATA / filename, usecols=columns, dtype={col: DTYPES[col] for col in columns},
        keep_default_na=False, na_values=[""],
    )


TOKEN = re.compile(r"[^\W_]+")


@lru_cache(maxsize=32768)
def tokenize(text):
    if not isinstance(text, str):
        return (), frozenset(), frozenset(), frozenset()
    words = tuple(TOKEN.findall(text.casefold().replace("ё", "е")))
    unique = frozenset(words)
    return words, unique, frozenset(word[:4] for word in unique), frozenset(
        word for word in unique if word.isascii() and word.isdecimal()
    )


def text_features(query, title):
    query_words, query_set, query_prefixes, query_numbers = tokenize(query)
    title_words, title_set, title_prefixes, title_numbers = tokenize(title)
    exact = len(query_set & title_set)
    title_phrase = f" {' '.join(title_words)} "
    return (
        len(query_words), len(title_words),
        exact / len(query_set) if query_set else np.nan,
        len(query_prefixes & title_prefixes) / len(query_prefixes) if query_prefixes else np.nan,
        exact / len(query_set | title_set) if query_set or title_set else np.nan,
        float(f" {' '.join(query_words)} " in title_phrase) if query_words else np.nan,
        len(query_numbers & title_numbers) / len(query_numbers) if query_numbers else np.nan,
    )


def add_features(frame):
    search = frame["search_id"]
    grouped = frame.groupby("search_id", sort=False)
    frame["search_size"] = grouped["item_id"].transform("size").astype("float32")
    for source, output, ascending in (
        ("pctr", "pctr_rank", False),
        ("item_age_days", "age_rank", True),
        ("price", "price_rank", True),
    ):
        frame[output] = grouped[source].rank(method="min", ascending=ascending, pct=True).astype("float32")
    frame["pctr_minus_median"] = (frame["pctr"] - grouped["pctr"].transform("median")).astype("float32")
    log_price = np.log1p(frame["price"].clip(lower=0))
    frame["log_price_minus_median"] = log_price - log_price.groupby(search, sort=False).transform("median")

    lexical = np.empty((len(frame), len(TEXT_FEATURES)), dtype=np.float32)
    for index, (query, title) in enumerate(frame[TEXT].itertuples(index=False, name=None)):
        lexical[index] = text_features(query, title)
    frame[TEXT_FEATURES] = lexical
    tokenize.cache_clear()
    return frame


STEM_FEATURES = ["stem_coverage", "stem_jaccard", "normalized_phrase"]
NGRAM_FEATURES = ["trigram_coverage", "trigram_dice", "fourgram_coverage"]
MODEL_FEATURES = ["model_coverage", "model_conflict", "variant_coverage"]
EXTRA_FEATURES = STEM_FEATURES + NGRAM_FEATURES + MODEL_FEATURES

ALIASES = {
    "айфон": "iphone", "айфоны": "iphone", "айпад": "ipad", "айрподс": "airpods",
    "макбук": "macbook", "эпл": "apple", "эппл": "apple", "самсунг": "samsung",
    "галакси": "galaxy", "сяоми": "xiaomi", "ксиаоми": "xiaomi", "редми": "redmi",
    "плейстейшен": "playstation", "плейстейшн": "playstation", "иксбокс": "xbox",
    "райзен": "ryzen",
}
FAMILIES = set(ALIASES.values()) | {"ps", "pixel", "poco", "intel", "radeon", "rtx", "geforce"}
VARIANTS = {
    "про": "pro", "макс": "max", "ультра": "ultra", "мини": "mini", "плюс": "plus",
    "pro": "pro", "max": "max", "ultra": "ultra", "mini": "mini", "plus": "plus",
    "lite": "lite", "se": "se", "fe": "fe",
}
FAMILY_PATTERN = re.compile(
    "(" + "|".join(sorted(FAMILIES | ALIASES.keys(), key=lambda name: (-len(name), name))) + r")([0-9]+)"
)
RUSSIAN = re.compile(r"[а-я]+")
LETTERS_DIGITS = re.compile(r"(?=.*[a-zа-я])(?=.*[0-9])[a-zа-я0-9]+")
STEMMER = stemmer("russian")


@lru_cache(maxsize=65536)
def stem_word(word):
    return STEMMER.stemWord(word) if RUSSIAN.fullmatch(word) else word


def canonical_words(text):
    if not isinstance(text, str):
        return ()
    words = []
    normalized = normalize("NFKC", text).casefold().replace("ё", "е")
    for word in TOKEN.findall(normalized):
        if joined := FAMILY_PATTERN.fullmatch(word):
            root, number = joined.groups()
            words.extend((ALIASES.get(root, root), number))
        else:
            words.append(ALIASES.get(word, word))
    return tuple(words)


def char_ngrams(words, size):
    grams = set()
    for word in set(words):
        padded = f"^{word}$"
        grams.update(padded[i:i + size] for i in range(len(padded) - size + 1))
    return frozenset(grams)


def model_terms(words):
    codes = set()
    variants = set()
    for i, word in enumerate(words):
        preceding = words[i - 1] if i else ""
        following = words[i + 1:i + 3]
        if LETTERS_DIGITS.fullmatch(word):
            code = word
        elif word.isascii() and word.isdecimal() and preceding in FAMILIES:
            code = f"{preceding}:{word}"
        elif word.isascii() and word.isdecimal() and len(preceding) == 1 and preceding.isalpha():
            code = preceding + word
        else:
            continue
        codes.add(code)
        for option in following:
            if option not in VARIANTS:
                break
            variants.add(f"{code}:{VARIANTS[option]}")
    return frozenset(codes), frozenset(variants)


@lru_cache(maxsize=8192)
def describe_text(text):
    words = canonical_words(text)
    stems = frozenset(map(stem_word, words))
    phrase = f" {' '.join(VARIANTS.get(word, word) for word in words)} "
    codes, variants = model_terms(words)
    return stems, phrase, char_ngrams(words, 3), char_ngrams(words, 4), codes, variants


def coverage(query, title):
    return len(query & title) / len(query) if query else np.nan


def extra_text_features(query, title):
    q_stems, q_phrase, q_tri, q_four, q_codes, q_variants = describe_text(query)
    t_stems, t_phrase, t_tri, t_four, t_codes, t_variants = describe_text(title)
    union = len(q_stems | t_stems)
    common_trigrams = len(q_tri & t_tri)
    return (
        coverage(q_stems, t_stems),
        len(q_stems & t_stems) / union if union else np.nan,
        float(q_phrase in t_phrase) if q_stems else np.nan,
        coverage(q_tri, t_tri),
        2 * common_trigrams / (len(q_tri) + len(t_tri)) if q_tri or t_tri else np.nan,
        coverage(q_four, t_four),
        coverage(q_codes, t_codes),
        float(q_codes.isdisjoint(t_codes)) if q_codes and t_codes else np.nan,
        coverage(q_variants, t_variants),
    )


def add_all_features(frame):
    frame = add_features(frame)
    extra = np.empty((len(frame), len(EXTRA_FEATURES)), dtype=np.float32)
    for i, (query, title) in enumerate(frame[TEXT].itertuples(index=False, name=None)):
        extra[i] = extra_text_features(query, title)
    frame[EXTRA_FEATURES] = extra
    describe_text.cache_clear()
    return frame



IDF_FEATURES = ["idf_coverage", "idf_jaccard", "bm25", "bm25_rank", "bm25_gap"]
FULL_FEATURES = ENRICHED_FEATURES + EXTRA_FEATURES + IDF_FEATURES
VIEW_COUNTS = {"user_views_7d", "user_item_views_7d", "user_logcat_views_7d"}
PREVIOUS_NDCG = 0.292597


@lru_cache(maxsize=16384)
def document_terms(text):
    return tuple(map(stem_word, canonical_words(text)))


def fit_idf(titles):
    frequencies = Counter()
    total_length = 0
    for title in titles:
        words = document_terms(title)
        total_length += len(words)
        frequencies.update(set(words))
    count = len(titles)
    idf = {
        token: np.log1p((count - frequency + 0.5) / (frequency + 0.5))
        for token, frequency in frequencies.items()
    }
    return idf, max(total_length / count, 1)


def add_idf(frame, idf, average_length):
    frame = add_all_features(frame)
    result = np.empty((len(frame), 3), dtype=np.float32)
    for i, (query, title) in enumerate(frame[TEXT].itertuples(index=False, name=None)):
        query_words = set(document_terms(query))
        title_counts = Counter(document_terms(title))
        shared = query_words & title_counts.keys()
        query_mass = sum(idf.get(word, 8.0) for word in sorted(query_words))
        shared_mass = sum(idf.get(word, 8.0) for word in sorted(shared))
        title_extra = title_counts.keys() - query_words
        union_mass = query_mass + sum(idf.get(word, 8.0) for word in sorted(title_extra))
        length = sum(title_counts.values())
        denominator = 1.2 * (0.25 + 0.75 * length / average_length)
        bm25 = sum(idf.get(word, 8.0) * 2.2 * title_counts[word]
                   / (title_counts[word] + denominator) for word in sorted(shared))
        result[i] = (shared_mass / query_mass if query_mass else np.nan,
                     shared_mass / union_mass if union_mass else np.nan, bm25)
    frame[IDF_FEATURES[:3]] = result
    groups = frame.groupby("search_id", sort=False)["bm25"]
    frame["bm25_rank"] = groups.rank(pct=True).astype("float32")
    frame["bm25_gap"] = frame["bm25"] - groups.transform("max")
    document_terms.cache_clear()
    return frame.drop(columns=TEXT)


FEATURE_SETS = {
    "text": ENRICHED_FEATURES + EXTRA_FEATURES,
    "idf": [name for name in FULL_FEATURES if name not in VIEW_COUNTS],
}


def prepare_training():
    columns = KEY + ["day", "target"] + BASE_FEATURES + TEXT
    raw = read_data("train.csv", columns)
    titles = raw.loc[raw["day"].le(1), ["item_id", "title"]].drop_duplicates("item_id")["title"]
    idf, average_length = fit_idf(titles)
    active = raw.loc[raw["target"].gt(0), "search_id"].unique()
    candidates = raw.loc[raw["search_id"].isin(active)].sort_values(KEY)
    return add_idf(candidates, idf, average_length), idf, average_length
