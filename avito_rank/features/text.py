import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer
from rapidfuzz import fuzz

from .base import BASE, HIST, TEXT, features
from .lexical import WORDS

STEMMER = RussianStemmer()
CYRILLIC = re.compile(r"[а-я]+")
NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")
PAIR_COLUMNS = [
    "stem_coverage",
    "stem_precision",
    "word_idf_coverage",
    "word_bm25",
    "phrase",
    "char_trigram_cosine",
    "char_trigram_coverage",
    "fuzzy_ratio",
    "fuzzy_partial",
    "fuzzy_token_sort",
    "query_word_count",
    "title_word_count",
    "number_coverage",
    "number_conflict",
]
FUZZY_COLUMNS = ("fuzzy_ratio", "fuzzy_partial", "fuzzy_token_sort")
FUZZY_FEATURES = (
    *FUZZY_COLUMNS,
    "fuzzy_ratio_centered",
    "fuzzy_ratio_rank",
    "fuzzy_ratio_gap",
)
VIEW_COUNTS = ["user_views_7d", "user_item_views_7d", "user_logcat_views_7d"]
ROBUST_HISTORY = [
    "user_known",
    "user_history_present",
    "seen_item",
    "seen_category",
    "user_logcat_view_share_7d",
    "price_vs_user_logcat_median_7d",
    "history_price_rank",
]
EXTENDED_HISTORY = HIST + [
    "seen_item",
    "seen_category",
    "history_price_rank",
    "item_view_recency",
    "category_view_recency",
]


@lru_cache(maxsize=32768)
def stem(word):
    return STEMMER.stem(word) if CYRILLIC.fullmatch(word) else word


@lru_cache(maxsize=32768)
def text_parts(value):
    clean = value.lower().replace("ё", "е").replace("[скрыто]", " ")
    tokens = WORDS.findall(clean)
    normalized = " ".join(tokens)
    padded = f" {normalized} " if normalized else ""
    trigrams = frozenset(padded[i : i + 3] for i in range(len(padded) - 2))
    numbers = frozenset(n.replace(",", ".") for n in NUMBERS.findall(clean))
    return normalized, tuple(stem(word) for word in tokens), trigrams, numbers


def pair_features(frame, include_fuzzy=True):
    columns = (
        PAIR_COLUMNS
        if include_fuzzy
        else [column for column in PAIR_COLUMNS if column not in FUZZY_COLUMNS]
    )
    values = np.empty((len(frame), len(columns)), dtype=np.float32)
    queries = frame["query"].to_numpy()
    titles = frame["title"].to_numpy()
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    start = 0
    for size in sizes:
        stop = start + size
        query, query_tokens, query_grams, query_numbers = text_parts(queries[start])
        query_words = set(query_tokens)
        documents = [text_parts(title) for title in titles[start:stop]]
        counts = Counter(
            word for _, tokens, _, _ in documents for word in query_words.intersection(tokens)
        )
        idf = {
            word: np.log1p((size - counts[word] + 0.5) / (counts[word] + 0.5))
            for word in query_words
        }
        total_idf = sum(idf.values())
        mean_length = sum(len(tokens) for _, tokens, _, _ in documents) / size
        for offset, (title, title_tokens, title_grams, title_numbers) in enumerate(documents):
            frequencies = Counter(title_tokens)
            common = query_words.intersection(frequencies)
            word_weight = sum(idf[word] for word in common)
            length_norm = 0.35 + 0.65 * len(title_tokens) / max(mean_length, 1)
            bm25 = sum(
                idf[word] * 2.2 * frequencies[word] / (frequencies[word] + 1.2 * length_norm)
                for word in common
            )
            shared_grams = len(query_grams & title_grams)
            fuzzy = ()
            if include_fuzzy:
                fuzzy = (
                    fuzz.ratio(query, title) / 100 if query and title else 0,
                    fuzz.partial_ratio(query, title) / 100 if query and title else 0,
                    fuzz.token_sort_ratio(query, title) / 100 if query and title else 0,
                )
            values[start + offset] = (
                len(common) / max(len(query_words), 1),
                len(common) / max(len(frequencies), 1),
                word_weight / total_idf if total_idf else 0,
                bm25,
                float(bool(query) and f" {query} " in f" {title} "),
                shared_grams / max((len(query_grams) * len(title_grams)) ** 0.5, 1),
                shared_grams / max(len(query_grams), 1),
                *fuzzy,
                len(query_tokens),
                len(title_tokens),
                len(query_numbers & title_numbers) / max(len(query_numbers), 1),
                float(bool(query_numbers and title_numbers) and not query_numbers & title_numbers),
            )
        start = stop
    return pd.DataFrame(values, index=frame.index, columns=columns)


def build(frame, include_fuzzy=True):
    """Build features for complete, contiguous searches in prep() order."""
    frame_features = features(frame)
    frame_features = pd.concat(
        [frame_features, pair_features(frame, include_fuzzy=include_fuzzy)], axis=1
    )
    groups = frame["search_id"]
    location = frame.groupby(["search_id", "location_id"], sort=False)
    frame_features["location_share"] = (
        location["pctr"].transform("size") / frame_features["group_size"]
    )
    frame_features["location_pctr_gap"] = location["pctr"].transform("max") - frame["pctr"]
    frame_features["price_rank"] = (
        frame_features["log_price"].groupby(groups, sort=False).rank(pct=True)
    )
    frame_features["age_rank"] = frame["item_age_days"].groupby(groups, sort=False).rank(pct=True)
    relative = ("pctr", "coverage", "word_bm25", "char_trigram_cosine")
    if include_fuzzy:
        relative += ("fuzzy_ratio",)
    for name in relative:
        within_search = frame_features[name].groupby(groups, sort=False)
        frame_features[f"{name}_centered"] = frame_features[name] - within_search.transform("mean")
        if name != "pctr":
            frame_features[f"{name}_rank"] = within_search.rank(pct=True)
            frame_features[f"{name}_gap"] = frame_features[name] - within_search.transform("max")
    frame_features["seen_item"] = frame_features["user_item_views_7d"].clip(upper=1)
    frame_features["seen_category"] = frame_features["user_logcat_views_7d"].clip(upper=1)
    price_distance = -frame_features["price_vs_user_logcat_median_7d"].abs()
    frame_features["history_price_rank"] = price_distance.groupby(groups, sort=False).rank(pct=True)
    for scope in ("item", "category"):
        source = "user_item_hours_since_view" if scope == "item" else "user_logcat_hours_since_view"
        hours = frame_features[source]
        minimum_age = (frame["day"] - 8).clip(lower=0) * 24
        frame_features[f"{scope}_view_recency"] = (hours - minimum_age) / (168 - minimum_age).clip(
            lower=24
        )
    return frame_features.astype("float32", copy=False)


def feature_columns(frame_features, history, text):
    history_columns = {
        "full": HIST,
        "robust": ROBUST_HISTORY,
        "robust_with_counts": ROBUST_HISTORY + VIEW_COUNTS,
        "extended": EXTENDED_HISTORY,
        "none": [],
    }
    if text == "basic":
        return BASE + TEXT + history_columns[history]
    history_fields = set(
        EXTENDED_HISTORY
        + [
            "user_item_hours_since_view",
            "user_logcat_hours_since_view",
        ]
    )
    if text == "rich_no_fuzzy":
        history_fields.update(FUZZY_FEATURES)
    return [column for column in frame_features if column not in history_fields] + history_columns[
        history
    ]
