import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from .text import build, stem

TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдежзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sch - y - e yu ya".split(),
        )
    )
)


@lru_cache(maxsize=32768)
def tokens(value):
    words = re.findall(r"[а-яa-z]+|\d+", value.lower().replace("ё", "е").replace("[скрыто]", " "))
    return tuple(stem(word).translate(TRANSLIT).replace("-", "") for word in words)


def intent_features(frame):
    columns = [
        "soft_mean",
        "soft_min",
        "soft_first",
        "soft_last",
        "soft_recall",
        "token_recall",
        "number_recall",
        "joined_match",
        "first_match",
        "token_support",
        "best_neighbor",
        "mean_neighbor",
        "neighbor_price",
        "neighbor_pctr",
        "neighbor_age",
    ]
    values = np.zeros((len(frame), len(columns)), dtype=np.float32)
    prices = np.log1p(frame.price.clip(lower=0).to_numpy())
    ages = np.log1p(frame.item_age_days.to_numpy())
    pctrs = frame.pctr.to_numpy()
    queries, titles = frame["query"].to_numpy(), frame.title.to_numpy()
    start = 0
    for size in frame.groupby("search_id", sort=False).size().to_numpy():
        stop = start + size
        query = tokens(queries[start])
        docs = [tokens(title) for title in titles[start:stop]]
        words = set(query)
        numbers = {word for word in words if word.isdigit()}
        frequencies = Counter(word for doc in docs for word in set(doc))
        for i, doc in enumerate(docs, start):
            scores = [
                max((fuzz.ratio(word, token) for token in doc), default=0) / 100 for word in query
            ] or [0]
            others = set(doc) - words
            values[i, :10] = (
                sum(scores) / len(scores),
                min(scores),
                scores[0],
                scores[-1],
                sum(s >= 0.8 for s in scores) / len(scores),
                len(words.intersection(doc)) / max(len(words), 1),
                len(numbers.intersection(doc)) / max(len(numbers), 1),
                bool(query) and "".join(query) in "".join(doc),
                bool(query and doc) and query[0] == doc[0],
                sum(frequencies[w] - 1 for w in others) / max(len(others) * (size - 1), 1),
            )
        if size > 1:
            normalized = [" ".join(sorted(doc)) for doc in docs]
            similarity = process.cdist(normalized, normalized, scorer=fuzz.ratio) / 100
            np.fill_diagonal(similarity, 0)
            weights = similarity**6
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
            values[start:stop, 10] = similarity.max(axis=1)
            values[start:stop, 11] = similarity.sum(axis=1) / (size - 1)
            for j, source in enumerate((prices, pctrs, ages), 12):
                block = source[start:stop]
                values[start:stop, j] = block - weights @ block
        start = stop
    result = pd.DataFrame(values, columns=columns, index=frame.index)
    for name in ("soft_mean", "token_recall", "mean_neighbor"):
        result[f"{name}_rank"] = result[name].groupby(frame.search_id, sort=False).rank(pct=True)
    return result.astype("float32")


def prior_impressions(frame):
    """Count strictly earlier appearances of the same listing in similar searches.

    Age increases with time for a fixed listing. Equal rounded ages are unordered.
    Use all impressions before selecting active searches for model training.
    """
    keys = ["day", "item_id", "location_id", "query", "user_views_7d"]
    age = frame["item_age_days"]
    groups = frame.groupby(keys, sort=False, dropna=False)
    count = groups["item_age_days"].rank(method="min") - 1
    first = groups["item_age_days"].transform("min")
    result = pd.DataFrame(index=frame.index)
    result["prior_count"] = count
    result["prior_minutes"] = ((age - first) * 1440).where(count > 0)
    result["prior_share"] = count.gt(0).groupby(frame.search_id, sort=False).transform("mean")
    return result.astype("float32")


def offer_features(frame, rich):
    search = frame.search_id
    price = frame.price
    age = frame.item_age_days
    title = frame.title.str.lower().str.replace("ё", "е", regex=False)
    result = pd.DataFrame(index=frame.index)
    result["round_price"] = np.select(
        [price.mod(unit).eq(0) for unit in (1000, 100, 50, 10)], [4, 3, 2, 1], 0
    )
    result["price_ending"] = price.mod(100)
    result["same_price"] = price.groupby([search, price], sort=False).transform("size")
    result["same_title"] = price.groupby([search, title], sort=False).transform("size")
    result["same_title_price"] = rich.log_price - rich.log_price.groupby(
        [search, title], sort=False
    ).transform("median")
    result["title_digits"] = title.str.count(r"\d")
    result["title_punctuation"] = title.str.count(r"[^\w\s]")
    result["title_upper"] = frame.title.str.count(r"[А-ЯЁA-Z]")
    result["title_latin"] = title.str.count(r"[a-z]")
    result["title_promo"] = title.str.contains(
        r"гаранти|доставк|в наличии|рассроч|оптом|магазин|аренд|прокат|под заказ|скрыто"
    )
    result["title_condition"] = title.str.contains(r"новы|новая|новое|идеал|оригинал|состояни")
    result["title_used"] = title.str.contains(r"\bб[ /.-]?у\b|подержан|пробег|на запчаст")
    result["title_length_diff"] = rich.title_len - rich.title_len.groupby(
        search, sort=False
    ).transform("median")
    by_age = age.sort_values()
    sorted_groups = by_age.groupby(search, sort=False)
    result["nearest_age"] = np.fmin(sorted_groups.diff(), -sorted_groups.diff(-1))
    result["age_ratio"] = np.log1p(age) - np.log1p(
        age.groupby(search, sort=False).transform("median")
    )
    for name, values in (("price", price), ("age", age), ("pctr", frame.pctr)):
        group = values.groupby(search, sort=False)
        mean = group.transform("mean")
        std = group.transform("std")
        result[f"{name}_dispersion"] = std / mean.replace(0, np.nan)
        result[f"{name}_z"] = (values - mean) / std.replace(0, np.nan)
    result["log_price_std"] = rich.log_price.groupby(search, sort=False).transform("std")
    result["log_age_std"] = np.log1p(age).groupby(search, sort=False).transform("std")
    result["price_distance"] = rich.price_relative.abs()
    result["personal_distance"] = rich.price_vs_user_logcat_median_7d.abs()
    return result.astype("float32")


def prepare(frame, *, active_only=False):
    """Input follows search_id, item_id order. Other searches only contribute earlier impressions."""
    prior = prior_impressions(frame)
    if active_only:
        keep = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
        frame = frame.loc[keep].reset_index(drop=True)
        prior = prior.loc[keep].reset_index(drop=True)
    rich = build(frame)
    features = pd.concat([rich, prior, offer_features(frame, rich), intent_features(frame)], axis=1)
    return frame, features
