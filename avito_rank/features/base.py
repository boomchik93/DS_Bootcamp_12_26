import re

import numpy as np
import pandas as pd

from .lexical import words

BASE = [
    "pctr",
    "pctr_rank",
    "pctr_diff",
    "group_size",
    "category",
    "log_price",
    "nonpositive_price",
    "price_relative",
    "age",
    "age_relative",
]
TEXT = [
    "coverage",
    "title_coverage",
    "exact",
    "number_match",
    "char_jaccard",
    "query_len",
    "title_len",
]
HIST = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
HOURS = ["user_item_hours_since_view", "user_logcat_hours_since_view"]


def features(data):
    groups = data.groupby("search_id", sort=False)
    result = pd.DataFrame(index=data.index)
    result["pctr"] = data.pctr
    result["pctr_rank"] = groups.pctr.rank(ascending=False, pct=True)
    result["pctr_diff"] = data.pctr - groups.pctr.transform("max")
    result["group_size"] = groups.pctr.transform("size")
    result["category"] = data.category
    price = data.price.where(data.price > 0)
    result["log_price"] = np.log(price)
    result["nonpositive_price"] = (data.price <= 0).astype(int)
    result["price_relative"] = result.log_price - result.log_price.groupby(
        data.search_id
    ).transform("median")
    result["age"] = data.item_age_days
    result["age_relative"] = data.item_age_days - groups.item_age_days.transform("median")

    def text_features(query, title):
        query_words = words(query)
        title_words = words(title)
        query_numbers = set(re.findall(r"\d+", query))
        title_numbers = set(re.findall(r"\d+", title))
        query_chars = set(query.lower())
        title_chars = set(title.lower())
        all_chars = query_chars | title_chars
        return (
            len(query_words & title_words) / len(query_words) if query_words else 0,
            len(query_words & title_words) / len(title_words) if title_words else 0,
            int(bool(query) and query.lower().replace("ё", "е") == title.lower().replace("ё", "е")),
            int(bool(query_numbers) and query_numbers == title_numbers),
            len(query_chars & title_chars) / len(all_chars) if all_chars else 0,
            len(query),
            len(title),
        )

    text_values = np.array(
        [text_features(query, title) for query, title in zip(data["query"], data["title"])],
        dtype=np.float32,
    )
    for index, column in enumerate(TEXT):
        result[column] = text_values[:, index]
    for column in HIST + HOURS:
        result[column] = pd.to_numeric(data[column], errors="coerce")
    return result.astype("float32")
