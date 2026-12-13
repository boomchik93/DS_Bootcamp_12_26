import re

import numpy as np
import pandas as pd

WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def words(text):
    return set(WORDS.findall(str(text).lower().replace("ё", "е").replace("[скрыто]", "")))


def coverage(query, title):
    query_words = words(query)
    return len(query_words & words(title)) / len(query_words) if query_words else 0.0


def lexical_scores(df):
    coverages = np.fromiter(
        (coverage(query, title) for query, title in zip(df["query"], df["title"])),
        dtype=np.float32,
        count=len(df),
    )
    rankings = pd.DataFrame(
        {
            "search_id": df.search_id.to_numpy(),
            "item_id": df.item_id.to_numpy(),
            "coverages": coverages,
            "pctr": df.pctr.to_numpy(),
            "pos": np.arange(len(df)),
        }
    )
    rankings = rankings.sort_values(
        ["search_id", "coverages", "pctr", "item_id"],
        ascending=[True, False, False, True],
    )
    rankings["score"] = -rankings.groupby("search_id", sort=False).cumcount()
    return rankings.sort_values("pos").score.to_numpy()
