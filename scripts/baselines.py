"""Recalculate the day 4 baselines and basic dataset counts without training."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito_rank import lexical_scores, ndcg

ROOT = Path(__file__).resolve().parents[1]


def main():
    train = pd.read_csv(ROOT / "data/train.csv.gz", usecols=["search_id", "day", "target"])
    groups = train.groupby("search_id", sort=False)
    print(
        f"Train: {len(train):,} rows, {groups.ngroups:,} searches, "
        f"{int(groups.target.max().gt(0).sum()):,} active, median size {groups.size().median():g}"
    )
    print(train.target.value_counts(normalize=True).sort_index())
    day = (
        pd.concat(
            chunk[chunk.day == 4]
            for chunk in pd.read_csv(
                ROOT / "data/train.csv.gz",
                chunksize=200000,
                usecols=[
                    "search_id",
                    "item_id",
                    "day",
                    "query",
                    "title",
                    "pctr",
                    "target",
                ],
            )
        )
        .fillna({"query": "", "title": ""})
        .reset_index(drop=True)
    )
    by_search = day.groupby("search_id")
    day = day[by_search.target.transform("max") > 0].reset_index(drop=True)
    groups = day.groupby("search_id")
    print(f"Day 4: {groups.ngroups:,} active searches")
    # For a uniform random permutation, each slot has the group's mean gain.
    weights = 1 / np.log2(np.arange(2, 12))
    discounts = np.r_[0.0, weights.cumsum()]
    ranks = groups.target.rank(method="first", ascending=False).astype(int)
    ideal = (day.target / np.log2(1 + ranks)).where(ranks <= 10, 0).groupby(day.search_id).sum()
    expected = groups.target.mean() * discounts[groups.size().clip(upper=10)] / ideal
    print(f"Random expectation: {expected.mean():.6f}")
    print(f"pctr: {ndcg(day, day.pctr).mean():.6f}")
    print(f"Lexical + pctr: {ndcg(day, lexical_scores(day)).mean():.6f}")


if __name__ == "__main__":
    main()
