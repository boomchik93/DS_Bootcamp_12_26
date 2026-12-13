import numpy as np
import pandas as pd


def ndcg(df: pd.DataFrame, score) -> pd.Series:
    rankings = df[["search_id", "item_id", "target"]].copy()
    rankings["score"] = np.asarray(score)
    if not np.isfinite(rankings.score).all():
        raise ValueError("nonfinite score")

    def dcg(rows, column, ascending):
        rows = rows.sort_values(["search_id", column, "item_id"], ascending=[True, ascending, True])
        rows["rank"] = rows.groupby("search_id", sort=False).cumcount()
        rows = rows[rows["rank"] < 10]
        return (rows.target / np.log2(rows["rank"] + 2)).groupby(rows.search_id, sort=False).sum()

    ideal = dcg(rankings, "target", False)
    actual = dcg(rankings, "score", False)
    return (actual[ideal > 0] / ideal[ideal > 0]).sort_index()


class RankingMetric:
    """Evaluate contiguous, item-ID-sorted queries with the official tie rule."""

    def __init__(self, data: pd.DataFrame) -> None:
        sizes = data.groupby("search_id", sort=False).size()
        self.starts = np.r_[0, sizes.to_numpy().cumsum()[:-1]]
        self.groups = np.repeat(np.arange(len(sizes)), sizes.to_numpy())
        self.keys = sizes.index
        self.labels = data["target"].to_numpy()
        self.discounts = 1 / np.log2(np.arange(2, 12))
        self.ideal = self.dcg(np.lexsort((-self.labels, self.groups)))

    def dcg(self, order: np.ndarray) -> np.ndarray:
        groups = self.groups[order]
        ranks = np.arange(len(order)) - self.starts[groups]
        top = ranks < 10
        return np.bincount(
            groups[top],
            weights=self.labels[order[top]] * self.discounts[ranks[top]],
            minlength=len(self.keys),
        )

    def scores(self, predictions: np.ndarray) -> pd.Series:
        # lexsort is stable, and the incoming rows are ordered by item_id within each query.
        actual = self.dcg(np.lexsort((-predictions, self.groups)))
        eligible = self.ideal > 0
        return pd.Series(actual[eligible] / self.ideal[eligible], index=self.keys[eligible])

    def contact_hit(self, predictions: np.ndarray) -> float:
        order = np.lexsort((-predictions, self.groups))
        groups = self.groups[order]
        top = np.arange(len(order)) - self.starts[groups] < 10
        contact = self.labels == 3
        all_contacts = np.bincount(self.groups[contact], minlength=len(self.keys)) > 0
        hits = np.bincount(groups[top & contact[order]], minlength=len(self.keys)) > 0
        return float(hits[all_contacts].mean())


def interval(scores: pd.Series, baseline: pd.Series, repeats: int = 1000) -> list[float]:
    scores, baseline = scores.align(baseline, join="inner")
    delta = (scores - baseline).to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(repeats)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
