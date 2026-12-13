import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from avito_rank.metrics import RankingMetric

from .scenarios import SCENARIOS, Scenario


def block(cache, case):
    data = pd.read_pickle(cache / f"d{case.day}.pkl")
    features = pd.read_pickle(cache / f"f{case.key}.pkl")
    offset = (data.base + data.att).values / 2
    if not case.stress:
        features["margin"] = offset - pd.Series(offset).groupby(data.search_id).transform("max")
    else:
        stress_scores = data.stress - 0.25 * data.text
        features["margin"] = stress_scores - stress_scores.groupby(data.search_id).transform("max")
    return data, features, offset


def fit(data, features, offset, hard):
    metric = RankingMetric(data)
    rng = np.random.default_rng(42)
    pairs = []
    scales = []
    for a, b in zip(metric.starts, np.r_[metric.starts[1:], len(data)]):
        rows = np.arange(a, b)
        negatives = rows[metric.labels[rows] == 0]
        if not len(negatives):
            continue
        random = rng.permutation(negatives)
        if hard:
            top = negatives[np.argsort(-offset[negatives])[:6]]
            random = np.r_[top, random[~np.isin(random, top)]]
        for positive in rows[metric.labels[rows] > 0]:
            scales.extend(
                [
                    (
                        1.0
                        if not hard or len(random) <= 10
                        else 10 / len(random) * (1 if k < 6 else (len(random) - 6) / 4)
                    )
                    for k in range(min(10, len(random)))
                ]
            )
            pairs.extend((positive, j) for j in random[:10])
    i, j = np.array(pairs).T
    weight = metric.labels[i] / metric.ideal[metric.groups[i]]
    if hard == "weighted":
        weight *= np.array(scales)

    def objective(y, residual):
        err = expit((offset[j] + residual[j]) - (offset[i] + residual[i]))
        g = weight * err
        h = g * (1 - err)

        def counts(ids, w):
            return np.bincount(ids, w, minlength=len(y))

        return counts(j, g) - counts(i, g), counts(j, h) + counts(i, h)

    model = lgb.LGBMRegressor(
        objective=objective,
        n_estimators=60,
        learning_rate=0.04,
        num_leaves=7,
        reg_lambda=50,
        min_child_samples=300,
        n_jobs=2,
        verbosity=-1,
    )
    return model.fit(features, metric.labels.astype(float))


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    for name in ["random", "hard", "weighted"]:
        model = fit(*block(cache, Scenario(2)), False if name == "random" else name)
        for case in SCENARIOS:
            _, features, _ = block(cache, case)
            np.save(cache / f"{name}-{case.key}.npy", model.predict(features, raw_score=True))
