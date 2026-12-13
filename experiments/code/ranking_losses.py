import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from avito_rank.data import load_dataset
from avito_rank.metrics import RankingMetric
from avito_rank.models.attention import predict

from .scenarios import SCENARIOS


def lambdaloss(logits, gain, mask, ce):
    rank = logits.detach().argsort(descending=True).argsort() + 1
    discounts = (rank <= 10) / torch.log2(1.0 + rank)
    weight = (gain[:, :, None] - gain[:, None, :]).relu() * (
        discounts[:, :, None] - discounts[:, None, :]
    ).abs()
    weight = weight.masked_fill(mask[:, None, :], 0)
    cost = F.softplus(logits[:, None, :] - logits[:, :, None])
    return 0.5 * ce + 0.5 * (weight * cost).sum((1, 2)).mean()


def approx(logits, gain, mask, ce):
    diff = (logits[:, None, :] - logits[:, :, None]) / 0.2
    rank = 0.5 + diff.sigmoid().masked_fill(mask[:, None, :], 0).sum(2)
    dcg = (gain * torch.sigmoid(10.5 - rank) / torch.log2(1 + rank)).sum(1)
    return ce - 3 * dcg.mean()


def networks(cache, controls=False):
    for day in [4, 3]:
        train, train_features = load_dataset(cache, range(day - 1))
        valid, valid_features = load_dataset(cache, [day])
        cases = [case for case in SCENARIOS if case.day == day]
        variants = [
            pd.read_pickle(cache / f"f{case.key}.pkl") if case.stress else valid_features
            for case in cases
        ]
        experiments = (
            [("control", None, 42), ("lambda123", lambdaloss, 123)]
            if controls
            else [
                ("lambda", lambdaloss, 42),
                ("seed", None, 777),
                ("approx", approx, 42),
            ]
        )
        for name, func, seed in experiments:
            scores = predict(train, train_features, valid, variants, seeds=(seed,), objective=func)
            for case, score in zip(cases, scores):
                np.save(cache / f"{name}-{case.key}.npy", score)
                metric = RankingMetric(valid)
                baseline = valid[case.column].values
                print(case, name, metric.scores(0.8 * baseline + 0.2 * score).mean(), flush=True)


if __name__ == "__main__":
    networks(Path(sys.argv[1]), "--controls" in sys.argv)
