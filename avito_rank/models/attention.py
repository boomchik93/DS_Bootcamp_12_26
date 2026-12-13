from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..metrics import RankingMetric
from .hybrid import neural_features


class SetRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Dropout(0.2))
        self.attention = nn.Linear(64, 3 * 32)
        self.head = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 1))

    def forward(self, x, mask):
        h = self.encode(x)
        q, k, v = self.attention(h).reshape(*x.shape[:2], 3, 2, 16).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / 4
        weights = scores.masked_fill(mask[:, None, None, :], -torch.inf).softmax(-1)
        context = (weights @ v).transpose(1, 2).flatten(2)
        return self.head(torch.cat([h, context], -1)).squeeze(-1).masked_fill(mask, -1000)


def batches(frame: pd.DataFrame, shuffle: bool = False):
    sizes = torch.tensor(frame.groupby("search_id", sort=False).size().to_numpy())
    starts = sizes.cumsum(0) - sizes
    order = torch.randperm(len(sizes)) if shuffle else torch.arange(len(sizes))
    for ids in order.split(128):
        offsets = torch.arange(sizes[ids].max())[None, :]
        mask = offsets >= sizes[ids, None]
        yield (starts[ids, None] + offsets).masked_fill(mask, 0), mask


def attention_features(features):
    return neural_features(features).join(features.loc[:, "soft_mean":])


def predict(
    train: pd.DataFrame,
    train_features: pd.DataFrame,
    valid: pd.DataFrame,
    variants: list[pd.DataFrame],
    seeds: tuple[int, ...] = (42, 123),
    objective: Optional[Callable] = None,
) -> list[np.ndarray]:
    torch.set_num_threads(3)
    x = attention_features(train_features)
    mean, std = x.mean(), x.std().clip(lower=0.02)

    def normalize(frame):
        return torch.tensor(
            ((frame - mean) / std).clip(-4, 4).fillna(0).to_numpy(), dtype=torch.float32
        )

    x = normalize(x)
    validation_inputs = [normalize(attention_features(frame)) for frame in variants]
    metric = RankingMetric(train)
    target = torch.tensor(metric.labels / metric.ideal[metric.groups], dtype=torch.float32)
    outputs = [[] for _ in validation_inputs]
    validation = list(batches(valid))
    for seed in seeds:
        torch.manual_seed(seed)
        model = SetRanker(x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
        for epoch in range(1, 9):
            model.train()
            for rows, mask in batches(train, True):
                logits = model(x[rows], mask)
                gain = target[rows].masked_fill(mask, 0)
                loss = -(gain * logits.log_softmax(1)).sum(1).mean()
                if objective is not None:
                    loss = objective(logits, gain, mask, loss)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            if epoch in (4, 6, 8):
                model.eval()
                with torch.no_grad():
                    for values, scores in zip(validation_inputs, outputs):
                        scores.append(
                            torch.cat([model(values[r], m)[~m] for r, m in validation]).numpy()
                        )
        print("attention seed", seed, flush=True)
    return [np.mean(arr, axis=0) for arr in outputs]
