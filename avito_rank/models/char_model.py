import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn

from ..metrics import RankingMetric
from .attention import batches

HASH_SIZE = 65536
MAX_NGRAMS = 80
BATCH_SIZE = 4096


def representations(data: pd.DataFrame) -> list[tuple[torch.Tensor, torch.Tensor]]:
    vectorizer = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        n_features=HASH_SIZE,
        binary=True,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    result = []
    for col in ("query", "title"):
        codes, docs = pd.factorize(data[col])
        x = vectorizer.transform(docs)
        pos = np.arange(x.nnz) - np.repeat(x.indptr[:-1], np.diff(x.indptr))
        keep = pos < MAX_NGRAMS
        idx = np.zeros((len(docs), MAX_NGRAMS), dtype=np.int32)
        idx[np.repeat(np.arange(len(docs)), np.diff(x.indptr))[keep], pos[keep]] = (
            x.indices[keep] + 1
        )
        result.append((torch.from_numpy(idx), torch.tensor(codes)))
    return result


class CharNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(HASH_SIZE + 1, 24, padding_idx=0, mode="mean")
        self.head = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, features, rows):
        q, t = [self.emb(table[codes[rows]]) for table, codes in features]
        return self.head(torch.cat([t, q, (q - t).abs()], 1)).flatten()


def train_char_model(
    cache: Path, early: bool = False, seed: int = 42, validation_days: tuple[int, ...] = (3, 4)
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    training = pd.read_pickle(cache / "d2.pkl")
    features = representations(training)
    metric = RankingMetric(training)
    offset = torch.tensor(((training.att + training.base) / 2).values, dtype=torch.float32)
    target = torch.tensor(metric.labels / metric.ideal[metric.groups], dtype=torch.float32)
    model = CharNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.009)
    for epoch in range(1 if early else 5):
        for rows, mask in batches(training, True):
            delta = model(features, rows.flatten()).reshape(rows.shape)
            score = (offset[rows] + delta).masked_fill(mask, -1000)
            loss = -(score.log_softmax(1) * target[rows].masked_fill(mask, 0)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(epoch, loss.item(), flush=True)
    model.eval()
    if early:
        torch.save(model.state_dict(), cache / f"early-{seed}.pt")
    for day in validation_days:
        validation = pd.read_pickle(cache / f"d{day}.pkl")
        validation_features = representations(validation)
        with torch.no_grad():
            prediction = torch.cat(
                [
                    model(validation_features, r)
                    for r in torch.arange(len(validation)).split(BATCH_SIZE)
                ]
            ).numpy()
        name = ("early" if seed == 42 else f"early{seed}") if early else "char"
        np.save(cache / f"{name}-{day}.npy", prediction)


if __name__ == "__main__":
    for seed in [42, 123, 777] if "--early" in sys.argv else [42]:
        train_char_model(Path(sys.argv[1]), "--early" in sys.argv, seed)
