from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import TEST_DAYS, TRAIN_DAYS, load_dataset
from .models.attention import predict as score_attention
from .models.char_model import BATCH_SIZE, CharNet, representations

CHUNK_SIZE = 100_000


@torch.no_grad()
def score_characters(test: pd.DataFrame, checkpoint: Path) -> np.ndarray:
    model = CharNet()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    scores = []
    for start in range(0, len(test), CHUNK_SIZE):
        chunk = test.iloc[start : start + CHUNK_SIZE]
        features = representations(chunk)
        scores.extend(
            model(features, rows).numpy() for rows in torch.arange(len(chunk)).split(BATCH_SIZE)
        )
    return np.concatenate(scores)


def get_predictions(cache: Path, char_seeds: tuple[int, ...] = (42, 123, 777)) -> None:
    train, train_features = load_dataset(cache, TRAIN_DAYS)
    test, test_features = load_dataset(cache, TEST_DAYS)
    (attention_scores,) = score_attention(train, train_features, test, [test_features], seeds=(42,))
    np.save(cache / "control-test.npy", attention_scores)
    del train, train_features, test_features
    for seed in char_seeds:
        scores = score_characters(test, cache / f"early-{seed}.pt")
        np.save(cache / f"char-test-{seed}.npy", scores)
