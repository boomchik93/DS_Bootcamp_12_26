import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, load_dataset, sort_candidates
from .features.competition import prepare
from .features.history import thin_history
from .metrics import RankingMetric
from .models import attention, hybrid


def prepare_days(cache: Path, part: str) -> None:
    df = load(f"data/{part}.csv.gz")
    for day, frame in df.groupby("day"):
        rows, features = prepare(sort_candidates(frame), active_only=part == "train")
        rows.to_pickle(cache / f"d{day}.pkl")
        features.to_pickle(cache / f"f{day}.pkl")
        print(part, day, flush=True)


def stress_features(data, features):
    stress = thin_history(features, data.search_id)
    stress["personal_distance"] = stress.price_vs_user_logcat_median_7d.abs()
    return stress


def hybrid_scores(train, train_features, variants):
    recipe = json.loads(Path("experiments/hybrid/frozen.json").read_text())
    return hybrid.predict(train, train_features, variants, recipe)


def fit_fold(cache: Path, day: int) -> None:
    train, train_features = load_dataset(cache, range(day - 1))
    validation, valid_features = load_dataset(cache, [day])
    variants = [valid_features]
    if day == 4:
        variants.append(stress_features(validation, valid_features))
    for i, score in enumerate(hybrid_scores(train, train_features, variants)):
        np.save(cache / f"base-{day}-{i}.npy", score)
    scores = attention.predict(train, train_features, validation, variants)
    for i, prediction in enumerate(scores):
        print(day, i, RankingMetric(validation).scores(prediction).mean(), flush=True)
        np.save(cache / f"attention-{day}-{i}.npy", prediction)


def predict_day_two(cache: Path) -> pd.DataFrame:
    fit_fold(cache, day=2)
    rows, _ = load_dataset(cache, [2])
    rows["att"] = np.load(cache / "attention-2-0.npy")
    rows["base"] = np.load(cache / "base-2-0.npy")
    return rows
