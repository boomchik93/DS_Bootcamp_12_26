from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

KEYS = ["search_id", "item_id"]
TRAIN_DAYS = range(5)
TEST_DAYS = range(8, 13)


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"search_id": str, "item_id": str}, keep_default_na=True)
    if df.duplicated(["search_id", "item_id"]).any():
        raise ValueError("duplicate keys")
    if df.groupby("search_id").day.nunique().max() != 1:
        raise ValueError("search crosses days")
    for column in ("query", "title"):
        df[column] = df[column].fillna("")
    return df


def split(df: pd.DataFrame, day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df.day <= day - 2].copy(), df[df.day == day].copy()


def sort_candidates(data: pd.DataFrame) -> pd.DataFrame:
    data = data.sort_values(["search_id", "item_id"]).reset_index(drop=True)
    return data


def load_dataset(cache: Path, days: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = tuple(days)

    def concatenate(prefix: str) -> pd.DataFrame:
        return pd.concat(
            [pd.read_pickle(cache / f"{prefix}{day}.pkl") for day in days], ignore_index=True
        )

    data = concatenate("d")
    features = concatenate("f")
    if len(features) != len(data):
        raise ValueError("Cache contains different numbers of rows and feature vectors")
    order = data.sort_values(KEYS).index
    return data.loc[order].reset_index(drop=True), features.loc[order].reset_index(drop=True)
