"""Compare ranking variants with half25 on paired searches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.metrics import RankingMetric, interval

from .scenarios import SCENARIOS, Scenario

NETWORKS = ("seed", "lambda", "approx", "control", "lambda123")
MINING = ("hard", "random", "weighted")
TEXT = ("char", "early", "e5")


def single_variants(
    cache: Path, case: Scenario, data: pd.DataFrame, baseline: np.ndarray
) -> dict[str, np.ndarray]:
    variants = {"half25": baseline}
    for name in (*NETWORKS, *MINING, *TEXT):
        suffix = case.day if name in TEXT else case.key
        path = cache / f"{name}-{suffix}.npy"
        if not path.exists():
            continue
        scores = np.load(path)
        if name in NETWORKS:
            for weight in (0.2, 0.4):
                variants[f"{name}_{weight}"] = (1 - weight) * baseline + weight * scores
        elif name == "e5":
            rank = pd.Series(scores).groupby(data.search_id).rank(pct=True).values
            for weight in (0.5, 1.0, 2.0):
                variants[f"e5_{weight}"] = baseline + weight * scores
            variants["e5_rank"] = baseline + 0.1 * rank
        else:
            weights = (0.25, 0.5) if name in MINING else (0.01, 0.05, 0.25, 0.5)
            for weight in weights:
                variants[f"{name}_{weight}"] = baseline + weight * scores
    return variants


def add_blends(variants, cache: Path, case: Scenario, data: pd.DataFrame) -> None:
    baseline = variants["half25"]
    if "lambda123_0.2" in variants and "lambda_0.2" in variants:
        average = (
            np.load(cache / f"lambda-{case.key}.npy") + np.load(cache / f"lambda123-{case.key}.npy")
        ) / 2
        original = np.load(cache / f"orig-{case.key}.npy") if case.stress else data.att.values
        for weight in (0.2, 0.4):
            variants[f"lambda_avg_{weight}"] = (1 - weight) * baseline + weight * average
        variants["replace_attention"] = baseline + 0.5 * (average - original)
    for key in ("lambda_0.2", "lambda_0.4", "lambda_avg_0.2", "lambda_avg_0.4", "control_0.2"):
        if key in variants and "early_0.5" in variants:
            variants[key + "_char"] = variants[key] + (variants["early_0.5"] - baseline)
    paths = [cache / f"{name}-{case.day}.npy" for name in ("early", "early123", "early777")]
    if all(path.exists() for path in paths):
        mean_char = np.mean([np.load(path) for path in paths], axis=0)
        variants["early_mean"] = baseline + 0.5 * mean_char
        if "control_0.2" in variants:
            variants["control_char_mean"] = variants["control_0.2"] + 0.5 * mean_char
    if "e5_1.0" in variants and "control_0.2_char" in variants:
        for weight in (0.5, 1.0):
            variants[f"control_char_e5_{weight}"] = variants["control_0.2_char"] + (
                variants[f"e5_{weight}"] - baseline
            )


def evaluate(cache: Path, output: Path) -> None:
    results = []
    for case in SCENARIOS:
        data = pd.read_pickle(cache / f"d{case.day}.pkl")
        metric = RankingMetric(data)
        baseline = data[case.column].values
        reference = metric.scores(baseline)
        variants = single_variants(cache, case, data, baseline)
        add_blends(variants, cache, case, data)
        for name, predictions in variants.items():
            if not np.isfinite(predictions).all():
                raise ValueError(f"Nonfinite scores for {name} on {case}")
            scores = metric.scores(predictions)
            delta = (scores - reference).mean()
            results.append(
                [case.day, case.stress, name, scores.mean(), delta, *interval(scores, reference)]
            )
    table = pd.DataFrame(
        results, columns=["day", "stress", "model", "ndcg", "delta", "low", "high"]
    )
    print(table.pivot(index="model", columns=["day", "stress"], values="delta"))
    table.to_csv(output / "results.csv", index=False)


def sample_eval(cache, output):
    sample = np.load(cache / "bge.npz")
    ids = sample["idx"]
    sample_rows = pd.read_pickle(cache / "d4.pkl").iloc[ids].reset_index(drop=True)
    metric = RankingMetric(sample_rows)
    baseline = sample_rows.score.values
    ref = metric.scores(baseline)
    rows = []
    for name, v in [
        ("BGE-M3", sample["scores"]),
        ("E5", np.load(cache / "e5-4.npy")[ids]),
    ]:
        for w in [0.5, 1.0, 2.0]:
            score = metric.scores(baseline + w * v)
            delta = score - ref
            rows.append(
                [
                    name,
                    len(score),
                    w,
                    ref.mean(),
                    score.mean(),
                    delta.mean(),
                    delta.sem(),
                ]
            )
    pd.DataFrame(rows, columns=["model", "n", "w", "base", "ndcg", "delta", "se"]).to_csv(
        output / "sample.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    evaluate(args.cache, args.output)
    if (args.cache / "bge.npz").exists() and (args.cache / "e5-4.npy").exists():
        sample_eval(args.cache, args.output)
