"""Experimental blends for the frozen hybrid. Run with python -m experiments.code.round4."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.data import KEYS, TEST_DAYS, TRAIN_DAYS, load_dataset
from avito_rank.ensemble import blend_r4
from avito_rank.metrics import RankingMetric, interval
from avito_rank.models import attention
from avito_rank.submission import align_scores, write_submission
from avito_rank.train import fit_fold, hybrid_scores, prepare_days, stress_features


def residual(data, scores, matrix, penalty):
    """Fit regularized listwise cross entropy with the hybrid as a fixed offset."""
    from scipy.optimize import minimize

    metric = RankingMetric(data)
    y = metric.labels / metric.ideal[metric.groups]
    mass = np.bincount(metric.groups, y)

    def loss(b):
        z = scores + matrix @ b
        z -= np.maximum.reduceat(z, metric.starts)[metric.groups]
        e = np.exp(z)
        denom = np.bincount(metric.groups, e)
        error = e * (mass / denom)[metric.groups] - y
        return (
            mass @ np.log(denom) - z @ y + penalty / 2 * (b @ b),
            matrix.T @ error + penalty * b,
        )

    result = minimize(
        loss, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 60}
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def text_model(data, scores):
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(binary=True, min_df=10, ngram_range=(1, 2))
    x = vectorizer.fit_transform(data.title)
    beta = residual(data, scores, x, 50)
    return lambda rows: vectorizer.transform(rows.title) @ beta


def gate_features(data, features):
    group = features.groupby(data.search_id, sort=False)
    return np.column_stack(
        [
            np.ones(len(features)),
            group.user_history_present.transform("max"),
            group.seen_item.transform("max"),
            features.group_size / 35 - 1,
            features.query_word_count.clip(upper=6) / 3 - 1,
            features.pctr_dispersion.fillna(0),
            features.prior_share,
            features.log_price_std.fillna(0),
        ]
    )


def centered(data, scores):
    return scores - pd.Series(scores).groupby(data.search_id, sort=False).transform("mean").values


def fit_adjustments(data, features, base, attention_scores):
    x = gate_features(data, features)
    diff = centered(data, attention_scores - base)
    beta = residual(data, base + 0.25 * diff, x * diff[:, None], 100)
    return text_model(data, base), beta


def candidates(data, features, base, attention_scores, models):
    text, beta = models
    correction = text(data)
    weight = (0.25 + gate_features(data, features) @ beta).clip(0, 0.75)
    diff = attention_scores - base
    return {
        "hybrid": base,
        "attention": attention_scores,
        "text25": base + 0.25 * correction,
        "text50": base + 0.5 * correction,
        "att25": base + 0.25 * diff,
        "att50": base + 0.5 * diff,
        "gate": base + weight * diff,
        "mix25": base + 0.25 * diff + 0.25 * correction,
        "mix50": base + 0.25 * diff + 0.5 * correction,
        "half25": base + 0.5 * diff + 0.25 * correction,
        "half50": base + 0.5 * diff + 0.5 * correction,
        "gate_text": base + weight * diff + 0.5 * correction,
    }


def fold(cache, day, stress=False):
    data, features = load_dataset(cache, [day])
    if stress:
        features = stress_features(data, features)
    base = np.load(cache / f"base-{day}-{int(stress)}.npy")
    attention_scores = np.load(cache / f"attention-{day}-{int(stress)}.npy")
    return data, features, base, attention_scores


def evaluate(cache, output):
    models = fit_adjustments(*fold(cache, 2))
    results = []
    for day, stress in [(2, False), (3, False), (4, False), (4, True)]:
        data, features, base, attention_scores = fold(cache, day, stress)
        metric = RankingMetric(data)
        baseline = metric.scores(base)
        for name, score in candidates(data, features, base, attention_scores, models).items():
            if day == 2 and name not in ("hybrid", "attention", "att25", "att50"):
                continue
            value = metric.scores(score)
            delta = (value - baseline).values
            lo, hi = interval(value, baseline, repeats=2000)
            results.append([day, stress, name, len(delta), value.mean(), delta.mean(), lo, hi])
    table = pd.DataFrame(
        results, columns=["day", "stress", "model", "searches", "ndcg", "delta", "low", "high"]
    )
    print(table.to_string(index=False))
    table.to_csv(output / "results.csv", index=False)


def final_attention(cache):
    train, train_features = load_dataset(cache, TRAIN_DAYS)
    test, test_features = load_dataset(cache, TEST_DAYS)
    (scores,) = attention.predict(train, train_features, test, [test_features])
    np.save(cache / "attention-test.npy", scores)


def long_gap(cache, output):
    train, train_features = load_dataset(cache, [0])
    valid, valid_features = load_dataset(cache, [4])
    (base,) = hybrid_scores(train, train_features, [valid_features])
    (attention_scores,) = attention.predict(train, train_features, valid, [valid_features])
    metric = RankingMetric(valid)
    result = {}
    for w in (0, 0.25, 0.5, 1):
        result[w] = metric.scores(base + w * (attention_scores - base)).mean()
    print("0 -> 4", result)
    pd.Series(result, name="ndcg").to_csv(output / "long_gap.csv", index_label="attention_weight")


DEFAULT_HYBRID = Path("experiments/hybrid/final/submission.csv")


def submit(cache, output, hybrid_csv=DEFAULT_HYBRID):
    train, _, scores, _ = fold(cache, 2)
    adjust = text_model(train, scores)
    test, _ = load_dataset(cache, TEST_DAYS)
    aligned = align_scores(test[KEYS], hybrid_csv)
    attention_score = np.load(cache / "attention-test.npy")
    aligned["score"] = blend_r4(aligned.score, attention_score, adjust(test))
    write_submission(aligned, output)


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hybrid-csv",
        type=Path,
        default=DEFAULT_HYBRID,
        help="Hybrid test predictions to blend with the new attention scores",
    )
    args = parser.parse_args()
    if not args.hybrid_csv.is_file():
        parser.error(f"Hybrid predictions missing: {args.hybrid_csv}")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for part in ("train", "test"):
            prepare_days(cache, part)
        for day in (2, 3, 4):
            fit_fold(cache, day)
        evaluate(cache, args.output)
        long_gap(cache, args.output)
        final_attention(cache)
        submit(cache, args.output, args.hybrid_csv)


if __name__ == "__main__":
    main()
