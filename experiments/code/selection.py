import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank import lexical_scores, load
from avito_rank.data import sort_candidates
from avito_rank.features.base import BASE, HIST, TEXT
from avito_rank.features.history import thin_history
from avito_rank.features.text import build
from avito_rank.metrics import RankingMetric, interval
from avito_rank.models.boosting import fit_model

from .baselines import fit_predict

ORIGINAL = {"kind": "original", "text": "basic", "history": "full", "trees": 120}
CHECKPOINTS = (80, 160, 280, 450)
CANDIDATES = [
    ("regression", "rich", "full", True, 31),
    ("regression", "rich", "extended", True, 63),
    ("regression", "basic", "full", False, 31),
    ("raw", "rich", "full", True, 31),
    ("cross_entropy", "rich", "full", False, 31),
    ("cross_entropy", "rich", "extended", True, 63),
    ("cross_entropy", "rich", "robust", True, 31),
    ("cross_entropy", "rich", "none", True, 31),
    ("cross_entropy", "basic", "full", True, 31),
    ("ranker", "rich", "full", True, 31),
    ("ranker", "rich", "extended", True, 63),
]


def percentile(scores, groups):
    return pd.Series(scores).groupby(groups.to_numpy(), sort=False).rank(pct=True).to_numpy()


def ordinal_scores(scores, searches, pctr=None):
    """Encode a total order for rows in sort_candidates() order, with optional pctr tie-break."""
    groups, search_ids = pd.factorize(searches, sort=False)
    sizes = np.bincount(groups, minlength=len(search_ids))
    starts = np.cumsum(sizes) - sizes
    score_key = (-np.asarray(scores), groups)
    sort_keys = score_key if pctr is None else (-np.asarray(pctr), *score_key)
    order = np.lexsort(sort_keys)
    result = np.empty(len(order), dtype=np.int64)
    result[order] = starts[groups[order]] - np.arange(len(order))
    return result


def predict_recipe(train, valid, train_features, valid_features, recipe, stressed=None):
    if recipe["kind"] == "blend":
        parts = [
            predict_recipe(train, valid, train_features, valid_features, component, stressed)
            for component in recipe["components"]
        ]
        return [
            sum(
                weight * percentile(scores, valid["search_id"])
                for weight, scores in zip(recipe["weights"], variant)
            )
            for variant in zip(*parts)
        ]
    variants = [valid_features] if stressed is None else [valid_features, stressed]
    if recipe["kind"] == "original":
        cols = BASE + TEXT + HIST
        predictions, model = fit_predict(
            train, valid, train_features, valid_features, "regression", cols, 120
        )
        return [predictions] + [model.predict(variant[cols]) for variant in variants[1:]]
    model, cols = fit_model(train, train_features, recipe)
    return [model.predict(variant[cols]) for variant in variants]


def slices(valid, train, metric, scores, ndcg, reference):
    output = {
        "ndcg": float(ndcg.mean()),
        "searches": len(ndcg),
        "contact_hit_at_10": metric.contact_hit(scores),
    }
    by_search = valid.groupby("search_id")
    masks = {
        "contact": by_search["target"].max().eq(3),
        "has_history": by_search["user_history_present"].max().gt(0),
        "no_history": ~by_search["user_history_present"].max().gt(0),
        "all_items_new": (~valid["item_id"].isin(train["item_id"]))
        .groupby(valid["search_id"])
        .all(),
    }
    for name, mask in {"overall": pd.Series(True, index=ndcg.index), **masks}.items():
        ids = ndcg.index.intersection(mask[mask].index)
        lhs, rhs = ndcg.loc[ids], reference.loc[ids]
        output[name] = {
            "searches": len(ids),
            "ndcg": float(lhs.mean()),
            "delta_vs_original": float((lhs - rhs).mean()),
            "ci95_vs_original": interval(lhs, rhs),
        }
    return output


def split_data(data, frame_features, train_days, day):
    train_rows, valid_rows = data["day"].isin(train_days), data["day"].eq(day)
    return (
        data.loc[train_rows].reset_index(drop=True),
        data.loc[valid_rows].reset_index(drop=True),
        frame_features.loc[train_rows].reset_index(drop=True),
        frame_features.loc[valid_rows].reset_index(drop=True),
    )


def candidate_recipes():
    keys = ("kind", "text", "history", "active_only", "leaves")
    return [dict(zip(keys, variant), trees=max(CHECKPOINTS)) for variant in CANDIDATES]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run_trials(data, frame_features, recipes):
    trials = {}
    development = {}
    for train_days, day in (([0], 2), ([0, 1], 3)):
        train, valid, train_features, valid_features = split_data(
            data, frame_features, train_days, day
        )
        metric = RankingMetric(valid)
        stressed = thin_history(valid_features, valid["search_id"])
        original, original_stress = predict_recipe(
            train, valid, train_features, valid_features, ORIGINAL, stressed
        )
        original_scores = [
            metric.scores(prediction).mean() for prediction in (original, original_stress)
        ]
        print("development baseline", day, original_scores, flush=True)
        development[day] = (metric, valid["search_id"], original, original_scores)
        for index, recipe in enumerate(recipes):
            start = time.monotonic()
            model, columns = fit_model(train, train_features, recipe)
            for trees in CHECKPOINTS:
                prediction = model.predict(valid_features[columns], num_iteration=trees)
                stress_prediction = model.predict(stressed[columns], num_iteration=trees)
                normal = float(metric.scores(prediction).mean())
                stress = float(metric.scores(stress_prediction).mean())
                trials.setdefault((index, trees), {})[day] = (
                    normal,
                    stress,
                    prediction,
                )
            print(
                "candidate",
                day,
                index,
                recipe,
                "normal",
                [round(trials[index, trees][day][0], 6) for trees in CHECKPOINTS],
                "stress",
                [round(trials[index, trees][day][1], 6) for trees in CHECKPOINTS],
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )

    return trials, development


def select_families(recipes, trials):
    def main_quality(key):
        return np.mean([result[0] for result in trials[key].values()])

    best_by_family = {}
    for index, trees in sorted(trials, key=main_quality, reverse=True):
        best_by_family.setdefault(recipes[index]["kind"], (index, trees))

    single_recipes = {}
    for key in best_by_family.values():
        index, trees = key
        single_recipes[key] = {**recipes[index], "trees": trees}
    return single_recipes


def rank_finalists(single_recipes, trials, development):
    finalists = []
    for key, recipe in single_recipes.items():
        scores = {day: trials[key][day][0] for day in development}
        finalists.append((recipe, scores))

    top_keys = list(single_recipes)[:3]
    similarities = {
        ((index, trees), day): percentile(trials[index, trees][day][2], groups)
        for index, trees in top_keys
        for day, (_, groups, _, _) in development.items()
    }
    for left, right in combinations(top_keys, 2):
        blend_scores = {
            day: float(
                metric.scores((similarities[left, day] + similarities[right, day]) / 2).mean()
            )
            for day, (metric, _, _, _) in development.items()
        }
        finalists.append(
            (
                {
                    "kind": "blend",
                    "weights": [0.5, 0.5],
                    "components": [single_recipes[left], single_recipes[right]],
                },
                blend_scores,
            )
        )

    finalists.sort(key=lambda result: np.mean(list(result[1].values())), reverse=True)
    return finalists


def select_recipes(data, frame_features, out):
    recipes = candidate_recipes()
    trials, development = run_trials(data, frame_features, recipes)
    single_recipes = select_families(recipes, trials)
    finalists = rank_finalists(single_recipes, trials, development)
    trial_table = [
        {
            "id": index,
            "recipe": {**recipes[index], "trees": trees},
            "days": {
                day: {"ndcg": result[0], "stress_ndcg": result[1]} for day, result in days.items()
            },
        }
        for (index, trees), days in trials.items()
    ]

    write_json(
        out / "development.json",
        {
            "baselines": {
                day: {"ndcg": scores[0], "stress_ndcg": scores[1]}
                for day, (_, _, _, scores) in development.items()
            },
            "trials": trial_table,
            "finalists": [{"recipe": recipe, "days": scores} for recipe, scores in finalists],
        },
    )
    write_json(out / "frozen.json", finalists[0][0])
    print("frozen", finalists[0], flush=True)
    return finalists[0][0]


def validate(data, frame_features, recipe):
    results = []
    for train_days, day in (([0], 2), ([0, 1], 3), ([0, 1, 2], 4), ([0], 4)):
        train, valid, train_features, valid_features = split_data(
            data, frame_features, train_days, day
        )
        metric = RankingMetric(valid)
        stressed = thin_history(valid_features, valid["search_id"])
        original = predict_recipe(train, valid, train_features, valid_features, ORIGINAL, stressed)
        candidate = predict_recipe(train, valid, train_features, valid_features, recipe, stressed)
        row = {
            "train_days": train_days,
            "day": day,
            "pctr": float(metric.scores(valid["pctr"].to_numpy()).mean()),
            "lexical": float(metric.scores(lexical_scores(valid)).mean()),
        }
        for scenario, old_scores, new_scores in zip(
            ("observed", "thinned_history"), original, candidate
        ):
            old_ndcg, new_ndcg = metric.scores(old_scores), metric.scores(new_scores)
            row[scenario] = {
                "original": slices(valid, train, metric, old_scores, old_ndcg, old_ndcg),
                "candidate": slices(valid, train, metric, new_scores, new_ndcg, old_ndcg),
            }
        print(
            "validation",
            train_days,
            day,
            row["observed"]["candidate"]["overall"],
            "stress",
            row["thinned_history"]["candidate"]["overall"],
            flush=True,
        )
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "frozen.json").exists():
        parser.error("output already has a frozen recipe; choose a fresh directory")
    data = sort_candidates(load(args.data_dir / "train.csv.gz"))
    print("loaded", len(data), flush=True)
    features_ = build(data)
    print("features", features_.shape, flush=True)
    recipe = select_recipes(data, features_, args.output_dir)
    results = validate(data, features_, recipe)
    write_json(args.output_dir / "results.json", results)
    late = [row for row in results if row["day"] == 4]
    promote = all(row["observed"]["candidate"]["overall"]["delta_vs_original"] > 0 for row in late)
    selection = (
        {"kind": "improved", "model": recipe}
        if promote
        else {"kind": "regression", "block": "history", "trees": 120, "seed": 42}
    )
    write_json(args.output_dir / "selected.json", selection)
    print("selected", selection, flush=True)


if __name__ == "__main__":
    main()
