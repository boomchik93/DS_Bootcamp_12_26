import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from avito_rank import lexical_scores, load, ndcg
from avito_rank.data import sort_candidates
from avito_rank.features.base import BASE, HIST, HOURS, TEXT, features
from avito_rank.metrics import interval


def fit_predict(train, valid, train_features, valid_features, kind, columns, trees=120):
    sizes = train.groupby("search_id", sort=False).size().to_numpy()
    assert sizes.sum() == len(train)
    if kind == "ranker":
        model = lgb.LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=13,
            n_estimators=trees,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            verbosity=-1,
            n_jobs=4,
            random_state=42,
        )
        model.fit(train_features[columns], train.target, group=sizes)
    else:
        ranked_targets = train[["search_id", "target"]].copy()
        ranked_targets = ranked_targets.sort_values(
            ["search_id", "target"], ascending=[True, False]
        )
        ranked_targets["rank"] = ranked_targets.groupby("search_id", sort=False).cumcount()
        ranked_targets["discounted_gain"] = np.where(
            ranked_targets["rank"] < 10,
            ranked_targets.target / np.log2(ranked_targets["rank"] + 2),
            0,
        )
        ideal = ranked_targets.groupby("search_id").discounted_gain.sum()
        ideal_gain = train.search_id.map(ideal).to_numpy()
        normalized_target = np.divide(
            train.target.to_numpy(),
            ideal_gain,
            out=np.zeros(len(train)),
            where=ideal_gain > 0,
        )
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=trees,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            verbosity=-1,
            n_jobs=4,
            random_state=42,
        )
        model.fit(train_features[columns], normalized_target)
    return model.predict(valid_features[columns]), model


def slice_scores(train, valid, scores):
    groups = valid.groupby("search_id")
    contact = groups.target.max().eq(3)
    history = groups.user_history_present.max().gt(0)
    new_items = ~valid.item_id.isin(set(train.item_id))
    new_item_searches = new_items.groupby(valid.search_id).all()
    result = {}
    for name, mask in [
        ("contact", contact),
        ("history", history),
        ("all_items_new", new_item_searches),
    ]:
        ids = mask[mask].index.intersection(scores.index)
        result[name] = {
            "searches": len(ids),
            "ndcg": float(scores.loc[ids].mean()) if len(ids) else None,
        }
    return result


def evaluate_config(train, valid, train_features, valid_features, config, baselines, day):
    block = config["block"]
    columns = (
        BASE
        + ([] if block == "base" else TEXT)
        + ([] if block in ["base", "text"] else HIST)
        + (HOURS if block == "hours" else [])
    )
    started = time.time()
    predictions, _ = fit_predict(
        train,
        valid,
        train_features,
        valid_features,
        config["kind"],
        columns,
        config["trees"],
    )
    scores = ndcg(valid, predictions)
    record = {
        "day": day,
        **config,
        "ndcg": float(scores.mean()),
        "searches": len(scores),
        "seconds": round(time.time() - started, 1),
        "comparisons": {
            k: {
                "ndcg": float(b.mean()),
                "delta": float((scores - b).mean()),
                "ci95": interval(scores, b),
            }
            for k, b in baselines.items()
        },
    }
    record["slices"] = slice_scores(train, valid, scores)
    return record


def run():
    output_dir = Path("outputs/baselines")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = sort_candidates(load("data/train.csv.gz"))
    print("loaded", len(data), flush=True)
    all_features = features(data)
    print("features", all_features.shape, flush=True)
    records = []
    frozen = []
    for day in [3, 4]:
        train_rows = data.day <= day - 2
        valid_rows = data.day == day
        train = data.loc[train_rows].reset_index(drop=True)
        valid = data.loc[valid_rows].reset_index(drop=True)
        train_features = all_features.loc[train_rows].reset_index(drop=True)
        valid_features = all_features.loc[valid_rows].reset_index(drop=True)
        baselines = {
            "pctr": ndcg(valid, valid.pctr),
            "word_coverage_pctr": ndcg(valid, lexical_scores(valid)),
        }
        if day == 3:
            configs = [
                {"kind": k, "block": b, "trees": 120}
                for b in ["base", "text", "history", "hours"]
                for k in ["ranker", "regression"]
            ]
        else:
            configs = json.loads((output_dir / "frozen.json").read_text())
        for config in configs:
            record = evaluate_config(
                train, valid, train_features, valid_features, config, baselines, day
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            (output_dir / "results.json").write_text(json.dumps(records, indent=2))
        if day == 3:
            frozen = [
                max(
                    (r for r in records if r["day"] == 3 and r["kind"] == k),
                    key=lambda x: x["ndcg"],
                )
                for k in ["ranker", "regression"]
            ]
            frozen = [{k: r[k] for k in ("kind", "block", "trees")} for r in frozen]
            (output_dir / "frozen.json").write_text(json.dumps(frozen, indent=2))
            print("FROZEN", frozen, flush=True)


if __name__ == "__main__":
    run()
