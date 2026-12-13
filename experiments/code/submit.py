import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank import load
from avito_rank.data import sort_candidates
from avito_rank.features.competition import prepare
from avito_rank.models.hybrid import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    recipe = json.loads(Path(args.recipe).read_text())
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test = sort_candidates(load(data_dir / "test.csv.gz"))
    print("test loaded", len(test), flush=True)
    if recipe.get("kind") != "hybrid":
        raise ValueError("only the saved hybrid recipe is supported")
    train = sort_candidates(load(data_dir / "train.csv.gz"))
    if set(train.day.unique()) != set(range(5)):
        raise ValueError("expected training days 0–4")
    train, train_features = prepare(train, active_only=True)
    train = train[["search_id", "target"]]
    print("hybrid training features", train_features.shape, flush=True)
    _, test_features = prepare(test)
    print("hybrid test features", test_features.shape, flush=True)
    score = predict(train, train_features, [test_features], recipe)[0]
    predictions = test[["search_id", "item_id"]].copy()
    predictions["score"] = score
    sample = pd.read_csv(
        data_dir / "sample_submission.csv", dtype={"search_id": str, "item_id": str}
    )
    keys = ["search_id", "item_id"]
    if len(sample) != 979632 or sample.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError("invalid count or duplicate keys")
    merged = sample[keys].merge(
        predictions,
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
        sort=False,
    )
    if len(merged) != 979632 or not merged["_merge"].eq("both").all():
        raise ValueError("missing or extra pair")
    merged = merged.drop(columns="_merge")
    if not np.isfinite(merged.score).all():
        raise ValueError("nonfinite score")
    merged.to_csv(output_dir / "submission.csv", index=False)
    print("validated", len(merged), "unique pairs; all scores finite", flush=True)


if __name__ == "__main__":
    main()
