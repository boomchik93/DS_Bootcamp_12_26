"""Build R5 from R4 predictions and two additional scores."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from avito_rank.data import KEYS, TEST_DAYS
from avito_rank.ensemble import blend_r5
from avito_rank.models.char_model import train_char_model
from avito_rank.predict import get_predictions
from avito_rank.submission import align_scores, write_submission
from avito_rank.train import predict_day_two, prepare_days

DEFAULT_R4 = Path("experiments/round4/submission.csv")


def submit(cache: Path, output: Path, r4_csv: Path = DEFAULT_R4) -> None:
    keys = pd.concat(
        [pd.read_pickle(cache / f"d{day}.pkl")[KEYS] for day in TEST_DAYS]
    ).sort_values(KEYS)
    predictions = align_scores(keys, r4_csv)
    predictions["score"] = blend_r5(
        predictions.score, np.load(cache / "control-test.npy"), np.load(cache / "char-test-42.npy")
    )
    write_submission(predictions, output)


def rebuild(cache: Path, output: Path, r4_csv: Path) -> None:
    prepare_days(cache, "train")
    predict_day_two(cache).to_pickle(cache / "d2.pkl")
    train_char_model(cache, early=True, seed=42, validation_days=())
    prepare_days(cache, "test")
    get_predictions(cache, char_seeds=(42,))
    submit(cache, output, r4_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--r4-csv", type=Path, default=DEFAULT_R4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict", action="store_true")
    mode.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        if args.cache is not None or args.output is None:
            parser.error("--rebuild requires --output and creates its own cache")
        if args.output.exists():
            parser.error("--rebuild requires a new output directory")
        if not args.r4_csv.is_file():
            parser.error(f"R4 predictions missing: {args.r4_csv}")
        with TemporaryDirectory() as tmp:
            rebuild(Path(tmp), args.output, args.r4_csv)
    elif args.cache is None:
        parser.error("provide a cache directory or use --rebuild")
    elif args.predict:
        get_predictions(args.cache)
    else:
        submit(args.cache, args.output or Path("outputs/r5"), args.r4_csv)


if __name__ == "__main__":
    main()
