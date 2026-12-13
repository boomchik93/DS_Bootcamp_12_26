import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS


def align_scores(keys: pd.DataFrame, source: Path) -> pd.DataFrame:
    reference = pd.read_csv(source, dtype=dict.fromkeys(KEYS, str), float_precision="round_trip")
    aligned = keys.merge(reference, on=KEYS, validate="one_to_one", how="left")
    if (
        len(reference) != len(keys)
        or not keys.reset_index(drop=True).equals(aligned[KEYS])
        or not np.isfinite(aligned.score).all()
    ):
        raise ValueError(f"Missing, extra or invalid scores in {source}")
    return aligned


def write_submission(predictions: pd.DataFrame, output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    csv = output / "submission.csv"
    package = output / "submission-top10.txt"
    if csv.exists() or package.exists():
        raise FileExistsError(f"Submission already exists in {output}")
    if not np.isfinite(predictions.score).all():
        raise ValueError("Nonfinite submission scores")
    predictions.to_csv(csv, index=False)
    subprocess.run(
        [
            sys.executable,
            "data/pack_submission.py",
            str(csv),
            "--candidates",
            "data/test.csv.gz",
            "--output",
            str(package),
        ],
        check=True,
    )
