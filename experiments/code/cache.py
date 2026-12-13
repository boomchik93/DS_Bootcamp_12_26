import sys
from pathlib import Path

import numpy as np

from avito_rank.ensemble import blend_r4
from avito_rank.train import fit_fold, prepare_days

from .round4 import fold, text_model
from .scenarios import STRESS


def train_cache(cache):
    cache.mkdir(parents=True, exist_ok=True)
    prepare_days(cache, "train")
    for day in (2, 3, 4):
        fit_fold(cache, day)
        rows, _, base, att = fold(cache, day)
        if day == 2:
            text = text_model(rows, base)
        rows["att"] = att
        rows["base"] = base
        rows["text"] = text(rows)
        rows["score"] = blend_r4(base, att, rows.text)
        if day == 4:
            _, stress, stress_base, stress_attention = fold(cache, day, True)
            rows["stress"] = blend_r4(stress_base, stress_attention, rows.text)
            stress.to_pickle(cache / f"f{STRESS.key}.pkl")
            np.save(cache / f"orig-{STRESS.key}.npy", stress_attention)
        rows.to_pickle(cache / f"d{day}.pkl")


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    if "--test" in sys.argv:
        prepare_days(cache, "test")
    else:
        train_cache(cache)
