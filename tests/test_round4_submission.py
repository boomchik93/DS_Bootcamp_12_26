"""Check the replay path without fitting the full ensemble."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.code import round4


class TestReplaySubmission(unittest.TestCase):
    def test_blend_custom_csv_by_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            data = pd.DataFrame({"search_id": ["s", "s"], "item_id": ["a", "b"]})
            custom = work / "custom.csv"
            data.assign(score=[0.2, 0.6]).iloc[::-1].to_csv(custom, index=False)
            np.save(work / "attention-test.npy", np.array([0.6, 0.4]))
            with (
                patch.object(round4, "fold", return_value=(None,) * 4),
                patch.object(round4, "load_dataset", return_value=(data, None)),
                patch.object(round4, "text_model", return_value=lambda _: np.array([0.4, -0.4])),
                patch("subprocess.run") as pack,
            ):
                round4.submit(work, work, custom)
                pack.assert_called_once()
            output = pd.read_csv(work / "submission.csv")
            self.assertTrue(output[round4.KEYS].equals(data))
            np.testing.assert_allclose(output.score, [0.5, 0.4])
