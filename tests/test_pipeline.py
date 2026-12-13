import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from avito_rank.data import KEYS, TEST_DAYS, load_dataset
from avito_rank.metrics import RankingMetric, ndcg
from avito_rank.submission import align_scores
from experiments.code.scenarios import STRESS
from solution.build import submit


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_features_follow_sorted_rows(self):
        for day, search in enumerate(["b", "a"]):
            pd.DataFrame({"search_id": [search], "item_id": ["1"]}).to_pickle(
                self.root / f"d{day}.pkl"
            )
            pd.DataFrame({"feature": [day]}).to_pickle(self.root / f"f{day}.pkl")
        data, features = load_dataset(self.root, iter([0, 1]))
        self.assertEqual(data.search_id.tolist(), ["a", "b"])
        self.assertEqual(features.feature.tolist(), [1, 0])

    def test_missing_reference_key(self):
        keys = pd.DataFrame({"search_id": ["a"], "item_id": ["01"]})
        path = self.root / "wrong.csv"
        keys.assign(item_id="02", score=0.5).to_csv(path, index=False)
        with self.assertRaises(ValueError):
            align_scores(keys, path)

    def test_r5_blend_matches_keys_and_preserves_original(self):
        rows = []
        for day in TEST_DAYS:
            row = pd.DataFrame({"search_id": [f"{day:02d}"], "item_id": ["01"]})
            row.to_pickle(self.root / f"d{day}.pkl")
            rows.append(row)
        keys = pd.concat(rows, ignore_index=True)
        reference = self.root / "r4.csv"
        scores = np.arange(len(keys), dtype=float)
        keys.assign(score=scores).iloc[::-1].to_csv(reference, index=False)
        np.save(self.root / "control-test.npy", scores + 1)
        np.save(self.root / "char-test-42.npy", scores - 1)
        output = self.root / "result"
        with patch("subprocess.run") as pack:
            submit(self.root, output, reference)
            pack.assert_called_once()
            with self.assertRaises(FileExistsError):
                submit(self.root, output, reference)
        actual = pd.read_csv(output / "submission.csv", dtype=dict.fromkeys(KEYS, str))
        pd.testing.assert_frame_equal(actual[KEYS], keys)
        np.testing.assert_allclose(
            actual.score, 0.8 * scores + 0.2 * (scores + 1) + 0.5 * (scores - 1)
        )

    def test_fast_metric_matches_reference(self):
        rows = pd.DataFrame(
            {
                "search_id": ["a", "a", "b", "b", "c"],
                "item_id": ["10", "2", "1", "2", "1"],
                "target": [1, 3, 1, 0, 0],
            }
        )
        scores = np.array([0.5, 0.5, 0.1, 0.4, 0.2])
        pd.testing.assert_series_equal(
            RankingMetric(rows).scores(scores), ndcg(rows, scores), check_names=False
        )

    def test_stress_uses_day_four_labels(self):
        self.assertEqual((STRESS.day, STRESS.column, STRESS.key), (4, "stress", 5))
