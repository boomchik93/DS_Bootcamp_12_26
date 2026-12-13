import unittest

import numpy as np
import pandas as pd

from avito_rank.features.competition import intent_features, prior_impressions


class HybridFeatures(unittest.TestCase):
    def test_prior_counts_ignore_future_and_unordered_impressions(self):
        frame = pd.DataFrame(
            {
                "search_id": list("abcdef"),
                "day": [2, 2, 2, 2, 1, 2],
                "item_id": ["ad"] * 6,
                "location_id": [17] * 6,
                "query": ["телефон"] * 6,
                "user_views_7d": [10, 10, 10, 10, 10, 20],
                "item_age_days": [2.5, 2, 2.5, 3, 1, 1],
                "target": [1, 0, 3, 0, 0, 0],
            }
        )
        actual = prior_impressions(frame)
        self.assertEqual(actual.prior_count.tolist(), [1, 0, 1, 3, 0, 0])
        self.assertEqual(actual.prior_minutes.iloc[0], 720)
        earlier = frame.iloc[:3].drop(columns="target")
        pd.testing.assert_frame_equal(actual.iloc[:3], prior_impressions(earlier))

    def test_text_neighbors_are_local_to_one_search(self):
        frame = pd.DataFrame(
            {
                "search_id": ["a", "a", "b"],
                "query": ["rtx 3060", "rtx 3060", ""],
                "title": ["RTX3060", "RTX 4060", ""],
                "price": [10000, 20000, 0],
                "item_age_days": [1, 2, 3],
                "pctr": [0.3, 0.2, 0.1],
            }
        )
        actual = intent_features(frame)
        self.assertTrue(np.isfinite(actual.to_numpy()).all())
        self.assertEqual(actual.number_recall.tolist(), [1, 0, 0])
        self.assertEqual(actual.best_neighbor.iloc[2], 0)
        pd.testing.assert_frame_equal(actual.iloc[:2], intent_features(frame.iloc[:2]))


if __name__ == "__main__":
    unittest.main()
