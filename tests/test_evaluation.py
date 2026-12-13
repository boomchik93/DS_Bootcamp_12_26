import unittest

import numpy as np
import pandas as pd

from avito_rank import coverage, ndcg, split


class Evaluation(unittest.TestCase):
    def test_tie(self):
        x = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["2", "10"], "target": [3, 1]})
        self.assertAlmostEqual(ndcg(x, [0, 0]).iloc[0], (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3)))

    def test_cutoff_and_mean(self):
        x = pd.DataFrame(
            {
                "search_id": ["a"] * 11 + ["b"] + ["c"],
                "item_id": [str(i).zfill(2) for i in range(11)] + ["a", "a"],
                "target": [0] * 10 + [1, 3, 0],
            }
        )
        v = ndcg(x, list(range(11, 0, -1)) + [0, 0])
        self.assertEqual(len(v), 2)
        self.assertEqual(v.mean(), 0.5)

    def test_splits(self):
        x = pd.DataFrame({"day": [3, 0, 4, 1, 2, 3], "search_id": ["a", "b", "c", "d", "e", "a"]})
        tr, v = split(x, 3)
        self.assertEqual(set(tr.day), {0, 1})
        self.assertEqual(len(v), 2)

    def test_words(self):
        self.assertEqual(coverage("Ёлка [скрыто] елка", "елка дом"), 1)
        self.assertEqual(coverage("", "дом"), 0)


if __name__ == "__main__":
    unittest.main()
