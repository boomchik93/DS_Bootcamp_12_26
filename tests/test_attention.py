import unittest

import torch

from avito_rank.models.attention import SetRanker


class TestSetRanker(unittest.TestCase):
    def test_padding_and_permutation(self):
        torch.manual_seed(1)
        net = SetRanker(5).eval()
        x = torch.randn(2, 4, 5)
        mask = torch.tensor([[False, False, True, True], [False] * 4])
        scores = net(x, mask)
        order = [2, 0, 3, 1]
        torch.testing.assert_close(net(x[:, order], mask[:, order]), scores[:, order])
        torch.testing.assert_close(net(x[:1, :2], mask[:1, :2]), scores[:1, :2])
        self.assertTrue((scores[mask] == -1000).all())
