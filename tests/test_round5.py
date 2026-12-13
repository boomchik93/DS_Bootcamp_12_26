import unittest

import torch

from experiments.code.ranking_losses import approx, lambdaloss


class TestRankingLoss(unittest.TestCase):
    def test_padding_and_gradients(self):
        for loss in (lambdaloss, approx):
            z = torch.tensor([[0.2, 0.7, -1000.0]], requires_grad=True)
            gain = torch.tensor([[1.0, 0.0, 0.0]])
            mask = torch.tensor([[False, False, True]])
            value = loss(z, gain, mask, 0.0)
            short = loss(z[:, :2], gain[:, :2], mask[:, :2], 0.0)
            torch.testing.assert_close(value, short)
            value.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertLess(z.grad[0, 0].item(), 0.0)
            self.assertGreater(z.grad[0, 1].item(), 0.0)
            self.assertEqual(z.grad[0, 2].item(), 0.0)
