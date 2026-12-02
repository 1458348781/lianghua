import unittest
import numpy as np

from research.factor_momentum_20261124 import build_ranks, spreads


class FactorMomentumDates(unittest.TestCase):
    def test_day_d_cannot_use_the_rank_observed_at_either_endpoint(self):
        # Reverse ranks on d-1 and d. The gain on stock 4 still belongs to the top leg.
        features = np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [4, 3, 2, 1, 0]])[..., None]
        prices = np.full((3, 5), 10.); prices[-1, 4] = 11.
        valid = np.ones(prices.shape, dtype=bool)
        self.assertAlmostEqual(spreads(features, valid, prices)[2, 0], .1)

    def test_full_year_matures_inclusive_and_later_spreads_do_not_change_prior_orders(self):
        features = np.tile(np.arange(5.), (255, 1))[..., None]
        valid = np.ones(features.shape[:2], dtype=bool)
        returns = np.ones((255, 1)); returns[252:] = -500.
        _, ranks, orders = build_ranks(features, valid, returns)
        self.assertTrue((orders[250] == -1).all())
        self.assertEqual(orders[251, 0], 4)
        self.assertEqual(orders[252, 0], 0)
        _, prefix, _ = build_ranks(features[:252], valid[:252], returns[:252]); np.testing.assert_array_equal(prefix, ranks[:252])
