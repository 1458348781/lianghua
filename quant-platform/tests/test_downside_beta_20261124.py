import unittest

import numpy as np

from research.downside_beta_20261124 import downside_order


class DownsideOrderTest(unittest.TestCase):
    def test_down_days_only_and_missing_estimates_fall_back_to_rank(self):
        market = np.linspace(-.1, .1, 180)
        changes = np.column_stack([market*.5, market*3, market, market])
        changes[market>0,0] = 100.
        changes[:40,2:] = np.nan
        order, beta = downside_order(changes, market, np.array([3,2,4,1]))
        np.testing.assert_allclose(beta[:2], [.5,3.])
        self.assertTrue(np.isnan(beta[2:]).all())
        np.testing.assert_array_equal(order,[0,1,3,2])

    def test_ties_follow_original_rank(self):
        market = np.linspace(-.1, -.001, 60)
        order, beta = downside_order(np.column_stack([market,market]), market, np.array([22,2]))
        np.testing.assert_array_equal(order,[1,0])
        np.testing.assert_allclose(beta,[1.,1.])
