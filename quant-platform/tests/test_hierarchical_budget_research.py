import unittest
import numpy as np
from research.hierarchical_budget_research import hrp_weights


class HierarchicalBudgetTest(unittest.TestCase):
    def test_correlated_pair_shares_risk_with_independent_stock(self):
        w=hrp_weights(np.array([[1.,.99,0],[.99,1.,0],[0,0,1.]]))
        self.assertAlmostEqual(w.sum(),1.);self.assertGreater(w[2],max(w[0],w[1]))

    def test_single_asset_and_cap(self):
        np.testing.assert_array_equal(hrp_weights(np.array([[.01]])),[1.])
        w=hrp_weights(np.diag([1e-5,1.,1.,1.,1.]))
        self.assertLessEqual(w.max(),.4+1e-10);self.assertAlmostEqual(w.sum(),1.)


if __name__=='__main__':unittest.main()
