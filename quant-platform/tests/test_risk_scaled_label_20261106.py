import unittest
import numpy as np
from research.risk_scaled_label_20261106 import FEE_FACTOR,costed_scaled_return,scaled_rank_target
from research.regularized_factor_research import purge_cutoff


class RiskScaledLabelTest(unittest.TestCase):
    def test_fee_equation_and_risk_order_are_fixed(self):
        self.assertEqual(FEE_FACTOR,(1-.001)*(1-.0003-.001)/((1+.001)*(1+.0003)))
        z=costed_scaled_return([.10,.10],[.01,.04]);self.assertGreater(z[0],z[1])
        target=scaled_rank_target(np.array([[.10,.10]]),np.array([[.01,.04]]),np.ones((1,2),bool));self.assertGreater(target[0,0],target[0,1])

    def test_later_risk_values_cannot_change_earlier_training_labels(self):
        future=np.array([[.01,.03],[.02,.04],[.05,.07],[.04,.08]])
        risk=np.full_like(future,.02);eligible=np.ones(future.shape,bool);a=scaled_rank_target(future,risk,eligible);risk[2:]=[[1e6,1e-6],[1e-9,1e9]];b=scaled_rank_target(future,risk,eligible)
        np.testing.assert_array_equal(a[:2],b[:2]);self.assertLess((purge_cutoff(400,60)-1)+61,400)

    def test_invalid_risk_is_not_replaced_by_tuned_floor(self):
        values=costed_scaled_return([.1,.1,.1],[0.,-1.,np.nan]);self.assertTrue(np.isnan(values).all())
        with self.assertRaises(ValueError):scaled_rank_target(np.array([[.1,.1]]),np.array([[0.,.02]]),np.ones((1,2),bool))


if __name__=='__main__':unittest.main()
