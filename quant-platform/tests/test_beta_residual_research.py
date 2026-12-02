import unittest
import numpy as np
from research.beta_residual_research import trailing_beta,rank_target
from research.regularized_factor_research import purge_cutoff


class BetaResidualTest(unittest.TestCase):
    def test_beta_with_intercept_is_causal_and_pairwise(self):
        x=np.linspace(-.02,.03,180);r=np.column_stack([.001+2*x,-.002-.5*x]);r[10:20,0]=np.nan
        b=trailing_beta(r,x)
        np.testing.assert_allclose(b[140],[2,-.5],atol=1e-6)
        changed=r.copy();changed[141:]=999
        np.testing.assert_allclose(trailing_beta(changed,x)[:141],b[:141],equal_nan=True)
        self.assertTrue(np.isnan(b[50]).all())

    def test_heterogeneous_beta_changes_label_not_prediction_information(self):
        future=np.array([[.1,.08,.06],[np.nan,.02,.03]])
        beta=np.array([[2.,1.,0.],[1.,1.,1.]])
        valid=np.ones((2,3),bool)
        raw=rank_target(future,beta,valid,False);residual=rank_target(future,beta,valid,True)
        self.assertGreater(raw[0,0],raw[0,2]);self.assertLess(residual[0,0],residual[0,2])
        np.testing.assert_allclose(raw[1],residual[1],equal_nan=True)

    def test_training_label_exit_is_strictly_before_prediction(self):
        boundary=400;stop=purge_cutoff(boundary,20)
        self.assertLess((stop-1)+21,boundary)


if __name__=='__main__':unittest.main()
