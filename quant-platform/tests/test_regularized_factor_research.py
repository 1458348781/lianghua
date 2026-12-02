import unittest
import numpy as np
from research.regularized_factor_research import fit_covariances,purge_cutoff,ALPHA


class RegularizedFactorTests(unittest.TestCase):
    def test_purge_excludes_all_boundary_crossing_labels(self):
        boundary=200;cutoff=purge_cutoff(boundary,20)
        self.assertEqual(cutoff,179)
        self.assertTrue(all(t+21<boundary for t in range(cutoff)))
        self.assertGreaterEqual(cutoff+21,boundary)

    def test_future_covariance_does_not_change_purged_fit(self):
        rng=np.random.default_rng(10)
        xx=np.repeat(np.eye(3)[None,:,:],250,axis=0);xy=rng.normal(size=(250,3))
        cutoff=purge_cutoff(200);first,_=fit_covariances(xx[:cutoff],xy[:cutoff])
        xx[cutoff:]*=100;xy[cutoff:]+=10000
        second,_=fit_covariances(xx[:cutoff],xy[:cutoff])
        np.testing.assert_array_equal(first,second)

    def test_fixed_ridge_shrinks_and_logs_effective_df(self):
        xx=np.repeat(np.eye(2)[None,:,:],10,axis=0);xy=np.tile([1.,0.],(10,1))
        beta,df=fit_covariances(xx,xy)
        np.testing.assert_allclose(beta,[1/(1+ALPHA),0])
        self.assertAlmostEqual(df,2/(1+ALPHA));self.assertLess(df,2)


if __name__=='__main__':unittest.main()
