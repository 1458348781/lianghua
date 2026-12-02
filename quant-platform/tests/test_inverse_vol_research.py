import unittest
import numpy as np
from research.inverse_vol_research import capped_inverse_vol
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


class InverseVolTests(unittest.TestCase):
    def test_waterfill_caps_concentration_and_rescales_rest(self):
        w=capped_inverse_vol(np.array([.001,.02,.03,.04,.05]),.4)
        self.assertAlmostEqual(w.sum(),1.);self.assertAlmostEqual(w[0],.4)
        self.assertTrue((w<=.4).all());self.assertGreater(w[1],w[2]);self.assertGreater(w[2],w[3])

    def test_position_budgets_are_prior_only_and_never_borrow(self):
        a=list(fixture());allocation=np.tile([.8,.2],(len(a[0]),1))
        def call(x):
            return simulate(*a,1,len(a[0]),2,2,0,4,1.,1e6,True,False,0.,None,True,None,0.,0.,.2,False,None,None,None,0,0,x)
        z=call(allocation);buy=z[5][(z[5][:,0]==1)&(z[5][:,2]>0)]
        self.assertGreater(buy[0,3],3.9*buy[1,3]);self.assertGreaterEqual((1e6+z[5][:,5].cumsum()).min(),0.)
        allocation[7:]=[.1,.9];changed=call(allocation)
        np.testing.assert_array_equal(z[5][z[5][:,0]<7],changed[5][changed[5][:,0]<7])
        equal=call(np.full_like(allocation,.5));old=call(None)
        np.testing.assert_array_equal(equal[0],old[0])


if __name__=='__main__':unittest.main()
