import unittest
import numpy as np
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


def call(a):
    return simulate(*a,1,len(a[0]),1,10,0,2,1.,1e6,True,False,0.,None,True,None,0.,6.,.16,True)


class DrawdownBudgetTests(unittest.TestCase):
    def test_reduction_is_daily_not_only_rebalance(self):
        a=list(fixture());a[1][1:,0]=9.7;a[0][2:,0]=9.7;a[2][2:,0]=9.7
        z=call(a);sells=z[5][z[5][:,2]<0]
        self.assertTrue((sells[:,0]==2).any())
        self.assertLess(z[2][1],.9)
        self.assertTrue((sells[:,8]>=1).all())

    def test_gap_can_breach_floor_not_artificially_clipped(self):
        a=list(fixture());a[0][2:,0]=5.;a[2][2:,0]=5.;a[1][2:,0]=5.
        z=call(a)
        self.assertLess(z[1][1],.84e6)
        self.assertGreater(z[4][3],0)
        self.assertTrue((z[2]<=1+1e-8).all())

    def test_future_prices_do_not_affect_earlier_risk_budget(self):
        a=list(fixture());x=call(a);a[1][7:]*=3;y=call(a)
        np.testing.assert_allclose(x[0][:6],y[0][:6])
        np.testing.assert_allclose(x[5][x[5][:,0]<7],y[5][y[5][:,0]<7])


if __name__=='__main__':unittest.main()
