import unittest
import numpy as np
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


def call(a,weights,topup=True):
    return simulate(*a,1,len(a[0]),1,2,0,1,1.,1e6,True,False,0.,weights,topup)


class Trend20Tests(unittest.TestCase):
    def test_topup_capacity_unfilled_position_later(self):
        a=list(fixture());a[4][:]=1e7
        w=np.full(len(a[0]),.95,dtype='float32')
        x=call(a,w,True);y=call(a,w,False)
        self.assertGreater((x[5][:,2]>0).sum(),(y[5][:,2]>0).sum())
        self.assertGreater(x[2][-1],y[2][-1])
        buys=x[5][x[5][:,2]>0]
        self.assertTrue((buys[:,3]%100==0).all())
        self.assertTrue((1e6+np.cumsum(x[5][:,5])>=0).all())

    def test_target_reduction_reduces_existing_holdings(self):
        a=fixture();w=np.full(len(a[0]),.95,dtype='float32');w[2:]=.2
        x=call(a,w)
        self.assertLess(x[2][2],.21)
        self.assertTrue((x[5][x[5][:,2]<0,8]>=1).all())

    def test_future_weight_does_not_affect_earlier_orders(self):
        a=fixture();w=np.full(len(a[0]),.95,dtype='float32');x=call(a,w)
        w[7:]=0.;y=call(a,w)
        np.testing.assert_allclose(x[0][:7],y[0][:7])
        np.testing.assert_allclose(x[5][x[5][:,0]<8],y[5][y[5][:,0]<8])

    def test_buy_signal_uses_previous_weight(self):
        a=fixture();w=np.zeros(len(a[0]),dtype='float32');w[1:]=.95
        x=call(a,w);buys=x[5][x[5][:,2]>0]
        self.assertTrue((buys[:,0]>1).all())


if __name__=='__main__':unittest.main()
