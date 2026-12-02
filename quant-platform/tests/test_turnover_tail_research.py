import unittest
import numpy as np
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


def call(a,atr):
    return simulate(*a,1,len(a[0]),1,2,0,2,1.,1e6,True,False,0.,None,False,atr,3.)


class TurnoverTailTests(unittest.TestCase):
    def test_stock_cooldown_survives_exit_and_default_reproduces_old_path(self):
        a=list(fixture(days=25));a[1][1,0]=11.;a[1][2:,0]=9.4
        atr=np.full_like(a[0],.5)
        old=call(a,atr)
        def run(days):
            return simulate(*a,1,len(a[0]),1,2,0,2,1.,1e6,True,False,0.,None,False,atr,3.,0.,.2,False,None,None,None,0,days)
        np.testing.assert_array_equal(old[0],run(0)[0])
        delayed=run(10)[5];buys=delayed[(delayed[:,2]>0)&(delayed[:,1]==0)]
        self.assertEqual(buys[0,0],1);self.assertEqual(buys[1,0],13)
        self.assertTrue((delayed[delayed[:,2]<0,8]>=1).all())

    def test_atr_exit_uses_previous_closing_signal_no_same_day_reentry(self):
        a=list(fixture());a[1][1,0]=11.;a[1][2,0]=9.4
        atr=np.full_like(a[0],.5);z=call(a,atr);tr=z[5]
        sell=tr[(tr[:,2]<0)&(tr[:,1]==0)]
        self.assertEqual(sell[0,0],3)
        self.assertFalse(((tr[:,0]==3)&(tr[:,1]==0)&(tr[:,2]>0)).any())
        self.assertGreaterEqual(sell[0,8],1)

    def test_open_is_not_mistaken_for_closing_watermark(self):
        a=list(fixture());a[1][:,0]=9.5;atr=np.full_like(a[0],.1)
        tr=call(a,atr)[5]
        self.assertFalse(((tr[:,0]==2)&(tr[:,2]<0)).any())

    def test_future_ATR_and_close_cannot_change_previous_orders(self):
        a=list(fixture());atr=np.full_like(a[0],.5);x=call(a,atr)
        a[1][7:]*=2;atr[7:]*=10;y=call(a,atr)
        np.testing.assert_allclose(x[0][:6],y[0][:6])
        np.testing.assert_allclose(x[5][x[5][:,0]<7],y[5][y[5][:,0]<7])


if __name__=='__main__':unittest.main()
