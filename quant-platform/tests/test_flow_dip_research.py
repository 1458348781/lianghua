import unittest
import numpy as np
import pandas as pd
from research.flow_features_research import flow_features
from research.dip_execution_research import day_quotes,continuous_clock_mask,CLOCK
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


class FlowDipTests(unittest.TestCase):
    def test_market_order_clock_excludes_break_boundary_and_closing_auction(self):
        clock=np.array([CLOCK.index(x) for x in ['09:30:00','11:29:00','11:30:00','13:00:00','14:56:00','14:57:00','15:00:00']])
        np.testing.assert_array_equal(continuous_clock_mask(clock),[True,True,False,True,True,False,False])

    def test_flow_features_do_not_use_future_bars(self):
        rng=np.random.default_rng(42);close=np.exp(np.cumsum(rng.normal(0,.01,(60,2)),axis=0))*10;op=close*.998;hi=close*1.02;lo=close*.98;amount=rng.uniform(1e7,1e8,(60,2))
        first=flow_features(op,hi,lo,close,amount)
        close[40:]*=2;amount[40:]*=3;second=flow_features(op,hi,lo,close,amount)
        for name in first:np.testing.assert_allclose(first[name].to_numpy()[:40],second[name].to_numpy()[:40],equal_nan=True)

    def frame(self):
        return pd.DataFrame({'code':['000001.SZ']*4,'trade_time':['2020-01-02 '+x for x in ['09:30:00','09:31:00','09:32:00','15:00:00']],
          'open':[10.,10.,10.2,10.1],'low':[10.,9.8,10.1,9.5],'vol':[10000.,20000.,30000.,40000.]})

    def test_dip_fills_next_bar_open_never_trigger_or_low_price(self):
        x,t,_,_=day_quotes(self.frame(),['000001.SZ'],np.array([10.]),np.array([10.]))
        self.assertAlmostEqual(x[1,0],10.2,places=5);self.assertEqual(t[1,0],2)
        frame=self.frame();frame.loc[1,'low']=10.;x,t,_,_=day_quotes(frame,['000001.SZ'],np.array([10.]),np.array([10.]))
        self.assertTrue(np.isnan(x[1,0]));self.assertEqual(t[1,0],-1)

    def test_opening_mismatch_cannot_create_a_dip_fill(self):
        x,_,_,info=day_quotes(self.frame(),['000001.SZ'],np.array([10.]),np.array([11.]))
        self.assertTrue(np.isnan(x).all());self.assertEqual(info['opening_mismatches'],1)

    def test_entry_price_and_historical_minute_cap_do_not_change_exit_price(self):
        a=list(fixture());a[6][2:,0]=32767;a[7][2:,0]=1
        prices=np.full_like(a[0],9.8);caps=np.full_like(a[0],200.)
        z=simulate(*a,1,len(a[0]),1,2,0,4,1.,1e6,True,False,0.,None,False,None,0.,0.,.2,False,None,None,None,0,0,None,(prices,prices,caps))
        buys=z[5][z[5][:,2]>0];sells=z[5][z[5][:,2]<0]
        self.assertTrue((buys[:,3]<=200).all());self.assertAlmostEqual(buys[0,4],9.8*1.001,places=5)
        self.assertAlmostEqual(sells[0,4],9.99,places=5);self.assertGreaterEqual(sells[0,8],1)


if __name__=='__main__':unittest.main()
