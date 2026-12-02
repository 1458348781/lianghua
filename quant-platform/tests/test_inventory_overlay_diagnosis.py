import unittest
import numpy as np
import pandas as pd
from research.inventory_overlay_diagnosis import geometry
from research.dip_execution_research import CLOCK


class InventoryOverlayTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'code':['000001.SZ']*7,'trade_time':['2020-01-02 '+t for t in ['09:30:00','09:31:00','09:32:00','09:33:00','09:34:00','09:35:00','15:00:00']],
          'open':[10.,10.05,10.25,10.20,10.13,10.15,10.4],'high':[10.1,10.3,10.3,10.25,10.2,10.3,10.5],
          'low':[9.98,10.02,10.24,10.1,10.1,10.1,10.3],'vol':[10000.]*7})

    def test_sell_and_buy_are_nextbar_quotes_not_extreme_prices(self):
        p,t,_,_=geometry(self.frame(),['000001.SZ'],np.array([10.]),np.array([10.]))
        self.assertAlmostEqual(p[0,0],10.25,places=5);self.assertAlmostEqual(p[1,0],10.13,places=5)
        self.assertEqual(t[0,0],CLOCK.index('09:32:00'));self.assertEqual(t[1,0],CLOCK.index('09:34:00'))
        self.assertLess(t[0,0],t[1,0])

    def test_future_prices_do_not_change_completed_cycle(self):
        f=self.frame();p,t,_,_=geometry(f,['000001.SZ'],np.array([10.]),np.array([10.]))
        f.loc[5:,'open']*=2;f.loc[5:,'high']*=3;f.loc[5:,'low']*=.5
        q,u,_,_=geometry(f,['000001.SZ'],np.array([10.]),np.array([10.]))
        np.testing.assert_array_equal(p,q);np.testing.assert_array_equal(t,u)

    def test_no_repurchase_is_preserved_not_fabricated_at_close(self):
        f=self.frame();f.loc[3:,'low']=10.24;p,t,_,_=geometry(f,['000001.SZ'],np.array([10.]),np.array([10.]))
        self.assertTrue(np.isfinite(p[0,0]));self.assertTrue(np.isnan(p[1,0]));self.assertEqual(t[1,0],-1)


if __name__=='__main__':unittest.main()
