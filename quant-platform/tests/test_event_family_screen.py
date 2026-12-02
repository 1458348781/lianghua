import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.event_family_screen import daily_stats,net_return,ipo_opening_proxy,missing_trading_days


class EventFamilyScreenTests(unittest.TestCase):
    def test_daily_mean_t_is_invariant_to_single_day_trade_replication(self):
        f=pd.DataFrame({'entry_date':['2016-01-04','2016-01-05','2016-01-06','2016-01-07'],
                        'net_return':[.02,-.01,.01,.03]})
        a=daily_stats(f);b=daily_stats(f.loc[f.index.repeat([100,1,1,1])])
        self.assertAlmostEqual(a['t_cluster'],b['t_cluster'])
        self.assertAlmostEqual(a['daily_mean'],b['daily_mean'])
        self.assertNotAlmostEqual(a['mean'],b['mean'])
        self.assertEqual(b['G'],4)

    def test_factor_adjustment_does_not_invent_loss_from_split(self):
        self.assertAlmostEqual(net_return(10,1,5,2),net_return(10,1,10,1))
        self.assertAlmostEqual(net_return(10,1,10,1),-.0035943262975151047)

    def test_resume_requires_five_missing_calendar_sessions_not_four(self):
        np.testing.assert_array_equal(missing_trading_days([0,1,6,12]),[0,0,4,5])

    def test_ipo_proxy_uses_high_below_upper_not_low_below_upper(self):
        days=np.array(['2016-01-04','2016-01-05','2016-01-06'])
        flags=ipo_opening_proxy('002700.SZ',days,np.array([14.4,15.84,17.0]),
                               np.array([14.4,15.84,16.0]),np.array([10.,14.4,15.84]))
        np.testing.assert_array_equal(flags,[False,False,True])

    def test_no_limit_listing_prefix_is_not_invented_as_limit_chain(self):
        days=np.array(['2019-07-22','2019-07-23'])
        flags=ipo_opening_proxy('688001.SH',days,np.array([30.,33.]),np.array([30.,33.]),np.array([10.,30.]))
        self.assertFalse(flags.any())
