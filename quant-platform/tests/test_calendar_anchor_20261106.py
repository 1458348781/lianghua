import unittest
import numpy as np
from research.calendar_anchor_20261106 import execution_month_first,monthly_routing
from research.target_return_research import simulate
from tests.test_target_return_research import fixture


class CalendarAnchorTest(unittest.TestCase):
    def test_unscheduled_bad_rank_holding_waits_until_monthfirst(self):
        dates=np.array(['2020-01-30','2020-01-31','2020-02-03','2020-02-04','2020-02-05','2020-03-02','2020-03-03'])
        a=list(fixture(days=len(dates)));a[6][2:,0]=50;a[6][2:,1]=1;a[7][2:]=np.array([1,0])
        ranks,orders,scheduled,_=monthly_routing(a[6],a[7],dates,'2020-01-29');a[6]=ranks;a[7]=orders
        z=simulate(*a,1,len(dates),1,1,0,4,1.,1e6,True,False,rebalance_topup=False)
        buys=z[5][z[5][:,2]>0];sells=z[5][z[5][:,2]<0]
        self.assertEqual(buys[0,0],2);self.assertEqual(sells[0,0],5);self.assertTrue((sells[:,8]>=1).all());self.assertEqual(len(sells),1)
        self.assertGreaterEqual(1e6+z[5][:,5].cumsum().min(),0);self.assertTrue((buys[:,3]%100==0).all());self.assertLess(z[1][-1],1e6)
        self.assertTrue(scheduled[2] and scheduled[5]);self.assertFalse(scheduled[3] or scheduled[4])

    def test_restart_midmonth_waits_for_next_monthfirst(self):
        dates=np.array(['2020-01-30','2020-01-31','2020-02-03','2020-02-04','2020-02-05','2020-03-02','2020-03-03'])
        a=list(fixture(days=len(dates)));ranks,orders,_,_=monthly_routing(a[6],a[7],dates,'2020-01-29');a[6]=ranks;a[7]=orders
        z=simulate(*a,3,len(dates),1,1,0,4,1.,1e6,True,False,rebalance_topup=False)
        self.assertEqual(z[5][0,0],5)

    def test_future_calendar_or_forecasts_do_not_rewrite_past_routing(self):
        dates=np.array(['2020-01-30','2020-01-31','2020-02-03','2020-02-04','2020-03-02']);rank=np.tile(np.array([1,2]),(5,1));orders=np.tile(np.array([0,1]),(5,1))
        a=monthly_routing(rank,orders,dates,'2020-01-29');rank[4]=[9,8];orders[4]=[1,0];dates[4]='2020-04-02';b=monthly_routing(rank,orders,dates,'2020-01-29')
        np.testing.assert_array_equal(a[0][:3],b[0][:3]);np.testing.assert_array_equal(a[1][:3],b[1][:3]);self.assertFalse(execution_month_first(['2020-01-15'])[0])


if __name__=='__main__':unittest.main()
