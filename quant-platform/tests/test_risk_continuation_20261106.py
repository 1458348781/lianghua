import unittest
import numpy as np
from tests.test_target_return_research import fixture
from research.target_return_research import simulate
from research.risk_continuation_20261106 import brake_budget


class RiskContinuationTest(unittest.TestCase):
    def test_rank_failure_exits_nextopen_and_confirmation_resets(self):
        a=list(fixture(days=12));a[6][1:3,0]=50;a[6][3,0]=1;a[6][4:,0]=50
        def run(days):return simulate(*a,1,12,1,20,0,4,1.,1e6,True,False,daily_rank_exit_days=days)
        z=run(1);s=z[5][z[5][:,2]<0];self.assertEqual(s[0,0],2);self.assertGreaterEqual(s[0,8],1)
        z=run(3);s=z[5][z[5][:,2]<0];self.assertEqual(s[0,0],7)

    def test_external_target_applies_inventory_and_new_buys_no_same_day_sale(self):
        a=list(fixture());target=np.full(len(a[0]),.95);target[1:]=.5
        z=simulate(*a,1,12,1,20,0,4,1.,1e6,True,False,target_weights=target,external_risk_trim=True)
        sells=z[5][z[5][:,2]<0];self.assertEqual(sells[0,0],2);self.assertTrue((sells[:,8]>=1).all());self.assertLess(z[2][1],.51)

    def test_brake_budget_is_causal_and_recovers_without_actual_account_peak(self):
        r=np.r_[np.zeros(65),np.full(5,-.03),np.full(40,.02)];x=brake_budget(r,.5);self.assertTrue((x==.5).any());self.assertEqual(x[-1],np.float32(.95))
        r[85:]=-1.;y=brake_budget(r,.5);np.testing.assert_array_equal(x[:85],y[:85])

    def test_shared_slot_schedule_uses_one_wallet_and_only_due_slot(self):
        a=list(fixture(days=20));z=simulate(*a,1,20,2,10,0,4,1.,1e6,True,False,staggered_slot_groups=2)
        buys=z[5][z[5][:,2]>0];np.testing.assert_array_equal(buys[:,0],[1,6]);self.assertGreaterEqual(1e6+z[5][:,5].cumsum().min(),0)
        self.assertLessEqual(np.count_nonzero(z[6]>=0),2);self.assertTrue((buys[:,3]%100==0).all())

    def test_daily_refill_replaces_old_stock_without_selling_new_today(self):
        a=list(fixture());a[6][1:,0]=50;a[7][1:]=np.array([1,0])
        z=simulate(*a,1,12,1,20,0,4,1.,1e6,True,False,daily_rank_exit_days=1,fill_free_slots_daily=True)
        day2=z[5][z[5][:,0]==2];np.testing.assert_array_equal(day2[:,2],[-1.,1.]);np.testing.assert_array_equal(day2[:,1],[0,1]);self.assertTrue((z[5][z[5][:,2]<0,8]>=1).all())

    def test_float32_full_risk_is_not_an_inventory_trim_signal(self):
        a=list(fixture());a[1][1:,0]=20.;a[0][2:,0]=20.;a[2][2:,0]=20.;a[3][2:,0]=20.
        def run(flag,cppi=False):return simulate(*a,1,12,2,20,0,4,1.,1e6,True,False,target_weights=np.full(12,.95,dtype='float32'),external_risk_trim=flag,cppi_multiplier=8. if cppi else 0.,risk_drawdown_budget=.2,risk_trim_retained=cppi)
        for z in [run(True),run(False,True)]:np.testing.assert_array_equal(z[5],run(False)[5]);np.testing.assert_array_equal(z[0],run(False)[0])

    def test_proportional_derisk_preserves_unequal_stock_weights(self):
        a=list(fixture());a[1][1:,0]=20.;a[0][2:,0]=20.;a[2][2:,0]=20.;a[3][2:,0]=20.;target=np.full(12,.95,dtype='float32');target[1:]=.5
        z=simulate(*a,1,12,2,20,0,4,1.,1e6,True,False,target_weights=target,external_risk_trim=True,risk_trim_proportional=True)
        sells=z[5][(z[5][:,0]==2)&(z[5][:,2]<0)]
        self.assertEqual(len(sells),2);self.assertAlmostEqual(sells[0,3],sells[1,3],delta=100)
        self.assertTrue((sells[:,8]>=1).all());self.assertLess(z[2][1],.51)


if __name__=='__main__':unittest.main()
