import unittest
import numpy as np
from research.target_return_research import simulate


def fixture(days=12):
    op=np.full((days,2),10.,dtype='float32');cl=op.copy();pre=op.copy()
    amount=np.full_like(op,1e9);volume=np.full_like(op,1e8)
    ranks=np.tile(np.array([1,2],dtype='int16'),(days,1));orders=np.tile(np.array([0,1],dtype='int16'),(days,1))
    return op,cl,op.copy(),pre,amount,volume,ranks,orders,np.ones(days,bool)


def run(a,**kwargs):
    return simulate(*a,1,len(a[0]),kwargs.get('slots',1),kwargs.get('period',2),kwargs.get('market',0),kwargs.get('buffer',1),
      kwargs.get('mult',1.),1e6,True,kwargs.get('stop',True),kwargs.get('minfee',0.))


class TargetResearchTests(unittest.TestCase):
    def test_flat_cash_account_pays_cost_and_whole_lots(self):
        a=fixture();r=run(a)
        tr=r[5];buys=tr[tr[:,2]>0]
        self.assertTrue(len(buys)>0);self.assertTrue((buys[:,3]%100==0).all())
        self.assertTrue((r[1]<=1e6).all());self.assertGreaterEqual(r[4][9],0)
        self.assertTrue((buys[:,0]<len(a[0])-1).all())

    def test_close_loss_only_triggers_next_day_sell(self):
        a=list(fixture());a[1][1,0]=9.;r=run(a,period=10)
        tr=r[5];sells=tr[tr[:,2]<0]
        self.assertEqual(int(tr[0,0]),1);self.assertEqual(int(sells[0,0]),2)
        self.assertGreaterEqual(sells[0,8],1)

    def test_unbuyable_gap_is_not_filled(self):
        a=list(fixture());a[0][:,0]=11;a[2][:,0]=11
        r=run(a);self.assertEqual(len(r[5]),0)

    def test_sell_block_stays_open(self):
        a=list(fixture());a[8][1:]=False
        a[0][2:,0]=9.;a[2][2:,0]=9.
        r=run(a,market=1)
        self.assertTrue((r[5][:,2]>0).all());self.assertGreater(r[4][3],0)

    def test_signal_and_fill_do_not_use_future_close(self):
        a=list(fixture());first=run(a,stop=False)
        a[1][7:]*=3;second=run(a,stop=False)
        np.testing.assert_allclose(first[0][:6],second[0][:6])
        np.testing.assert_allclose(first[5][first[5][:,0]<7],second[5][second[5][:,0]<7])

    def test_no_future_volume_for_capacity(self):
        a=list(fixture());a[5][0]=10000
        r=run(a)
        self.assertTrue((r[5][:,0]>1).all())

    def test_actual_fees_doubled_reduce_flat_returns(self):
        a=fixture();a1=run(a,mult=1);a2=run(a,mult=2)
        self.assertLess(a2[1][-1],a1[1][-1])

    def test_minimum_commission_cash_and_explicit_fee(self):
        a=list(fixture());a[4][:]=1e6
        result=run(a,minfee=5.)
        buys=result[5][result[5][:,2]>0]
        self.assertTrue((buys[:,6]>=5).all())
        self.assertGreaterEqual(result[4][9],0)

    def test_sell_capacity_uses_prior_volume_keeps_unsold_position(self):
        a=list(fixture(days=4))
        a[5][1,0]=115000
        a[6][1:,0]=32767
        a[7][1:]=-1
        result=simulate(*a,1,4,1,1,0,1,cash_start=10000.,record=True,
                        stop_rule=False,enforce_daily_capacity=True)
        fills=result[5]
        np.testing.assert_array_equal(fills[:,0],[1,2,3])
        np.testing.assert_array_equal(fills[:,2],[1,-1,-1])
        np.testing.assert_allclose(fills[:,3],[900,500,400])
        self.assertEqual(int(result[4][6]),0)

    def test_sell_and_buy_share_daily_cap_at_final_open(self):
        a=list(fixture(days=3))
        a[5][1,0]=240000
        a[6][1,0]=2
        result=simulate(*a,1,3,1,1,0,1,cash_start=10000.,record=True,stop_rule=False,
                        enforce_daily_capacity=True,allow_final_open=True)
        fills=result[5]
        np.testing.assert_array_equal(fills[:,0],[1,2,2])
        np.testing.assert_array_equal(fills[:,2],[1,-1,1])
        np.testing.assert_allclose(fills[:,3],[900,900,300])

    def test_rank_exit_retries_partial_sale_between_reviews(self):
        a=list(fixture(days=7))
        a[6][2:,0]=3
        a[7][2:]=-1
        a[5][2,0]=80000
        args=(*a,1,7,1,2,0,1)
        opts=dict(cash_start=10000.,record=True,stop_rule=False,enforce_daily_capacity=True)
        legacy=simulate(*args,**opts)[5]
        retry=simulate(*args,**opts,carry_rank_exit=True)[5]
        np.testing.assert_array_equal(legacy[:,0],[1,3,5])
        np.testing.assert_array_equal(retry[:,0],[1,3,4])
        np.testing.assert_allclose(retry[:,3],[900,400,500])

    def test_pending_sale_cancelled_at_next_review_if_rank_recovers(self):
        a=list(fixture(days=7))
        a[6][2:4,0]=3
        a[7][2:]=-1
        a[5][2:4,0]=0
        result=simulate(*a,1,7,1,2,0,1,cash_start=10000.,record=True,stop_rule=False,
                        enforce_daily_capacity=True,carry_rank_exit=True)
        self.assertEqual(len(result[5]),1)
        self.assertEqual(result[6][0],0)


if __name__=='__main__':unittest.main()
