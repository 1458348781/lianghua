import unittest
import numpy as np
from research.overnight_research import simulate_overnight
from tests.test_target_return_research import fixture


def run(a):
    op,cl,raw,pre,amount,volume,ranks,orders,risk=a
    return simulate_overnight(op,cl,raw,pre,amount,volume,orders,risk,1,len(op),1,0,1.,True)


class OvernightResearchTests(unittest.TestCase):
    def test_buy_close_then_sell_next_session(self):
        r=run(fixture());tr=r[5]
        self.assertEqual(tr[0,0],1);self.assertEqual(tr[0,2],1)
        self.assertEqual(tr[1,0],2);self.assertEqual(tr[1,2],-1)
        self.assertTrue((tr[tr[:,2]<0,8]>=1).all())

    def test_order_uses_previous_day_ranking(self):
        a=list(fixture());a[7][1]=[1,0]
        tr=run(a)[5]
        self.assertEqual(tr[0,1],0)

    def test_limit_quantity_does_not_increase_for_cheaper_final_close(self):
        a=list(fixture());first=run(a)[5]
        a[1][1,0]=9.;second=run(a)[5]
        self.assertEqual(first[0,3],second[0,3])
        self.assertEqual(second[0,4],9*1.001)

    def test_unexpected_low_final_print_not_cancelled(self):
        a=list(fixture());a[1][1,0]=9.;tr=run(a)[5]
        self.assertEqual(tr[0,0],1);self.assertEqual(tr[0,2],1)

    def test_price_above_submitted_limit_not_filled(self):
        a=list(fixture());a[1][1,0]=10.6;tr=run(a)[5]
        self.assertTrue((tr[tr[:,2]>0,0]!=1).all())

    def test_future_close_does_not_change_old_orders(self):
        a=list(fixture());first=run(a)[5]
        a[1][7:]*=3;second=run(a)[5]
        np.testing.assert_allclose(first[first[:,0]<7],second[second[:,0]<7])


if __name__=='__main__':unittest.main()
