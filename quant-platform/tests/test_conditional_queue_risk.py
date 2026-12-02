import unittest
import numpy as np
from research.target_return_research import simulate
from research.conditional_order_research import conditional_labels
from tests.test_target_return_research import fixture


class ConditionalQueueRiskTests(unittest.TestCase):
    def test_unfilled_order_is_cash_but_missing_filled_exit_is_not_zero(self):
        a=dict(zip(['open','close','raw_open','pre_close','amount20','volume20','ranks','orders','riskon'],fixture(days=25)))
        shape=(3,25,2);adj=np.full(shape,np.nan,dtype='float32');raw=adj.copy();caps=np.zeros(shape,dtype='float32')
        adj[1,1,0]=10.;raw[1,1,0]=10.;caps[1,1,0]=1000.;valid=np.ones((25,2),bool)
        y,filled=conditional_labels(a,valid,adj,raw,caps,1)
        self.assertTrue(filled[0,0]);self.assertFalse(filled[0,1]);self.assertLess(y[0,0],0);self.assertEqual(y[0,1],0.)
        a['close'][21,0]=np.nan;y,_=conditional_labels(a,valid,adj,raw,caps,1)
        self.assertTrue(np.isnan(y[0,0]));self.assertEqual(y[0,1],0.)

    def test_expanded_candidate_queue_fills_next_candidate_within_slot_limit(self):
        a=list(fixture());prices=a[0].copy();prices[:,0]=np.nan;caps=np.full_like(prices,1000.)
        def run(count):
            return simulate(*a,1,len(a[0]),1,2,0,4,1.,1e6,True,False,0.,None,False,None,0.,0.,.2,False,None,None,None,0,0,None,(prices,prices,caps),count)
        self.assertEqual(len(run(0)[5]),0);z=run(2)
        self.assertEqual(z[5][0,1],1);self.assertLessEqual(np.count_nonzero(z[6]>=0),1)
        self.assertTrue((z[2]<=1).all());self.assertGreaterEqual(z[4][10],0)

    def test_risk_only_trims_nextday_and_is_noop_when_budget_not_binding(self):
        a=list(fixture())
        def run(risk):
            return simulate(*a,1,len(a[0]),1,10,0,4,1.,1e6,True,False,0.,None,False,None,0.,8. if risk else 0.,.2,False,None,None,None,0,0,None,None,0,risk)
        np.testing.assert_array_equal(run(False)[0],run(True)[0])
        a[1][1,0]=8.8;a[1][2:,0]=9.7;a[0][2:,0]=9.7;a[2][2:,0]=9.7
        z=run(True);sells=z[5][z[5][:,2]<0]
        self.assertEqual(sells[0,0],2);self.assertGreaterEqual(sells[0,8],1)
        self.assertFalse(((run(False)[5][:,0]==2)&(run(False)[5][:,2]<0)).any())


if __name__=='__main__':unittest.main()
