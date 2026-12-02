import unittest
import numpy as np
from research.correlation_diversification import greedy_diverse
from research.multihorizon_ensemble import consensus
from research.target_return_research import simulate
from research.risk_target_research import downside_labels,FEE_FACTOR
from tests.test_target_return_research import fixture


class DiversificationTests(unittest.TestCase):
    def test_downside_label_uses_legal_next_open_endpoints(self):
        op=np.full((15,1),10.,dtype='float32');cl=op.copy();cl[2,0]=8.;op[11,0]=11.
        net,mae=downside_labels(op,cl)
        self.assertAlmostEqual(float(net[0,0]),1.1*FEE_FACTOR-1,places=6)
        self.assertAlmostEqual(float(mae[0,0]),.2,places=6)
        self.assertTrue(np.isnan(net[-1,0]))
        # Labels can use their own future, but may not extend past their defined exit.
        op[12:]*=2;cl[12:]*=2;n2,m2=downside_labels(op,cl)
        self.assertEqual(net[0,0],n2[0,0]);self.assertEqual(mae[0,0],m2[0,0])

    def test_greedy_avoids_redundancy_and_zero_penalty_preserves_order(self):
        corr=np.eye(10);corr[0,1]=corr[1,0]=1.
        np.testing.assert_array_equal(greedy_diverse(corr,3,0.),[0,1,2])
        np.testing.assert_array_equal(greedy_diverse(corr,2,.5),[0,2])

    def test_consensus_requires_common_valid_universe(self):
        ranks=np.array([[1,2,3,32767],[3,1,2,1]])
        np.testing.assert_array_equal(consensus(ranks,(0,1)),[1,0,2])
        np.testing.assert_array_equal(consensus(ranks,(0,)),[0,1,2])

    def test_group_cap_uses_prior_signal_and_can_be_disabled(self):
        a=list(fixture());groups=np.zeros_like(a[6]);groups[5:,1]=1
        def call(g,cap):
            return simulate(*a,1,len(a[0]),2,1,0,4,1.,1e6,True,False,0.,None,False,None,0.,0.,.2,False,None,None,g,cap)
        cap=call(groups,1);tr=cap[5];stock1=tr[(tr[:,1]==1)&(tr[:,2]>0)]
        self.assertEqual(stock1[0,0],6)
        off=call(groups,0);old=call(None,0)
        np.testing.assert_array_equal(off[5],old[5])
        np.testing.assert_array_equal(off[0],old[0])


if __name__=='__main__':unittest.main()
