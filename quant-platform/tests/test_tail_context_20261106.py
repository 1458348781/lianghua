import unittest
import numpy as np
from research.tail_context_20261106 import forward_tail_labels,training_mask,probability_budget,market_index
from research.absolute_regime_research import market_states


class TailContextTest(unittest.TestCase):
    def test_label_is_decline_from_signal_not_peak_drawdown_and_unknown_end_is_nan(self):
        x=np.r_[100.,np.full(10,120.),np.full(10,100.),np.full(25,80.)]
        y=forward_tail_labels(x);self.assertEqual(y[0],0.);self.assertEqual(y[1],1.)
        self.assertTrue(np.isnan(y[-20:]).all())
        exact=np.r_[100.,np.full(20,90.)]
        self.assertEqual(forward_tail_labels(exact)[0],1.)

    def test_training_only_uses_mature_labels_and_future_changes_cannot_change_training(self):
        x=100*np.cumprod(1+np.random.default_rng(9).normal(0,.02,180));features=np.ones((180,7));y=forward_tail_labels(x);boundary=100;mask=training_mask(features,y,boundary)
        self.assertEqual(np.flatnonzero(mask)[-1],79);self.assertLess(np.flatnonzero(mask)[-1]+20,boundary)
        changed=x.copy();changed[boundary:]=1.;other=forward_tail_labels(changed);np.testing.assert_array_equal(y[mask],other[mask])
        features[boundary:]=99;np.testing.assert_array_equal(mask,training_mask(features,other,boundary))

    def test_budget_is_full_at_or_below_base_rate_and_decreases_with_risk(self):
        b=probability_budget(np.array([0.,.1,.2,.6,1.]),.2)
        np.testing.assert_allclose(b[:3],.95);self.assertAlmostEqual(float(b[3]),.475,places=6);self.assertEqual(b[-1],0)
        self.assertTrue((np.diff(b)<=0).all());self.assertTrue(((b>=0)&(b<=.95)).all())

    def test_market_features_and_index_are_causal(self):
        rng=np.random.default_rng(44);c=10*np.cumprod(1+rng.normal(0,.01,(180,5)),axis=0);m={'close':c.copy(),'vol':np.ones(c.shape),'amount':rng.uniform(1e7,2e7,c.shape)}
        i=market_index(m);f=market_states(m,60);m['close'][130:]*=10;m['vol'][130:]=0;m['amount'][130:]*=20
        np.testing.assert_allclose(i[:130],market_index(m)[:130]);np.testing.assert_allclose(f.iloc[:70],market_states(m,60).iloc[:70],equal_nan=True)


if __name__=='__main__':unittest.main()
