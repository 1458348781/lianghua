import unittest
import numpy as np
import pandas as pd
from research.trial16_risk_review import choose,volatility_budget,configurations


class Trial16RiskReviewTest(unittest.TestCase):
    def test_future_shadow_returns_cannot_change_past_budget(self):
        rng=np.random.default_rng(18);r=rng.normal(0,.02,200);original=volatility_budget(r,.2);r[100:]=10
        np.testing.assert_array_equal(volatility_budget(r,.2)[:100],original[:100]);self.assertTrue((original<=.95).all())

    def test_strict_and_tradeoff_are_distinct_and_sample_gates_remain(self):
        f=pd.DataFrame([{'trial_id':0,'cagr':.25,'drawdown':-.3},{'trial_id':1,'cagr':.23,'drawdown':-.2},{'trial_id':2,'cagr':.3,'drawdown':-.18}]);f['complete_holdings']=200;f['min_year_holdings']=20;f['capacity_excesses']=0;f['bankrupt']=False
        f.loc[2,'capacity_excesses']=1
        self.assertIsNone(choose(f));self.assertEqual(choose(f,True),1)

    def test_small_grid_has_no_crossed_overlays(self):
        p=configurations();self.assertEqual(len(p),13);self.assertEqual(len(set(x['name'] for x in p)),13)


if __name__=='__main__':unittest.main()
