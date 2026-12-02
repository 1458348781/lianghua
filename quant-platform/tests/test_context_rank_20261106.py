import unittest
import numpy as np
from research.absolute_regime_research import market_states,MACROS
from research.context_rank_20261106 import configurations


class ContextRankTest(unittest.TestCase):
    def test_market_context_does_not_use_future_stocks_prices_volume_or_amount(self):
        rng=np.random.default_rng(3);c=10*np.cumprod(1+rng.normal(0,.01,(150,8)),axis=0);m={'close':c.copy(),'vol':np.ones(c.shape),'amount':rng.uniform(1e7,1e8,c.shape)}
        original=market_states(m,60);m['close'][110:]*=20;m['amount'][110:]*=50;m['vol'][110:]=0
        changed=market_states(m,60);np.testing.assert_allclose(original.iloc[:50],changed.iloc[:50],equal_nan=True)
        self.assertEqual(len(MACROS),7)

    def test_single_candidate_no_portfolio_or_tree_grid(self):
        p=configurations();self.assertEqual(len(p),2)
        for x in p:self.assertEqual((x['slots'],x['period'],x['cash'],x['buffer']),(10,20,100000,4))


if __name__=='__main__':unittest.main()
