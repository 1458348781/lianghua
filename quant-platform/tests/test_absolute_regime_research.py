import unittest
import numpy as np
from research.absolute_regime_research import market_states,MACROS,FEE_FACTOR


class AbsoluteRegimeTests(unittest.TestCase):
    def test_market_states_use_only_past_and_current_rows(self):
        n=100;t=np.arange(n)
        c=np.column_stack([10*(1.002**t),15*(.999**t),20*(1.001**t)]).astype('float32')
        m={'close':c,'vol':np.full_like(c,1000),'amount':np.full_like(c,1e6)}
        first=market_states(m,0)
        m['close'][80:]*=2;m['amount'][80:]*=5
        second=market_states(m,0)
        np.testing.assert_allclose(first.to_numpy()[:80],second.to_numpy()[:80],equal_nan=True)

    def test_breadth_and_liquidity_definitions(self):
        n=100;t=np.arange(n)
        c=np.column_stack([10+t*.1,30-t*.1,20+t*.01]).astype('float32')
        m={'close':c,'vol':np.full_like(c,1000),'amount':np.full_like(c,1e6)}
        f=market_states(m,0)
        self.assertAlmostEqual(f.breadth20.iloc[-1],2/3)
        self.assertAlmostEqual(f.market_amount_ratio20.iloc[-1],1)
        self.assertEqual(list(f.columns),MACROS)

    def test_flat_roundtrip_fee_matches_frozen_costs(self):
        self.assertAlmostEqual(FEE_FACTOR-1,-.0035943262975151047)


if __name__=='__main__':unittest.main()
