import unittest
import numpy as np
from research.target_return_research import sell_quote_blocked
from research.horizon_factor_research import open_to_open_labels
from research.regularized_factor_research import purge_cutoff


class QuoteHorizonTests(unittest.TestCase):
    def test_main_quote_below5_but_above10_not_assumed_locked(self):
        self.assertFalse(sell_quote_blocked(9.4,10.,9.,9.5))
        self.assertTrue(sell_quote_blocked(9.5,10.,9.,9.5))
        self.assertTrue(sell_quote_blocked(9.,10.,9.,9.5))

    def test_known20band_does_not_invent5percent_lock(self):
        self.assertFalse(sell_quote_blocked(9.5,10.,8.,np.nan))
        self.assertTrue(sell_quote_blocked(8.,10.,8.,np.nan))

    def test_legacy_profile_unchanged(self):
        self.assertTrue(sell_quote_blocked(9.4,10.))
        self.assertFalse(sell_quote_blocked(9.6,10.))

    def test_open_label_never_uses_exit_close(self):
        meta={'start':1,'shape':[10,1]}
        m={'open':np.arange(1,11,dtype=float).reshape(-1,1),'close':np.full((10,1),1000.),'vol':np.ones((10,1))}
        r=open_to_open_labels(meta,m,5)
        self.assertAlmostEqual(float(r[0,0]),8/3-1,places=6)
        self.assertTrue(np.isnan(r[-1,0]))

    def test_each_new_horizon_is_purged(self):
        for h in [5,10]:
            cutoff=purge_cutoff(200,h)
            self.assertLess(cutoff-1+1+h,200)
            self.assertGreaterEqual(cutoff+1+h,200)


if __name__=='__main__':unittest.main()
