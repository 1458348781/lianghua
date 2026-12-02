import unittest
import numpy as np
from research.trial16_2026 import PARAMS
from research.regularized_factor_research import purge_cutoff
from research.factor_census import features
import pandas as pd


class Trial16ProtocolTest(unittest.TestCase):
    def test_original_parameters_and_matching_label_boundary(self):
        self.assertEqual((PARAMS['slots'],PARAMS['period'],PARAMS['cash'],PARAMS['atr_on'],PARAMS['insurance'],PARAMS['buffer']),(10,20,100000,0,0,4))
        boundary=2430;last=purge_cutoff(boundary,60)-1
        self.assertLess(last+61,boundary)
        self.assertEqual(last+61,boundary-1)

    def test_full_history_features_never_use_later_observations(self):
        rng=np.random.default_rng(11);c=10*np.cumprod(1+rng.normal(0,.015,700));g=pd.DataFrame({'open':c*.999,'close':c,'high':c*1.02,'low':c*.98,'vol':rng.uniform(1e7,2e7,700),'amount':rng.uniform(1e8,2e8,700),'adj_factor':np.ones(700)})
        complete=features(g);prefix=features(g.iloc[:400])
        for name in complete:
            np.testing.assert_allclose(complete[name].iloc[:400],prefix[name],equal_nan=True,err_msg=name)


if __name__=='__main__':unittest.main()
