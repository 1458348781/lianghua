import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.regime_diagnosis import trailing_regime,statistics


class RegimeDiagnosisTests(unittest.TestCase):
    def test_cluster_t_does_not_treat_same_day_duplicates_as_independent(self):
        days=pd.bdate_range('2020-01-01',periods=5).strftime('%Y-%m-%d').tolist()
        original=pd.DataFrame({'t2_date':days,'return':[-.03,-.01,.02,.04,.01]})
        repeated=original.loc[original.index.repeat(100)]
        first=statistics(original,'return',days);second=statistics(repeated,'return',days)
        self.assertAlmostEqual(first['t_cluster'],second['t_cluster'],places=10)
        self.assertGreater(second['t_naive'],first['t_naive']*5)
        self.assertEqual(second['days'],5)
        self.assertEqual(second['n'],500)

    def test_trailing_thresholds_exclude_current_and_future(self):
        values=pd.Series(np.arange(20,dtype=float))
        labels,low,high=trailing_regime(values,window=3)
        self.assertAlmostEqual(low.iloc[10],pd.Series([7.,8.,9.]).quantile(.33))
        changed=values.copy();changed.iloc[15:]=99999
        other,lo2,hi2=trailing_regime(changed,window=3)
        pd.testing.assert_series_equal(labels.iloc[:15],other.iloc[:15])
        pd.testing.assert_series_equal(low.iloc[:16],lo2.iloc[:16])

    def test_empty_bin_is_not_merged_or_treated_as_zero_return(self):
        result=statistics(pd.DataFrame(columns=['t2_date','return']),'return',[])
        self.assertEqual(result['n'],0)
        self.assertIsNone(result['mean'])
        self.assertIsNone(result['t_cluster'])
