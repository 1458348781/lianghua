import unittest
import numpy as np
import pandas as pd
from research.nested_capacity_research import hac_mean_se,one_se_choice
from research.minute_feature_research import extract_day


class NestedMinuteTests(unittest.TestCase):
    def test_one_se_prefers_smallest_adequate_capacity(self):
        self.assertEqual(one_se_choice([.10,.12,.13],[.02,.02,.02]),1)
        self.assertEqual(one_se_choice([.10,.12,.13],[.04,.04,.04]),0)
        self.assertAlmostEqual(hac_mean_se(np.ones(126)),0.)

    def day(self):
        clock=list(pd.date_range('2020-01-02 09:30',periods=121,freq='min'))+list(pd.date_range('2020-01-02 13:01',periods=120,freq='min'))
        frame=pd.DataFrame({'code':'000001.SZ','trade_time':[str(x) for x in clock],'open':10.,'close':10.,'vol':100.})
        frame.loc[len(frame)-1,'close']=11.
        return frame

    def test_day_features_and_duplicate_resolution(self):
        frame=self.day();features,info=extract_day(frame,['000001.SZ'],np.array([11.]))
        self.assertEqual(info['valid_stocks'],1);self.assertAlmostEqual(features[0,0],.1,places=6)
        self.assertAlmostEqual(features[0,2],31/241,places=6)
        self.assertAlmostEqual(features[0,4],1/241,places=6)
        duplicate=pd.concat([frame,frame.iloc[[-1]]],ignore_index=True);other,info=extract_day(duplicate,['000001.SZ'],np.array([11.]))
        self.assertEqual(info['duplicate_rows'],1);np.testing.assert_allclose(features,other)

    def test_missing_endpoints_and_quote_mismatch_are_not_free_alpha(self):
        frame=self.day();x,info=extract_day(frame,['000001.SZ'],np.array([12.]))
        self.assertTrue(np.isnan(x).all());self.assertEqual(info['close_mismatches'],1)
        x,info=extract_day(frame.iloc[:-1],['000001.SZ'],np.array([11.]))
        self.assertTrue(np.isnan(x).all());self.assertEqual(info['valid_stocks'],0)


if __name__=='__main__':unittest.main()
