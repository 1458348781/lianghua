import unittest
import numpy as np
from research.temporal_rank_20261106 import smooth_ranks


class TemporalRankTest(unittest.TestCase):
    def test_future_prediction_change_cannot_change_earlier_orders(self):
        raw=np.array([[1,2,3],[2,3,1],[3,1,2],[1,3,2],[2,1,3],[3,2,1],[1,2,3]],dtype='int16')
        first=smooth_ranks(raw);raw[4:]=raw[4:,::-1];second=smooth_ranks(raw)
        np.testing.assert_array_equal(first[0][:4],second[0][:4]);np.testing.assert_array_equal(first[1][:4],second[1][:4])

    def test_current_pool_matches_even_when_past_predictions_exist(self):
        raw=np.array([[1,2,32767],[2,1,32767],[32767,2,1]],dtype='int16');rank,orders,count,score=smooth_ranks(raw)
        np.testing.assert_array_equal(rank<32767,raw<32767);self.assertNotIn(0,orders[-1]);self.assertEqual(count[-1,2],1);self.assertTrue(np.isfinite(score[-1,2]))

    def test_available_five_market_dates_average_includes_current_and_ignores_missing(self):
        raw=np.array([[1,2],[2,1],[1,32767],[2,1],[1,2],[2,1]],dtype='int16');rank,orders,count,score=smooth_ranks(raw)
        # Last five rows only: normalized stock0 ranks [1,1,1,.5,1], stock1 [.5,missing,.5,1,.5].
        self.assertAlmostEqual(score[-1,0],.9);self.assertAlmostEqual(score[-1,1],.625);self.assertEqual(count[-1,0],5);self.assertEqual(count[-1,1],4)
        np.testing.assert_array_equal(orders[-1,:2],[1,0])


if __name__=='__main__':unittest.main()
