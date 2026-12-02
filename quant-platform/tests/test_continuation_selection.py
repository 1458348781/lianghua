import unittest
import numpy as np
from research.continuation_walkforward import choose
from research.liquidity_neutral_research import bucket_ids


class ContinuationSelectionTests(unittest.TestCase):
    def test_future_return_cannot_choose_current_year_parameters(self):
        dates=np.array([f'{y}-01-{d:02d}' for y in [2018,2019,2020] for d in range(1,21)])
        ret=np.full((2,60),.001);ret[1,:40]=.0005;closed=np.full((2,60),4)
        initial=choose(ret,closed,dates,np.zeros(2),2020)
        ret[1,40:]=2.;ret[0,40:]=-.9;closed[0,40:]=0
        self.assertEqual(initial,choose(ret,closed,dates,np.zeros(2),2020))

    def test_insufficient_trades_requires_cash(self):
        dates=np.array([f'{y}-01-{d:02d}' for y in [2018,2019] for d in range(1,21)])
        self.assertIsNone(choose(np.full((1,40),.001),np.ones((1,40)),dates,np.zeros(1),2020))

    def test_liquidity_buckets_are_equal_count_and_stable(self):
        values=np.array([5.,4.,3.,2.,1.,10.,9.,8.,7.,6.,np.nan]);valid=np.ones(11,bool)
        groups=bucket_ids(values,valid)
        np.testing.assert_array_equal(np.bincount(groups[groups>=0]),[2,2,2,2,2]);self.assertEqual(groups[-1],-1)
        self.assertLess(groups[4],groups[5])


if __name__=='__main__':unittest.main()
