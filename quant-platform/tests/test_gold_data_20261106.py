import unittest
import pandas as pd
from research.gold_data_20261106 import parse_eastmoney,parse_tencent,validate_quotes


class GoldDataTest(unittest.TestCase):
    def test_units_and_provider_preclose_are_explicit(self):
        payload={'data':{'code':'518880','klines':['2018-01-02,3.000,3.100,3.200,2.900,1000,305000,0,0,0.050,0']}}
        f=parse_eastmoney(payload);self.assertEqual(f.volume_shares.iloc[0],100000.);self.assertEqual(f.amount_yuan.iloc[0],305000.);self.assertEqual(f.pre_close.iloc[0],3.05);validate_quotes(f)

    def test_raw_day_required_not_adjusted_silent_fallback(self):
        with self.assertRaises(ValueError):parse_tencent({'data':{'sh518880':{'qfqday':[]}}})

    def test_bad_unit_or_duplicate_cannot_pass(self):
        f=pd.DataFrame([{'date':'2018-01-02','open':3.,'high':3.2,'low':2.9,'close':3.1,'pre_close':3.05,'volume_shares':1000.,'amount_yuan':305000.}])
        with self.assertRaises(ValueError):validate_quotes(f)
        f.volume_shares=100000.
        with self.assertRaises(ValueError):validate_quotes(pd.concat([f,f],ignore_index=True))


if __name__=='__main__':unittest.main()
