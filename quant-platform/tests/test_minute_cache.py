import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.common import write_json
from research.minute_subset_cache import MinuteSubsetCache


class MinuteCacheTests(unittest.TestCase):
    def test_cached_records_and_missing_holdings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);day='2022-01-04'
            write_json(p/'manifest.json',{'universe':{day:['000001.SZ','000002.SZ']}})
            minute=pd.DataFrame([dict(code='000001.SZ',trade_time=day+' 09:31:00',date='20220104',
                                     open=10.,high=11.,low=9.,close=10.5,vol=100.,amount=1050.)])
            minute.to_parquet(p/(day+'-minute.parquet'))
            pd.DataFrame([dict(code='000001.SZ',close=10.5)]).to_parquet(p/(day+'-daily.parquet'))
            cache=MinuteSubsetCache(p)
            first=cache.minute(day,['000001.SZ'])
            self.assertEqual(first,cache.minute(day,['000001.SZ']))
            self.assertEqual(first[0]['volume'],100.)
            self.assertEqual(first[0]['trade_date'],day)
            self.assertEqual(cache.minute(day,['000002.SZ']),[])
            with self.assertRaisesRegex(ValueError,'缓存缺持仓'):
                cache.minute(day,['600001.SH'])
