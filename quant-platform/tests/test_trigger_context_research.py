import unittest
import numpy as np
import pandas as pd
from research.trigger_context_research import context_features,MICRO


class TriggerContextTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'code':['000001.SZ']*4,'trade_time':['2020-01-02 '+x for x in ['09:30:00','09:31:00','09:32:00','15:00:00']],
          'open':[10.,10.,10.2,10.1],'high':[10.1,10.1,10.3,10.2],'low':[9.95,9.8,10.1,9.5],'close':[10.02,9.9,10.22,9.8],'vol':[10000.,20000.,30000.,40000.]})

    def test_features_use_completed_trigger_not_next_entry_or_day_close(self):
        times=np.array([[-1],[2],[-1]],dtype='int16');frame=self.frame()
        def run(f):return context_features(f,['000001.SZ'],np.array([10.]),np.array([1e6]),times,np.array([True]))
        x=run(frame);self.assertEqual(len(x),1);self.assertEqual(x.trigger_clock_index.iloc[0],1);self.assertEqual(x.entry_clock_index.iloc[0],2)
        self.assertAlmostEqual(x.bar_log_return.iloc[0],np.log(9.9/10.));self.assertAlmostEqual(x.cum_volume_prior20dayvolume.iloc[0],.03)
        frame.loc[2:,'open']*=3;frame.loc[2:,'close']*=4;frame.loc[2:,'vol']*=5
        np.testing.assert_allclose(x[MICRO],run(frame)[MICRO])

    def test_trigger_bar_mutation_changes_signal_and_future_rows_do_not(self):
        times=np.array([[-1],[2],[-1]],dtype='int16');frame=self.frame()
        x=context_features(frame,['000001.SZ'],np.array([10.]),np.array([1e6]),times,np.array([True]))
        frame.loc[1,'close']=10.05
        y=context_features(frame,['000001.SZ'],np.array([10.]),np.array([1e6]),times,np.array([True]))
        self.assertNotEqual(x.bar_log_return.iloc[0],y.bar_log_return.iloc[0])


if __name__=='__main__':unittest.main()
