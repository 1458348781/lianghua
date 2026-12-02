import unittest
import numpy as np
import pandas as pd
from research.delayed_entry_20261106 import planned_orders,io_stock_ids,verify_io_coverage,day_quotes,previous20_caps


class DelayedEntryTest(unittest.TestCase):
    def test_io_mask_covers_every_candidate_previous20_days(self):
        orders=np.full((65,10),-1,dtype='int16')
        for t in range(65):orders[t,:3]=[t%11,(t+4)%11,20+t]
        planned=planned_orders(orders);proof=verify_io_coverage(planned);self.assertTrue(proof['all_required_cells_covered'])
        np.testing.assert_array_equal(planned[12],orders[11,:10])
        # Future names may add IO columns but never remove any current candidate.
        altered=planned.copy();altered[60,:]=100
        for t in range(40):self.assertTrue(set(planned[t][planned[t]>=0]).issubset(set(io_stock_ids(altered,t))))

    def test_capacity_excludes_current_and_future_volumes(self):
        volume=np.full((50,2),2000.);caps=previous20_caps(volume);self.assertEqual(caps[20,0],100.)
        volume[20:]=1e9;changed=previous20_caps(volume);np.testing.assert_array_equal(caps[:21],changed[:21])
        volume[3,1]=np.nan;self.assertEqual(previous20_caps(volume)[20,1],95.)

    def test_10oclock_open_used_not_high_low_and_opening_check_is_prior_known(self):
        frame=pd.DataFrame({'code':['A','A','B','B'],'trade_time':['2020-01-02 09:30:00','2020-01-02 10:00:00']*2,'open':[10.,9.8,10.2,9.7],'vol':[100.,5000.,100.,9000.],'high':[100.]*4,'low':[1.]*4,'close':[99.]*4})
        raw,vol,_=day_quotes(frame,['A','B'],np.array([10.,10.]));self.assertAlmostEqual(raw[0],9.8,places=5);self.assertTrue(np.isnan(raw[1]));self.assertEqual(vol[0],5000.)
        frame['high']=1e8;frame['low']=0;frame['close']=0
        np.testing.assert_array_equal(day_quotes(frame,['A','B'],np.array([10.,10.]))[0],raw)
        frame.loc[1,'vol']=0;self.assertTrue(np.isnan(day_quotes(frame,['A','B'],np.array([10.,10.]))[0][0]))


if __name__=='__main__':unittest.main()
