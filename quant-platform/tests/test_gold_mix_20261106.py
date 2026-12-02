import unittest
import numpy as np
import pandas as pd
from research.gold_mix_20261106 import install_gold,execute,configurations


class GoldMixTest(unittest.TestCase):
    def test_one_real_wallet_max_ten_stocks_and_one_gold(self):
        D,N=35,12;dates=np.array(pd.bdate_range('2018-01-01',periods=D).strftime('%Y-%m-%d'));price=np.full((D,N),10.,dtype='float32')
        a={k:price.copy() for k in ['open','close','raw_open','pre_close']};a['amount20']=np.full_like(price,1e9);a['volume20']=np.full_like(price,1e8);a['ranks']=np.tile(np.arange(1,N+1,dtype='int16'),(D,1));a['prediction_orders']=np.tile(np.arange(N,dtype='int16'),(D,1));a['risk_on']=np.ones(D,bool)
        gold=pd.DataFrame({'date':dates,'open':2.5,'high':2.6,'low':2.4,'close':2.5,'pre_close':2.5,'volume_shares':1e8,'amount_yuan':2.5e8});meta={'symbols':[str(i) for i in range(N)]};meta,a=install_gold(meta,a,dates,gold)
        z=execute(a,configurations()[3],1,D,record=True);self.assertLessEqual(np.count_nonzero((z[6]>=0)&(z[6]!=N)),10);self.assertEqual(np.count_nonzero(z[6]==N),1)
        self.assertTrue((z[5][z[5][:,2]>0,3]%100==0).all());self.assertGreaterEqual(1e5+z[5][:,5].cumsum().min(),-1e-6);self.assertTrue((z[5][z[5][:,2]<0,8]>=1).all());self.assertTrue((z[2]<=1).all())
        c=execute(a,configurations()[2],1,D,record=True);self.assertFalse((c[5][:,1]==N).any())

    def test_extended_slot_count_preserves_original_rank40_boundary(self):
        self.assertEqual(11*configurations()[3]['buffer'],40.)
        self.assertEqual(len(configurations()),5)


if __name__=='__main__':unittest.main()
