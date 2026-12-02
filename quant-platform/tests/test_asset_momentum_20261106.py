import unittest
import numpy as np
from research.asset_momentum_20261106 import price_momentum,shadow_momentum,rotation_choices,masked_inputs,phase_for_start
from research.target_return_research import simulate


class AssetMomentumTest(unittest.TestCase):
    def test_stock_requires252_completed_returns_and_no_future_inputs(self):
        nav=100000*np.cumprod(np.full(400,1.001));x=shadow_momentum(nav,10)
        self.assertTrue(np.isnan(x[:261]).all());self.assertAlmostEqual(x[261],nav[251]/100000-1)
        nav[300:]=1.;y=shadow_momentum(nav,10);np.testing.assert_array_equal(x[:310],y[:310])

    def test_absolute_relative_and_tie_rules(self):
        stock=np.array([.2,.1,-.1,np.nan,.1,0.,np.nan]);gold=np.array([.1,.2,-.2,.1,.1,0.,np.nan])
        np.testing.assert_array_equal(rotation_choices(stock,gold),[1,2,0,2,1,0,0])

    def test_gold_momentum_uses_samecalendar_without_forward_fill(self):
        x=np.arange(1.,601.);y=price_momentum(x);self.assertTrue(np.isnan(y[:252]).all());self.assertAlmostEqual(y[252],253/1-1);x[10]=np.nan
        self.assertTrue(np.isnan(price_momentum(x)[262]))

    def test_annualrestart_uses_same_original_shadow_phase(self):
        a={'asset_original_lo':486};self.assertEqual(phase_for_start(a,486+7),7);self.assertEqual(phase_for_start(a,486+7+20*90),7)

    def test_losing_assets_have_no_buyorders_or_phantom_cash_transfer(self):
        D,N=32,12;gold=N-1;base=np.tile(np.r_[np.arange(1,12),0].astype('int16'),(D,1));orders=np.tile(np.arange(11,dtype='int16'),(D,1));choice=np.full(D,2,dtype='int8');choice[:20]=1
        ranks,queue,weights=masked_inputs(base,orders,gold,choice);self.assertTrue((queue[:20,0]==-1).all());self.assertTrue((queue[20:,1:]==-1).all());self.assertEqual(queue.shape[1],11)
        prices=np.full((D,N),10.,dtype='float32');amount=np.full_like(prices,1e9);volume=np.full_like(prices,1e8);groups=np.tile(np.r_[np.zeros(11,dtype='int16'),1],(D,1))
        z=simulate(prices,prices,prices,prices,amount,volume,ranks,queue,np.ones(D,bool),1,D,11,20,0,40/11,1.,100000.,True,False,rebalance_topup=False,stock_allocations=weights,group_ids=groups,max_group_positions=10,candidate_order_count=11)
        buys=z[5][z[5][:,2]>0];self.assertTrue((buys[buys[:,0]==1,1]!=gold).all());self.assertEqual(np.count_nonzero(buys[:,0]==1),10)
        self.assertTrue((buys[buys[:,0]==21,1]==gold).all());self.assertTrue((z[5][z[5][:,2]<0,8]>=1).all());self.assertGreaterEqual(100000+z[5][:,5].cumsum().min(),0);self.assertTrue((buys[:,3]%100==0).all())


if __name__=='__main__':unittest.main()
