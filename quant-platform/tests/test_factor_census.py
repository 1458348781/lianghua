import unittest
import numpy as np
import pandas as pd
from research.factor_census import rsrs,groups_for,turnover,features,labels,validated_adjustment
from research.factor_census_report import timing_account,split_paths


class FactorCensusTests(unittest.TestCase):
    def test_rsrs_with_intercept(self):
        low=np.linspace(5,40,90)
        b,z,_,r2=rsrs(low,3+1.7*low,n=18,m=25)
        np.testing.assert_allclose(b.dropna(),1.7,atol=1e-9)
        np.testing.assert_allclose(r2.dropna(),1,atol=1e-9)

    def test_feature_future_not_used(self):
        n=300;t=np.arange(n)
        g=pd.DataFrame({'open':10+t*.01,'close':10.1+t*.01,'high':10.4+t*.01,
           'low':9.8+t*.01,'adj_factor':1.,'vol':1e6+t,'amount':1e7+t})
        a=features(g);g.loc[280:,'close']*=4;b=features(g)
        for name in a:
            np.testing.assert_allclose(np.asarray(a[name])[:280],np.asarray(b[name])[:280],equal_nan=True)

    def test_groups_do_not_use_future(self):
        g=groups_for(np.arange(10.),np.ones(10,bool))
        np.testing.assert_array_equal(g,[1,1,2,2,3,3,4,4,5,5])

    def test_random_shuffles_values_preserving_ties(self):
        x=np.array([0,0,0,0,0,1,1,1,1,1.])
        shuffled=np.random.default_rng(7).permutation(x)
        expected=np.zeros(10,dtype='int8');expected[np.argsort(shuffled,kind='stable')]=np.arange(10)*5//10+1
        actual=groups_for(x,np.ones(10,bool),np.random.default_rng(7))
        np.testing.assert_array_equal(actual,expected)

    def test_turnover_accounts_drift_and_leg(self):
        old=np.array([5,5,0,0]);new=np.array([5,5,0,0])
        self.assertAlmostEqual(turnover(old,new,np.ones(4),5),0)
        self.assertAlmostEqual(turnover(old,new,np.array([3,1,1,1]),5),.25)
        self.assertAlmostEqual(turnover(old,np.array([0,0,5,5]),np.ones(4),5),1)

    def test_horizon_is_next_open_to_later_close(self):
        meta={'start':1,'shape':[8,1]}
        m={'open':np.arange(1,9,dtype=float).reshape(-1,1),'close':np.arange(11,19,dtype=float).reshape(-1,1),'vol':np.ones((8,1))}
        r=labels(meta,m,2)
        self.assertAlmostEqual(float(r[0,0]),15/3-1)
        self.assertTrue(np.isnan(r[-1,0]))

    def test_overnight_share_absolute_denominator(self):
        n=80;t=np.arange(n)
        c=10.*(1.01**t);o=c/1.02
        g=pd.DataFrame({'open':o,'close':c,'high':c*1.01,'low':o*.99,'adj_factor':1.,'vol':1e6,'amount':1e7})
        f=features(g)
        v=f['overnight_mean_20'].iloc[-1];u=f['intraday_mean_20'].iloc[-1]
        self.assertAlmostEqual(f['overnight_share'].iloc[-1],v/(abs(v)+abs(u)))
        self.assertLess(f['overnight_share'].iloc[-1],0)

    def test_timing_does_not_buy_then_liquidate_last_day(self):
        op=np.ones(5);cl=np.ones(5)
        _,_,to=timing_account(op,cl,np.array([0,0,0,1,1]),1)
        self.assertEqual(to.sum(),0)

    def test_intraday_overnight_product_matches_horizon(self):
        meta={'start':1,'shape':[9,2]}
        o=np.arange(10,28,dtype='float32').reshape(9,2);c=o+1
        m={'open':o,'close':c,'vol':np.ones_like(c)}
        a,b=split_paths(m,meta,2);total=labels(meta,m,2)
        ok=np.isfinite(total)
        np.testing.assert_allclose(((1+a)*(1+b)-1)[ok],total[ok],atol=1e-6)

    def test_exact_fallback_one_repaired_causally(self):
        f=pd.DataFrame({'adj_factor':[4.844,1.,4.844], 'close':[3.92,3.92,3.8],'pre_close':[4.,3.92,3.92]})
        a,mask=validated_adjustment(f)
        np.testing.assert_allclose(a,[4.844,4.844,4.844]);self.assertEqual(mask.tolist(),[False,True,False])
        f.loc[2,'adj_factor']=100
        b,_=validated_adjustment(f)
        np.testing.assert_allclose(a[:2],b[:2])

    def test_supported_reverse_action_not_overwritten(self):
        f=pd.DataFrame({'adj_factor':[2.,1.],'close':[5.,10.],'pre_close':[5.,10.]})
        a,mask=validated_adjustment(f)
        np.testing.assert_allclose(a,[2.,1.]);self.assertFalse(mask.any())


if __name__=='__main__':unittest.main()
