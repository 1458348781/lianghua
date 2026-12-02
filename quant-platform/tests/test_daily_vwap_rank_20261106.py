import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from research.daily_vwap_rank_20261106 import vwap_features,rank_new_features
from research.nonlinear_factor_research import MODEL


class DailyVWAPTest(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(52);raw=10+rng.uniform(0,1,(50,4));af=np.full(raw.shape,3.);cl=raw*af;hi=(raw+.5)*af;lo=(raw-.5)*af;vol=rng.uniform(1e6,2e6,raw.shape);amount=(raw+rng.uniform(-.2,.2,raw.shape))*vol
        return cl,hi,lo,amount,vol,cl*.99,raw*.99

    def test_adjusted_ohlc_and_vwap_share_scale_invariance(self):
        data=self.fixture();one=vwap_features(*data)[0];changed=list(data)
        for i in [0,1,2,5]:changed[i]=changed[i]*7
        two=vwap_features(*changed)[0]
        for x,y in zip(one,two):np.testing.assert_allclose(x,y,equal_nan=True,rtol=1e-10,atol=1e-10)

    def test_future_inputs_cannot_change_past_feature_values(self):
        data=list(self.fixture());one=vwap_features(*data)[0]
        for i in range(len(data)):data[i]=data[i].copy();data[i][35:]*=11
        two=vwap_features(*data)[0]
        for x,y in zip(one,two):np.testing.assert_allclose(x[:35],y[:35],equal_nan=True)

    def test_missing_new_features_preserve_original_pool_and_native_model_fit(self):
        values=[np.array([[1.,np.nan,3.],[np.nan,2.,1.]]) for _ in range(4)];valid=np.ones((2,3),bool);extra=rank_new_features(values,valid)
        self.assertTrue(np.isnan(extra[0,1]).all());np.testing.assert_array_equal(valid,np.ones((2,3),bool))
        X=np.tile(np.array([[0.,np.nan],[1.,1.],[2.,np.nan],[3.,2.]]),(100,1));y=np.tile(np.array([0.,1.,2.,3.]),100);model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y);self.assertTrue(np.isfinite(model.predict(X)).all())


if __name__=='__main__':unittest.main()
