import unittest
import numpy as np
from research.market_relative_research import relative_features
from research.beta_residual_research import trailing_beta


class MarketRelativeTest(unittest.TestCase):
    def test_future_prices_do_not_change_current_feature_block(self):
        rng=np.random.default_rng(9);close=10*np.cumprod(1+rng.normal(0,.01,(250,4)),axis=0);vol=np.ones_like(close)
        first=relative_features(close,vol);close[181:]*=10;second=relative_features(close,vol)
        for x,y in zip(first,second):np.testing.assert_allclose(x[:181],y[:181],equal_nan=True)

    def test_known_linear_market_exposure_has_no_residual_vol(self):
        x=np.linspace(-.02,.03,180);r=np.column_stack([.001+2*x,-.002-.5*x]);beta,vol=trailing_beta(r,x,return_residual_vol=True)
        np.testing.assert_allclose(beta[-1],[2,-.5],atol=1e-6);np.testing.assert_allclose(vol[-1],0,atol=1e-8)


if __name__=='__main__':unittest.main()
