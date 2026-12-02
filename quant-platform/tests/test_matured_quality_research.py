import unittest
import numpy as np
from research.matured_quality_research import quality_gate


class MaturedQualityTest(unittest.TestCase):
    def test_current_and_unmatured_forecasts_cannot_change_gate(self):
        rng=np.random.default_rng(8);ic=.02+rng.normal(0,.03,200)
        gate,mean,t=quality_gate(ic);changed=ic.copy();changed[80:]=-100
        # At signal100, most recent knowable prediction is signal79 (exit100).
        other=quality_gate(changed)
        np.testing.assert_array_equal(other[0][:101],gate[:101])
        np.testing.assert_allclose(other[1][:101],mean[:101],equal_nan=True)
        np.testing.assert_allclose(other[2][:101],t[:101],equal_nan=True)

    def test_zero_or_missing_quality_never_permits_trade(self):
        self.assertFalse(quality_gate(np.zeros(200))[0].any())
        self.assertFalse(quality_gate(np.full(200,np.nan))[0].any())
        self.assertFalse(quality_gate(np.full(200,-.1))[0].any())


if __name__=='__main__':unittest.main()
