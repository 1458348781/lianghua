import unittest
import numpy as np
from research.nonlinear_factor_research import daily_sample_weights


class NonlinearFactorTests(unittest.TestCase):
    def test_each_training_date_has_equal_total_weight(self):
        counts=np.array([2,0,8]);w=daily_sample_weights(counts)
        self.assertEqual(len(w),10)
        self.assertAlmostEqual(w[:2].sum(),w[2:].sum())
        self.assertAlmostEqual(w.mean(),1)

    def test_empty_days_do_not_create_samples(self):
        self.assertEqual(len(daily_sample_weights([0,0])),0)


if __name__=='__main__':unittest.main()
