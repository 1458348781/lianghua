import unittest
import numpy as np
from research.window_agreement_research import agreement_order


class AgreementTest(unittest.TestCase):
    def test_single_model_favorite_is_not_a_consensus_candidate(self):
        expanding=np.array([1,2,50,32767]);rolling=np.array([80,3,60,1])
        selected=agreement_order(expanding,rolling,True)
        np.testing.assert_array_equal(selected,[1,2])
        self.assertIn(0,agreement_order(expanding,rolling,False))

    def test_absent_agreement_produces_cash_not_backfill(self):
        self.assertEqual(len(agreement_order(np.array([1,80]),np.array([80,1]),True)),0)


if __name__=='__main__':unittest.main()
