import unittest
import numpy as np
from research.year_delete_ensemble_20261106 import percentiles,median_order,training_mask
from research.regularized_factor_research import purge_cutoff


class YearDeleteEnsembleTest(unittest.TestCase):
    def test_component_order_and_component_names_do_not_change_median(self):
        ids=np.array([0,2,4,7]);values=np.array([[.2,.9,.4,.7],[.4,.8,.1,.6],[.3,.7,.2,.8]])
        np.testing.assert_array_equal(median_order(values,ids),median_order(values[[2,0,1]],ids))
        np.testing.assert_array_equal(median_order(np.full((2,4),.5),ids),ids)

    def test_daily_rank_normalization_uses_only_known_daily_predictions(self):
        p=percentiles([20.,20.,-3.,80.]);np.testing.assert_allclose(p,[.5,.5,.125,.875])
        np.testing.assert_array_equal(percentiles([1.]),[.5])

    def test_deleted_signal_year_and_future_target_cannot_enter_training(self):
        boundary=400;stop=purge_cutoff(boundary,60);target=np.ones((450,2));years=np.full(450,2017);years[:200]=2016
        selected=training_mask(target,years,stop,2016);self.assertFalse(selected[:200].any());self.assertTrue(selected[200:].all())
        changed=target.copy();changed[stop:]=np.nan
        np.testing.assert_array_equal(training_mask(changed,years,stop,2016),selected)
        self.assertLess((stop-1)+61,boundary)


if __name__=='__main__':unittest.main()
