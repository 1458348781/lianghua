import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.gap_breakout_diagnosis import bin_gap,bh_fdr,difference,cell_stats,LABELS


class GapBreakoutDiagnosisTests(unittest.TestCase):
    def test_fixed_22_boundaries_include_ten_in_last_internal_bin(self):
        self.assertEqual(len(LABELS),22)
        actual=bin_gap([-10.001,-10,-9,-.001,0,9,10,10.001])
        np.testing.assert_array_equal(actual,[0,1,2,10,11,20,20,21])

    def test_bh_corrects_entire_family_without_dropping_large_p(self):
        actual=bh_fdr([.01,.04,.03,.8])
        np.testing.assert_allclose(actual,[.04,.053333333333,.053333333333,.8])
        family=np.ones(44);family[0]=.002
        self.assertAlmostEqual(bh_fdr(family)[0],.088)

    def test_same_day_replication_does_not_inflate_cluster_difference_t(self):
        days=['2020-01-02','2020-01-03','2020-01-06','2020-01-07']
        f=pd.DataFrame({'t2_date':days*2,'breakout_tag':[True]*4+[False]*4,
                        'net_return':[.01,.03,.02,.05,0,.01,-.01,.02]})
        a=difference(f,days,'net_return');b=difference(f.loc[f.index.repeat(20)],days,'net_return')
        self.assertAlmostEqual(a['difference'],b['difference'])
        self.assertAlmostEqual(a['t_cluster'],b['t_cluster'])

    def test_too_few_events_cannot_be_marked_sufficient(self):
        f=pd.DataFrame({'t2_date':['2020-01-02']*60,'net_return':np.linspace(.01,.05,60),
                        'excess_return':np.linspace(.005,.025,60),'locked_up':False})
        r=cell_stats(f,['2020-01-02'])
        self.assertFalse(r['sufficient'])
        self.assertEqual(r['status'],'证据不足')
        self.assertEqual(r['p_one_sided'],1.)
