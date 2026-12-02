import unittest
import numpy as np
from research.staggered_research import aggregate_capacity
from research.continuation_walkforward import choose


class StaggeredCapacityTests(unittest.TestCase):
    def test_joint_capacity_does_not_net_opposite_sleeve_orders(self):
        trades=np.zeros((2,10));trades[:,0]=1;trades[:,1]=0;trades[:,2]=[1,-1];trades[:,3]=40;trades[:,4]=10
        a={'volume20':np.full((3,1),10000.),'amount20':np.full((3,1),1e9)}
        self.assertEqual(aggregate_capacity(trades,a),1)
        np.testing.assert_array_equal(aggregate_capacity(trades,a,0,3,daily=True),[0,1,0])

    def test_annual_selection_uses_only_past_capacity_events(self):
        dates=np.array([f'{y}-01-{d:02d}' for y in [2018,2019,2020] for d in range(1,21)])
        ret=np.full((2,60),.001);closed=np.full((2,60),4);capacity=np.zeros((2,60))
        self.assertEqual(choose(ret,closed,dates,np.zeros(2),2020,capacity),0)
        capacity[0,40:]=1
        self.assertEqual(choose(ret,closed,dates,np.zeros(2),2020,capacity),0)
        capacity[0,0]=1
        self.assertEqual(choose(ret,closed,dates,np.zeros(2),2020,capacity),1)


if __name__=='__main__':unittest.main()
