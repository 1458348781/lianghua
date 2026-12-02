"""Enumerate every within-layer combination before any performance selection."""
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import write_json
from research.p0_constants import DEFECTS

out=Path('reports/iter-v2/grid-plan')
layers={
 'L2A':{'max_positions':[1,2,3,4,6],'hold_days':[1,2,3,4,5,6,8,10],
         'weight':['equal_full','fixed_20pct','inverse_volatility'],'compound':[True,False]},
 'L2B':{'board_count':[[1,1],[2,2],[3,99]],'days_since_last_limit_up':[[1,5],[6,20],[21,60],[61,999]],
         'amount_pct60':[[0,.3],[.3,.6],[.6,1]],'dist_high250':[[-1,-.3],[-.3,-.1],[-.1,0]],
         'atr20_pct':[[0,.04],[.04,.06],[.06,1]]},
 'L2C':{'open_gap':[[0,3],[0,5],[1,4],[2,6],[0,None]],'breakout_pct':[0,1,2.4,4,6],
         'day2_max_pct_chg':[6,9.1,None]},
 'L2D':{'stop':['none','fixed_2pct','fixed_5pct','atr_1','atr_2','atr_3'],
         'take_profit':['none','protect_8_to_2','partial_third_at_2atr']}}
counts={}
for name,space in layers.items():
 rows=[dict(zip(space,values)) for values in itertools.product(*space.values())]
 counts[name]=len(rows)
 write_json(out/(name+'.json'),{'enumeration':'full_cartesian_within_layer_no_sampling','count':len(rows),'space':space,'combinations':rows,'defects':DEFECTS})
per_direction=30+4*counts['L2A']+2*counts['L2B']+2*counts['L2C']+2*counts['L2D']
write_json(out/'budget.json',{'status':'plan_only_no_backtests_started','layer_counts':counts,
 'top_level_parent_limits':{'L2A':4,'L2B':2,'L2C':2,'L2D':2},'per_direction_max':per_direction,
 'three_directions_max':3*per_direction,'total_backtest_cap':20000,'remaining_validation_and_walkforward_budget':20000-3*per_direction,
 'note':'原表档位乘积优先：L2A240、L2B324、L2C75、L2D18；层内全枚举，层间有限候选传递。持有期按最新确认的原表8档，不另加7/9；若需改为空间1至10须运行前重新登记。走步每折重新选参，正式启动前核算预算，不能为凑预算抽样。DSR累计实际试验数与有效行为数均登记，失败及破产组也计入试验次数。',
 'defects':DEFECTS})
print(counts,'per_direction',per_direction,'three_directions',3*per_direction)
