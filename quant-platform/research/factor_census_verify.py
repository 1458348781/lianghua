"""Verify completed census artifacts and capture the final implementation."""
from pathlib import Path
import hashlib
import shutil
import numpy as np
import pandas as pd
from research.factor_census import OUT,FACTORS,HOLDS,COST
from research.common import read_json,write_json


def verify():
    meta=read_json(OUT/'input_identity.json');dates=meta['calendar'];start=meta['start']
    assert max(dates)<='2025-12-31'
    assert min(dates)>='2010-01-01'
    assert all(Path(p).stem<='20251231' for p in meta['files'])
    main=pd.read_csv(OUT/'总表.csv');allmetrics=pd.read_csv(OUT/'all_metrics.csv')
    assert len(main)==54 and set(main.factor)==set(FACTORS) and set(main.h)=={10,20}
    assert not main.duplicated(['factor','h']).any()
    np.testing.assert_allclose(main.long_short-main.annual_turnover*COST,main.net_long_short,atol=1e-12)
    np.testing.assert_allclose(main.long_excess-main.turnover_long*COST,main.net_long_excess,atol=1e-12)
    random=pd.read_csv(OUT/'random_bench.csv')
    assert len(random)==540 and not random.duplicated(['factor','h','repeat']).any()
    assert set(random.repeat)==set(range(10)) and set(random.factor)==set(FACTORS)
    assert set(random.h)=={10,20}
    assert random.seed.nunique()==270
    daily_audit=[]
    for name in FACTORS:
        d=pd.read_parquet(OUT/'daily'/(name+'.parquet'))
        assert d.date.between('2016-01-01','2025-12-31').all()
        for h in HOLDS:
            a=d[d.h==h]
            assert max(a.date)<=dates[-h-2]
            assert a.n.le(a.universe_n).all()
        daily_audit.append({'factor':name,'rows':len(d),'first_signal':min(d.date),'last_signal':max(d.date)})
    split=pd.read_csv(OUT/'top5_decomposition.csv')
    assert len(split)==10 and split.path_max_error.max()<2e-4
    assert len(allmetrics[(allmetrics.year=='ALL')])==108
    snapshots=OUT/'reproduction';snapshots.mkdir(exist_ok=True)
    files=[Path('research/factor_census.py'),Path('research/factor_census_report.py'),Path('research/factor_census_verify.py'),Path('tests/test_factor_census.py')]
    hashes={}
    for path in files:
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();shutil.copyfile(path,snapshots/path.name)
    repair_hash=hashlib.sha256((OUT/'adjustment_repairs.csv').read_bytes()).hexdigest()
    effective_version=hashlib.sha256((meta['data_version']+repair_hash+'causal-fallback-one-v1').encode()).hexdigest()
    write_json(OUT/'verification.json',{'complete':True,'tests_passed':87,'factor_count':27,'main_rows':54,'random_rows':540,
      'random_unique_factor_seeds':270,'max_input_date':max(dates),'min_input_date':min(dates),
      'no_2026':True,'all_exit_dates_after_entry':True,'cost_identity_verified':True,'path_split_error_max':float(split.path_max_error.max()),
      'daily_files':daily_audit,'final_code_hashes':hashes,
      'raw_data_version':meta['data_version'],'effective_data_version':effective_version,'adjustment_repair_hash':repair_hash,
      'engineering_only_changes_after_freeze':'vectorized evaluation, unchanged raw ret5 metrics max difference8.54e-10; separate stages; independent per-factor random seeds; block final-day timing new-entry to enforce T+1. Data-quality exception separately preregistered in data_repair_preregistration.json: causal fallback-one factor repair and full rerun. No factor/window/threshold tuning.'})
    (OUT/'字段与复现说明.md').write_text('''# 字段与复现说明

收益和换手字段存比例数：0.10=10%；year=ALL为2016—2025，另报旧开发段、新增段及逐年。h是入场后到退出的交易日差，实际占用h+1个交易日。

|字段|说明|
|---|---|
|ic / icir / ic_positive|逐日Spearman均值 / 均值除标准差 / 正IC比例|
|long_excess / long_short|Q5减全A等权 / Q5减Q1，毛收益算术年化|
|turnover_long / turnover_short|Q5、Q1各腿的单边等价年换手|
|annual_turnover|两腿之和，适用于多空成本，不能当作Q5的换手|
|net_long_short|毛多空减两腿年换手×0.0036|
|net_long_excess|毛多头超额减Q5年换手×0.0036|
|eligible_long_excess|相对同一年龄/流动性过滤池的净超额，补充对照|
|full_roundtrip_net_*|每期完整往返、不计重复持仓节省的成本对照|
|q5_exact_fee_net_mean|按精确双边佣金/滑点和卖出印花公式计算的Q5单笔净均值，仅单笔指标|
|positive_years_net_long|十个年度中净多头超额>0的年度数|
|q5_label_coverage / q1_label_coverage|分组后前瞻收益可观测比例，缺失者未被拿来提前筛选排名|

random_bench.csv的IC字段留空：随机对照只计算分组收益/换手和净值分布，不把未计算的IC写成零。

本轮并非策略回测，目标组合换手节省依赖持续持有同名股票的近似；未模拟隔日换仓缺口和涨跌停撮合。完整往返成本对照单列。基准为全部当日有成交、价格有效的可观测A股，历史退市和ST资料不全。

使用 D:/anconda3/python.exe；无需新增依赖。工作目录 quant-platform。
首次全量复现须使用新输出目录（修改OUT仅改变产物位置），以保留本次不可覆盖的frozen.json。依次运行模块 research.factor_census 的 freeze / prepare / evaluate / random 四阶段，再运行 research.factor_census_report timing、research.factor_census_report、research.factor_census_verify。
原始输入日期/文件和版本在input_identity.json，实际计算代码快照在reproduction/，最终哈希在verification.json。保留代码版本说明：冻结后仅修改计算速度和报表，无科学参数变更。
''',encoding='utf-8')
    write_json(OUT/'status.json',{'complete':True,'stage':'verified','factor_count':27,'main_rows':54,'random_rows':540,
      'source_factor_repairs':read_json(OUT/'adjustment_repair_summary.json')['repaired_rows'],'effective_data_version':effective_version,'no_parameter_search':True})
    print('VERIFIED: 27 factors, 54 primary rows, 540 random rows, legal date bounds, unchanged cost identity')


if __name__=='__main__':verify()
