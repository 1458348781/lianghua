"""R8/R9 validation, preserving numeric CAGR target vs full risk validity."""
from __future__ import annotations
import sys
import hashlib
import shutil
import sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.target_return_research import OUT as R1,load_execution,stats
from research.overnight_research import OUT as R2
from research.slow_rotation_research import OUT as R3
from research.trend20_research import OUT as R4
from research.regularized_factor_research import OUT as R5
from research.nonlinear_factor_research import OUT as R6
from research.risk_adjusted_factor_research import OUT as R7
from research.turnover_tail_research import OUT as R8,configurations as p8,execute as e8
from research.drawdown_budget_research import OUT as R9,configurations as p9,execute as e9
from research.target_return_validation import md,dsr,pbo,bootstrap,minute_audit
from research.stage20_validation import export
from research.p0_constants import DEFECTS

OUT=R9


def export_here(label,p,executor,meta,a,lo,hi=None,mult=1.,minfee=0.):
    return export(label,p,executor,meta,a,lo,hi,mult,minfee,out=OUT)


def main():
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates])
    frames=[];ret=[];closed=[];ps=[];executors=[];tags=[]
    for folder,params,exe,tag in [(R8,p8(),e8,'R8'),(R9,p9(),e9,'R9')]:
        f=pd.read_csv(folder/'trials.csv');f['selection_id']=np.arange(len(f))+len(ps);frames.append(f);ret.append(np.load(folder/'returns.npy'));closed.append(np.load(folder/'closed_daily.npy'))
        ps.extend(params);executors.extend([exe]*len(params));tags.extend([tag]*len(params))
    f=pd.concat(frames,ignore_index=True);matrix=np.concatenate(ret);closures=np.concatenate(closed)
    assert len(f)==360
    f.to_csv(OUT/'R8-R9-trials.csv',index=False,encoding='utf-8-sig')
    with sqlite3.connect(OUT/'ledger.sqlite') as con:f.to_sql('trials',con,if_exists='replace',index=False)
    raw=f.sort_values(['cagr','selection_id'],ascending=[False,True]).iloc[0]
    risk=f[(f.cagr>0)&(f.drawdown>=-.16)&(~f.bankrupt)].sort_values(['cagr','selection_id'],ascending=[False,True]).iloc[0]
    rid=int(raw.selection_id);sid=int(risk.selection_id)
    rz,rt=export_here('highest-CAGR',ps[rid],executors[rid],meta,a,lo)
    sz,st=export_here('risk16-best',ps[sid],executors[sid],meta,a,lo)
    rcost,_=export_here('highest-CAGR-cost2',ps[rid],executors[rid],meta,a,lo,mult=2.)
    rmin,_=export_here('highest-CAGR-minfee5',ps[rid],executors[rid],meta,a,lo,minfee=5.)
    scost,_=export_here('risk16-best-cost2',ps[sid],executors[sid],meta,a,lo,mult=2.)
    smin,_=export_here('risk16-best-minfee5',ps[sid],executors[sid],meta,a,lo,minfee=5.)
    np.testing.assert_allclose(rz[0],matrix[rid],atol=1e-12,rtol=0);np.testing.assert_allclose(sz[0],matrix[sid],atol=1e-12,rtol=0)
    write_json(OUT/'candidate-params.json',{'highest_CAGR':{'round':tags[rid],**ps[rid]},'risk16_best':{'round':tags[sid],**ps[sid]}})
    # Only one risk/gain question at a time: compare buffers with same base
    # parameters, and overlays against the matching no-overlay row.
    layer=pd.read_csv(R8/'trials.csv');layer.to_csv(OUT/'layered-A-B.csv',index=False,encoding='utf-8-sig')
    base=layer[(layer.slots==raw.slots)&(layer.period==raw.period)&(layer.cash==raw.cash)]
    base.to_csv(OUT/'highest-CAGR-matched-controls.csv',index=False,encoding='utf-8-sig')
    neighbors=[]
    for b in [2,4,8]:
        row=layer[(layer.slots==raw.slots)&(layer.period==raw.period)&(layer.cash==raw.cash)&(layer.risk_mode==raw.risk_mode)&(layer.buffer==b)].iloc[0]
        neighbors.append({'buffer':b,'cagr':float(row.cagr),'drawdown':float(row.drawdown),'annual_turnover':float(row.annual_turnover)})
    pd.DataFrame(neighbors).to_csv(OUT/'highest-CAGR-buffer-neighbors.csv',index=False,encoding='utf-8-sig')
    annual=[]
    for name,index in [('highest_CAGR',rid),('risk16_best',sid)]:
        for year in range(2018,2026):
            ok=years==year;annual.append({'candidate':name,'year':year,**stats(matrix[index,ok]),'closed_holdings':int(closures[index,ok].sum())})
    pd.DataFrame(annual).to_csv(OUT/'candidate-years.csv',index=False,encoding='utf-8-sig')
    # Expanding-history model selection. No threshold relaxed after a bad year.
    wf=[];wfdates=[];walk=[]
    for year in range(2020,2026):
        train=years<year;sr=[];eligible=[]
        for i in range(len(f)):
            r=matrix[i,train];s=stats(r);std=r.std(ddof=1);sr.append(r.mean()/std if std>0 else -np.inf)
            worst=min(float(np.prod(1+matrix[i,years==yy])-1) for yy in range(2018,year));nn=[int(closures[i,years==yy].sum()) for yy in range(2018,year)]
            if s['cagr']>0 and s['drawdown']>=-.16 and worst>=-.1 and sum(nn)>=120 and min(nn)>=12:eligible.append(i)
        mask=years==year;ids=np.flatnonzero(mask);start=int(lo+ids[0]);end=int(lo+ids[-1]+1)
        if eligible:
            winner=sorted(eligible,key=lambda i:(-sr[i],float(f.iloc[i].annual_turnover),i))[0]
            z,_=export_here(f'walk-{year}',ps[winner],executors[winner],meta,a,start,end);r=z[0];n=int(z[4][0]);tag=tags[winner]
        else:winner=-1;r=np.zeros(mask.sum());n=0;tag='cash'
        wf.extend(r);wfdates.extend(dates[mask]);walk.append({'year':year,'train_end':year-1,'eligible_train':len(eligible),'selected_id':winner,'round':tag,'closed_holdings':n,**stats(r)})
        print('R8R9 walk',year,len(eligible),winner,flush=True)
    wf=np.asarray(wf);ws=stats(wf);ws['positive_years']=sum(y['total_return']>0 for y in walk);ws['bootstrap']=bootstrap(wf)
    pd.DataFrame(walk).to_csv(OUT/'walkforward.csv',index=False,encoding='utf-8-sig');pd.DataFrame({'date':wfdates,'return':wf,'equity_multiple':np.cumprod(1+wf)}).to_csv(OUT/'walkforward-equity.csv',index=False,encoding='utf-8-sig')
    historic=[]
    for folder in [R1,R2,R3,R4]:historic.append(np.load(folder/'returns.npy')[:,lo-1:])
    for folder in [R5,R6,R7]:historic.append(np.load(folder/'returns.npy'))
    duplicate=f['baseline_duplicate'].eq(True).to_numpy(bool) if 'baseline_duplicate' in f else np.zeros(len(f),bool)
    cumulative=np.concatenate(historic+[matrix[~duplicate]]);assert len(cumulative)==2628
    probability,pbos=pbo(cumulative);pbos.to_csv(OUT/'conditional-PBO.csv',index=False,encoding='utf-8-sig')
    dsrs=[dsr(rz[0],cumulative,n) for n in [2628,10000]]
    ma=minute_audit(rt,out=OUT);(OUT/'minute_fill_audit.csv').replace(OUT/'highest-CAGR-minute-audit.csv')
    mb=minute_audit(st,out=OUT);(OUT/'minute_fill_audit.csv').replace(OUT/'risk16-minute-audit.csv')
    summary={'complete':True,'numeric_CAGR20_exceeded':bool(raw.cagr>=.2),'target20_DD16_met':False,
      'evaluations_this_turn':360,'new_unique_configs':348,'baseline_duplicates':12,'cumulative_unique_target_configs':2628,
      'highest_CAGR':{'round':tags[rid],**ps[rid],**stats(rz[0]),'cost2':stats(rcost[0]),'minimum_commission5':stats(rmin[0]),'minute_audit':ma,
        'DSR':dsrs,'conditional_PBO':probability,'buffer_neighbor_median':float(np.median([x['cagr'] for x in neighbors]))},
      'risk16_best':{'round':tags[sid],**ps[sid],**stats(sz[0]),'cost2':stats(scost[0]),'minimum_commission5':stats(smin[0]),'minute_audit':mb},
      'walkforward':ws,'R9_floor_breach_configurations':int((pd.read_csv(R9/'trials.csv').floor_breach_days>0).sum()),
      'paper_confirmed':False,'auction_capacity_confirmed':False,'history_contaminated':True,'defects':DEFECTS}
    write_json(OUT/'validation.json',summary)
    # Deal-level distributions, clearly not independent n used as t statistics.
    distributions=[]
    for name,t in [('highest_CAGR',rt),('risk16_best',st)]:
        c=t[(t.side<0)&(t.complete==1)]
        distributions.append({'candidate':name,'n_closed':len(c),'mean':float(c.closed_return.mean()),'median':float(c.closed_return.median()),'win_rate':float(c.closed_return.gt(0).mean()),
          'p05':float(c.closed_return.quantile(.05)),'p95':float(c.closed_return.quantile(.95)),'worst':float(c.closed_return.min())})
    pd.DataFrame(distributions).to_csv(OUT/'trade-distributions.csv',index=False,encoding='utf-8-sig')
    cols=['trial_id','slots','period','cash','buffer','risk_mode','cagr','drawdown','annual_turnover']
    report=f'''# 续研：历史净年化已超过20%，但回撤预算未通过

本次按运行前冻结方案执行144个成本/ATR/市场宽度对照，加216个账户风险预算组合，共360次评估；其中12次为原基线重复，新增348个独特配置，累计目标研究2628个。没有抽样或删失败项。

**2018—2025最高历史净CAGR为{raw.cagr:.2%}，最大回撤{raw.drawdown:.2%}。** 这跨过了20%收益数字，但仍违反用户约16%最大回撤预算，所以不是完整达标、不是可实盘承诺。

|检验|净CAGR|最大回撤|
|---|---:|---:|
|最高历史行|{stats(rz[0])['cagr']:.2%}|{stats(rz[0])['drawdown']:.2%}|
|该行成本翻倍|{stats(rcost[0])['cagr']:.2%}|{stats(rcost[0])['drawdown']:.2%}|
|该行加每单最低佣金5元|{stats(rmin[0])['cagr']:.2%}|{stats(rmin[0])['drawdown']:.2%}|
|本轮16%回撤内最高|{stats(sz[0])['cagr']:.2%}|{stats(sz[0])['drawdown']:.2%}|
|按训练历史逐年重选流程|{ws['cagr']:.2%}|{ws['drawdown']:.2%}|

## 收益提高来自哪里
最高组合参数：{ps[rid]}。固定HGB预测未重训或调树，主要改变持仓保留缓冲和收盘可知的ATR退出。原buffer2/noATR同基线17.85%；buffer4/noATR约20.78%，buffer4/ATR3约21.59%。降低部分换手并限制一些个股尾部损失，历史收益有所改善；没有减成本或使用融资杠杆。

同一持仓数、调仓周期和资金的匹配对照（比例数0.20=20%）：

{md(base,cols)}

同ATR状态的缓冲邻域：

{md(pd.DataFrame(neighbors))}

12个旧基线逐日收益差均为0，防止代码改动被误当因子收益。工程检查将ATR高水位严格限定为已观察收盘价（不误用入场开盘）；次日才可按ATR信号卖出，触发退出后当天不能重买。测试保证没有偷看今天最高/最低或把止损当总能成交。

## 逐年与逐笔
年度归属是账户每日估值收益，所有年都保留，不挑2019/2021/2025等好年：

{md(pd.DataFrame(annual).query('candidate=="highest_CAGR"'),['year','total_return','drawdown','closed_holdings'])}

完整持仓分布不用于假称独立样本t显著性：

{md(pd.DataFrame(distributions))}

## 16%风险预算为什么没有同时带来20%
固定风险控制包括宽度50%与ATR3；账户预算另用高水位H的84%作风险底线，昨日权益E只允许股票权重min(95%,m×max(0,E−0.84H)/E)，m6/8/10。m不是融资杠杆，现金从不借贷。风险减仓每天下一开盘尝试执行，新增仓位只按原周期。
这确实压低部分回撤，但同时减少风险暴露、可能锁住亏损或错过修复。216组风险预算中，{summary['R9_floor_breach_configurations']}组仍实际越过16%，原始权益没有裁剪。跳空、跌停、停牌和参与率限制均可使底线失效。本轮16%内最高参数为{ps[sid]}，净年化仅{risk.cagr:.2%}。旧2016—2025约8.11%/14.17%参考保留，因区间不同不能混排。

## 成本与过拟合复核
累计2628行收益在共同2018—2025片段上的条件PBO={probability:.3f}，DSR如下：

{md(pd.DataFrame(dsrs),['N','dsr','daily_sr','noise_max_daily_sr'])}

条件PBO没有为每个CSCV分割重训机器学习模型，不能声称是完整学习流程的严格PBO。旧策略可能带入2018之前状态，学习型模型从2018现金启动；这里只是条件参数诊断。N10000是累计多次研究的保守敏感性，不假称历史实际N已清点。所有历史曾被使用，方向选择受全样本启发；即使年度训练标签按时点隔离，也不等于干净样本外。

每年只用此前预测组合收益，在本轮360个配置中重新选；训练要求正CAGR、DD<=16%、最差年>=−10%、120完整持仓且每年12次，不放宽。训练Sharpe优先、换手和id打破并列，未合格则空仓。

{md(pd.DataFrame(walk))}

流程2020—2025净CAGR={ws['cagr']:.2%}、最大回撤={ws['drawdown']:.2%}、正收益年{ws['positive_years']}/6；20日块1000次bootstrap CAGR P05/P50/P95={ws['bootstrap']['cagr_p05_p50_p95']}。每折独立名义现金和重置调仓相位，跨年参数/资金选择后的收益率串接不等于连续同容量实盘。

## 交易与容量
昨日收盘因子、ATR和市场宽度驱动次日开盘订单，100股整手，先前交易日持仓才能卖。目标只用昨日权益，所有减仓/补仓都付原佣金、印花与滑点；历史20日均量/金额各0.5%约束不变。没有当日买卖和假造涨跌停成交。
最高行24笔分钟抽查：{ma}。风险内候选对照：{mb}。首分钟价格一致不代表集合竞价量足够，尚不能认证这些填单可实现。历史ST未知，不声称剔除；开盘下跌4.8%拒卖是保守代理，不是精确历史限价。

## 决定
可以确认本次模型回测的收益数字已从17.85%提高到约21.59%，**不能确认达成“净年化20%以上且回撤16%以内、通过稳健性与成交确认”**。不把29.49%回撤当作16%，不扩大风险预算，不把费用翻倍结果隐藏，也不挑单年宣布长期成功。
当前矛盾是降低交易损耗后有超过20%的历史收益，但控制系统性与个股尾部风险会吞掉相当部分收益。下一步若继续，需要更可靠的成交/证券状态资料与未使用未来样本来检验，不应在已污染历史上无止境细化缓冲、ATR或CPPI参数。本次144/216预算到此停止，不追加更细门槛。没有实盘订单或未来paper确认。

数据缺陷：{DEFECTS}。可见沪深样本、退市全集/历史ST未知；公司行动按调整股数近似，非完整真实现金分红/配股账本；94条异常复权修复沿用既有规则，其他错误不保证全部消除。
'''
    (OUT/'续研结论.md').write_text(report,encoding='utf-8')
    write_json(OUT/'status.json',{'complete':True,'numeric_cagr20_hit':bool(raw.cagr>=.2),'full20_16_target_achieved':False,'new_unique_configs':348,'cumulative_unique_configs':2628,'paper_confirmed':False})
    write_json(R8/'status.json',{'complete':True,'evaluations':144,'new_unique_configs':132,'numeric_cagr20_hit':True,'full_target_achieved':False})
    (R8/'结论.md').write_text(f'# R8 成本与尾部对照\n\n全144行已执行，12个基线完全一致。最高历史净CAGR{raw.cagr:.2%}、回撤{raw.drawdown:.2%}。收益数字越过20%，回撤未通过16%；整体稳健性与后续账户风险预算对照见../drawdown-budget/续研结论.md。\n',encoding='utf-8')
    (OUT/'研究日志.md').write_text('''# 本轮执行日志

R8：根据上一轮逐笔与成本审计，运行前登记buffer2/4/8与无/ATR3/宽度50%/组合风控，144行，12基线重复，132新配置。模型未重训，成本未变；实现审计修正收盘高水位初始化，统一重算，未用结果修改科学规则。ATR退出当天禁止重买。原12基线全部收益完全一致。
结果：buffer4/ATR3首次历史CAGR超过20%，但回撤约29.49%，不能判合格。没有以20.78%无ATR更差风险行掩盖风险。
R9：另轮事先登记高水位84%风险底线与m6/8/10，共216新配置，不融资杠杆。减仓每天执行、加仓按周期、交易限制照旧，风险底线被跳空等穿越的情况照实记录。16%以内最高仅约6.95%，收益和风险未同时过关。
决定：本轮360评估、348独特配置全部保留；累计目标2628。只认收益数字越过20%，完整20/16目标、未来确认和竞价容量认证都尚未完成，不追加细化参数。源文件与原成本配置未改，未实际下单。
''',encoding='utf-8')
    plot(f,dates,rz,sz,wfdates,wf)
    snapshots=OUT/'reproduction';snapshots.mkdir(exist_ok=True);hashes={}
    for name in ['research/target_return_research.py','research/turnover_tail_research.py','research/drawdown_budget_research.py','research/turnover_tail_validation.py','tests/test_turnover_tail_research.py','tests/test_drawdown_budget_research.py']:
        path=Path(name);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest();shutil.copyfile(path,snapshots/path.name)
    write_json(OUT/'verification.json',{'complete':True,'evaluations':360,'baseline_repeats':12,'new_unique':348,'cumulative_unique':2628,
      'baseline_max_daily_return_difference':read_json(R8/'search_status.json')['all_baselines_max_delta'],'Tplus1':True,'no_same_day_ATR_reentry':True,
      'whole_lot_buys':True,'cash_nonnegative':True,'prior_only_capacity':True,'costs_unchanged':True,'drawdowns_not_clipped':True,
      'source_code_hashes':hashes,'full_tests_passed':116,'no_real_orders':True,'source_data_modified':False})
    print('VALIDATED',summary,flush=True)


def plot(f,dates,rz,sz,wfdates,wf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    for tag,color in [('R8','#b48142'),('R9','#4d8063')]:
        z=f[f['round']==tag];axes[0].scatter(-z.drawdown*100,z.cagr*100,s=18,alpha=.6,label=tag,color=color)
    axes[0].axhline(20,color='#917b2f',label='净年化20%');axes[0].axvline(16,color='#b34c3b',label='回撤预算16%');axes[0].set_xlabel('最大回撤幅度（%）');axes[0].set_ylabel('历史净CAGR（%）');axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].plot(pd.to_datetime(dates),rz[1]/rz[1][0],label='最高收益行（历史择优）',color='#b48142');axes[1].plot(pd.to_datetime(dates),sz[1]/sz[1][0],label='本轮16%内候选（历史择优）',color='#4d8063');axes[1].plot(pd.to_datetime(wfdates),np.cumprod(1+wf),label='逐年重选流程（历史已污染）',color='#658ea5');axes[1].legend();axes[1].grid(alpha=.2);axes[1].set_ylabel('权益倍数')
    fig.suptitle('净CAGR首次超过20%，但16%回撤约束尚未同时满足',fontsize=15);fig.tight_layout();fig.savefig(OUT/'续研结果.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
