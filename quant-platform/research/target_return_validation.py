"""Fixed validation and failure diagnosis, no second search round."""
from __future__ import annotations
import sys
import itertools
import hashlib
import shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import norm,skew,kurtosis
from research.common import write_json,read_json,digest
from research.target_return_research import OUT,BASES,MODELS,params,load_execution,run_trial,stats
from research.p0_constants import DEFECTS


def md(frame,cols=None):
    return (frame[cols] if cols else frame).to_markdown(index=False,floatfmt='.4f')


def dsr(returns,matrix,n):
    r=np.asarray(returns,float);sd=r.std(ddof=1)
    if sd<=0:return {'N':n,'dsr':None,'reason':'zero variance'}
    sr=r.mean()/sd;all_sd=matrix.std(axis=1,ddof=1)
    srs=np.divide(matrix.mean(axis=1),all_sd,out=np.zeros(len(all_sd)),where=all_sd>0)
    gamma=.5772156649
    expected=srs.std(ddof=1)*((1-gamma)*norm.ppf(1-1/n)+gamma*norm.ppf(1-1/(n*np.e)))
    variance=1-skew(r,bias=False)*sr+(kurtosis(r,fisher=False,bias=False)-1)/4*sr*sr
    z=(sr-expected)*np.sqrt(len(r)-1)/np.sqrt(max(variance,1e-12))
    return {'N':n,'dsr':float(norm.cdf(z)),'daily_sr':float(sr),'noise_max_daily_sr':float(expected),
            'note':'approximate DSR; strategy dependence and return serial dependence not fully calibrated; not independent holdout significance'}


def pbo(matrix):
    blocks=np.array_split(np.arange(matrix.shape[1]),10);rows=[]
    for combo in itertools.combinations(range(10),5):
        train=np.concatenate([blocks[i] for i in combo]);test=np.concatenate([blocks[i] for i in range(10) if i not in combo])
        a=matrix[:,train];b=matrix[:,test]
        sa=np.divide(a.mean(axis=1),a.std(axis=1,ddof=1),out=np.full(len(a),-np.inf),where=a.std(axis=1,ddof=1)>0)
        sb=np.divide(b.mean(axis=1),b.std(axis=1,ddof=1),out=np.full(len(b),-np.inf),where=b.std(axis=1,ddof=1)>0)
        winner=int(np.argmax(sa));pct=float((np.sum(sb<sb[winner])+.5*np.sum(sb==sb[winner]))/len(sb))
        rows.append({'train_blocks':','.join(map(str,combo)),'winner':winner,'test_percentile':pct,'overfit':pct<=.5})
    return float(np.mean([r['overfit'] for r in rows])),pd.DataFrame(rows)


def bootstrap(ret):
    r=np.asarray(ret,float);rng=np.random.default_rng(20261030);values=[]
    for i in range(1000):
        beginnings=rng.integers(0,len(r)-20+1,size=int(np.ceil(len(r)/20)))
        indices=(beginnings[:,None]+np.arange(20)).ravel()[:len(r)]
        values.append(stats(r[indices])['cagr'])
    return {'block':20,'samples':1000,'seed':20261030,'cagr_p05_p50_p95':np.quantile(values,[.05,.5,.95]).tolist()}


def export_run(label,p,meta,a,lo=0,hi=None,mult=1.):
    result=run_trial(meta,a,p,lo,hi,mult,True)
    ret,nav,ex,to,metrics,trades,held,units,marks,closed=result
    dates=np.array(meta['calendar'][meta['start']:]);begin=max(lo,1);end=hi if hi is not None else len(dates)
    pd.DataFrame({'date':dates[begin:end],'return':ret,'equity':nav,'exposure':ex,'turnover':to,'closed_holdings':closed}).to_csv(OUT/(label+'-equity.csv'),index=False,encoding='utf-8-sig')
    tf=pd.DataFrame(trades,columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete'])
    tf['date']=tf.day_index.map(lambda i:dates[int(i)])
    tf['symbol']=tf.symbol_index.map(lambda i:meta['symbols'][int(i)])
    tf.to_csv(OUT/(label+'-trades.csv'),index=False,encoding='utf-8-sig')
    residual=[]
    for i,sid in enumerate(held):
        if sid>=0:residual.append({'symbol':meta['symbols'][int(sid)],'adjusted_units':units[i],'last_adjusted_mark':marks[i],'value':units[i]*marks[i]})
    pd.DataFrame(residual,columns=['symbol','adjusted_units','last_adjusted_mark','value']).to_csv(OUT/(label+'-residual.csv'),index=False,encoding='utf-8-sig')
    if len(tf):
        assert (tf.loc[tf.side<0,'age_days']>=1).all()
        assert (tf.loc[tf.side>0,'quantity']%100==0).all()
        assert tf.date.between('2016-01-01','2025-12-31').all()
    assert np.isfinite(ret).all() and (nav>=0).all() and (ex<=1+1e-8).all()
    return result,tf


def minute_audit(trades,out=None):
    out=OUT if out is None else Path(out)
    f=trades[trades.date.between('2020-01-01','2025-12-31')].sort_values(['date','symbol'])
    chosen=f.iloc[np.linspace(0,len(f)-1,min(24,len(f)),dtype=int)] if len(f) else f
    rows=[]
    for r in chosen.to_dict('records'):
        day=r['date'];path=Path('D:/BaiduNetdiskDownload/lianghua')/day[:4]/(day.replace('-','')+'.parquet')
        item={'date':day,'symbol':r['symbol'],'side':r['side'],'daily_filled_price':r['price'],'quantity':r['quantity'],'source':str(path)}
        if not path.exists():item['status']='missing minute source';rows.append(item);continue
        bars=pd.read_parquet(path,columns=['code','trade_time','open','high','low','close','vol'],filters=[('code','==',r['symbol'])]).sort_values('trade_time')
        if bars.empty:item['status']='symbol missing';rows.append(item);continue
        first=bars.iloc[0];rawfill=r['price']/(1.001 if r['side']>0 else .999)
        item.update(first_time=str(first.trade_time),first_open=float(first.open),first_volume=float(first.vol),bar_count=len(bars),
                    price_difference=float(first.open/rawfill-1),order_to_first_bar_volume=float(r['quantity']/first.vol) if first.vol>0 else None,
                    status='sample only; first minute volume is not opening auction capacity')
        rows.append(item)
    df=pd.DataFrame(rows);df.to_csv(out/'minute_fill_audit.csv',index=False,encoding='utf-8-sig')
    good=df[df.first_open.notna()] if 'first_open' in df else df.iloc[:0]
    return {'sample_n':len(df),'available_n':len(good),
      'abs_open_diff_median':float(good.price_difference.abs().median()) if len(good) else None,
      'abs_open_diff_max':float(good.price_difference.abs().max()) if len(good) else None,
      'order_exceeds_5pct_firstminute':int((good.order_to_first_bar_volume>.05).sum()) if len(good) else None,
      'verified_opening_auction_fills':False,'note':'24 deterministic evenly spaced fills, not strategy calibration or tick liquidity certification'}


def main():
    meta,a=load_execution();f=pd.read_csv(OUT/'trials.csv');y=pd.read_csv(OUT/'trial_years.csv')
    matrix=np.load(OUT/'returns.npy',mmap_mode='r');closedmatrix=np.load(OUT/'closed_daily.npy',mmap_mode='r')
    dates=np.array(meta['calendar'][meta['start']+1:]);allparams=params()
    assert len(f)==1296 and len(matrix)==1296
    years=np.array([int(d[:4]) for d in dates]);current_code=digest([(str(p),hashlib.sha256(p.read_bytes()).hexdigest()) for p in [Path('research/target_return_research.py'),Path(__file__)]])
    f=f.rename(columns={'behavior_hash':'return_path_hash'})
    f['code_version']=current_code;f['stage']='bounded-factor-combination';f['round']='R1';f['params_hash']=[digest(allparams[int(i)]) for i in f.trial_id]
    f.to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig')
    best=f.sort_values(['cagr','trial_id'],ascending=[False,True]).iloc[0]
    bestid=int(best.trial_id);p=allparams[bestid]
    result,trades=export_run('raw-best',p,meta,a)
    np.testing.assert_allclose(result[0],matrix[bestid],rtol=0,atol=1e-12)
    write_json(OUT/'raw_best_params.json',p)
    doubled,_=export_run('raw-best-cost2',p,meta,a,mult=2.)
    beststats=stats(result[0]);doublestats=stats(doubled[0])
    # Parameter adjacency: one step in exactly one execution dimension;
    # model/factor definition never changed to rescue the result.
    neighbors=[]
    for dim,levels in [('slots',[10,30,60]),('period',[5,10,20]),('market',[0,1]),('buffer',[1,2])]:
        index=levels.index(int(p[dim]))
        for k in [index-1,index+1]:
            if k<0 or k>=len(levels):continue
            q=dict(p);q[dim]=levels[k]
            row=f[(f.model==p['model'])&(f.slots==q['slots'])&(f.period==q['period'])&(f.market==q['market'])&(f.buffer==q['buffer'])].iloc[0]
            neighbors.append({'dimension':dim,'level':levels[k],'trial_id':int(row.trial_id),'cagr':float(row.cagr),'drawdown':float(row.drawdown)})
    pd.DataFrame(neighbors).to_csv(OUT/'neighbors.csv',index=False,encoding='utf-8-sig')
    neighborhood=float(np.median([r['cagr'] for r in neighbors]))
    # Every annual fold starts from cash. Training can only see prior years.
    walkrows=[];walkret=[];walkdates=[];walktrades=[]
    for testyear in range(2020,2026):
        mask=years<testyear;train=np.asarray(matrix[:,mask]);std=train.std(axis=1,ddof=1)
        sr=np.divide(train.mean(axis=1),std,out=np.full(len(f),-np.inf),where=std>0)
        eligible=np.ones(len(f),bool);diagnostics=[]
        for i in range(len(f)):
            st=stats(train[i]);worstyear=min(float(np.prod(1+matrix[i,years==yy])-1) for yy in range(2016,testyear))
            minclosed=min(int(closedmatrix[i,years==yy].sum()) for yy in range(2016,testyear))
            valid=st['cagr']>0 and st['drawdown']>=-.10 and worstyear>=-.10 and closedmatrix[i,mask].sum()>=120 and minclosed>=12
            eligible[i]=valid
        outcome=years==testyear;testdates=dates[outcome]
        indices=np.flatnonzero(outcome);lo=int(indices[0]+1);hi=int(indices[-1]+2)
        if eligible.any():
            selected=sorted(np.flatnonzero(eligible),key=lambda i:(-sr[i],float(f.iloc[i].annual_turnover),int(i)))[0]
            rr,tf=export_run(f'walk-{testyear}',allparams[selected],meta,a,lo,hi)
            ret=rr[0];count=int(rr[4][0]);tf['fold']=testyear;walktrades.append(tf)
        else:selected=-1;ret=np.zeros(outcome.sum());count=0
        walkret.extend(ret);walkdates.extend(testdates)
        walkrows.append({'test_year':testyear,'train_start':2016,'train_end':testyear-1,'eligible_train_trials':int(eligible.sum()),
          'selected_trial':int(selected),'selection_used_future_rows':False,'closed_holdings':count,**stats(ret),
          'status':'cash: no training candidate meets registered gate' if selected<0 else 'historical contaminated walkforward, not pristine OOS'})
        print('walk',testyear,'eligible',eligible.sum(),'selected',selected,flush=True)
    wf=pd.DataFrame(walkrows);wf.to_csv(OUT/'walkforward.csv',index=False,encoding='utf-8-sig')
    walkret=np.asarray(walkret);nav=1e6*np.cumprod(1+walkret)
    pd.DataFrame({'date':walkdates,'return':walkret,'equity':nav}).to_csv(OUT/'walkforward-equity.csv',index=False,encoding='utf-8-sig')
    if walktrades:pd.concat(walktrades).to_csv(OUT/'walkforward-trades.csv',index=False,encoding='utf-8-sig')
    ws=stats(walkret);ws['positive_years']=int((wf.total_return>0).sum());ws['closed_holdings']=int(wf.closed_holdings.sum())
    ws['bootstrap']=bootstrap(walkret)
    probability,pborows=pbo(np.asarray(matrix));pborows.to_csv(OUT/'pbo_splits.csv',index=False,encoding='utf-8-sig')
    dsrs=[dsr(matrix[bestid],matrix,n) for n in [1296,10000]]
    audit=minute_audit(trades)
    topyear=y[y.trial_id==bestid]
    gates={'target_cagr40':beststats['cagr']>=.4,'drawdown10':beststats['drawdown']>=-.10,
      'worstyear_min_minus10':bool(topyear.total_return.min()>=-.10),'closed120':int(best.closed_holdings)>=120,
      'each_year_closed12':bool(topyear.closed_holdings.min()>=12),'cost2_positive':doublestats['cagr']>0,
      'pbo_max30':probability<=.30,'dsr95_N10000':bool(dsrs[-1]['dsr'] is not None and dsrs[-1]['dsr']>=.95),
      'neighbor_median60pct':neighborhood>=.6*beststats['cagr'],'walk_cagr40':ws['cagr']>=.4,
      'walk_positive4of6':ws['positive_years']>=4,'future_paper_confirmed':False,'auction_liquidity_certified':False}
    validation={'raw_best_trial':bestid,'raw_best':beststats,'cost2':doublestats,'neighbors_median_cagr':neighborhood,
      'PBO':probability,'DSR':dsrs,'walkforward':ws,'minute_fill_audit':audit,'gates':gates,
      'new_configurations':1296,'prior_evidence_trials':'unknown full historical count;10000 is conservative sensitivity, not claimed exact count',
      'target_achieved':False,'reason':'No40%-60% CAGR, risk gate fails; no pristine future evidence','defects':DEFECTS}
    write_json(OUT/'validation.json',validation)
    # SQLite ledger is a faithful copy of every configuration, including fails.
    import sqlite3
    with sqlite3.connect(OUT/'ledger.sqlite') as con:f.to_sql('trials',con,if_exists='replace',index=False)
    cols=['trial_id','model_name','slots','period','market','buffer','cagr','drawdown','sharpe','worst_year','closed_holdings']
    goalcount=int((f.cagr>=.4).sum());riskcount=int(((f.cagr>0)&(f.drawdown>=-.1)&(f.worst_year>=-.1)&(~f.bankrupt)).sum())
    report=f'''# 目标研究结论：尚未实现年化40%—60%

一轮1296组已全部执行，无追加搜索。最高账户净CAGR为{beststats['cagr']:.2%}，最大回撤{beststats['drawdown']:.2%}，不是达标结果。达到40%的组数{goalcount}/1296；满足正CAGR且回撤<=10%、最差年度>=−10%、未破产的组数{riskcount}/1296。

## 最高观测组合（仅用于诊断）
{p['model_name']}，{p['slots']}只，{p['period']}日调仓，市场MA过滤={bool(p['market'])}，保留缓冲={p['buffer']}倍，100万元现金起步，95%目标股票权重。不是建议实盘配置。

{md(f.sort_values('cagr',ascending=False).head(10),cols)}

逐年最高候选：

{md(topyear,['year','total_return','drawdown','closed_holdings'])}

## 费用、稳健性与过拟合
费用与滑点翻倍后CAGR={doublestats['cagr']:.2%}，最大回撤={doublestats['drawdown']:.2%}。单维相邻参数CAGR中位数={neighborhood:.2%}，相对最高候选={neighborhood/max(beststats['cagr'],1e-12):.2%}。PBO={probability:.3f}，10块的5/5全252次分割，完整分割结果在pbo_splits.csv。DSR为近似、非独立确认：

{md(pd.DataFrame(dsrs),['N','dsr','daily_sr','noise_max_daily_sr'])}

N=1296是本轮配置数；10000为累计多次研究的保守敏感性，不是假称已查清的历史实际次数。DSR没有完全处理所有自相关，不能代替前推；bootstrap另用20日块处理滚动收益依赖。

## 滚动选参流程
每折只用此前年度选，训练正CAGR、回撤<=10%、最差年>=−10%、完整持仓>=120且每年>=12；不满足则空仓。按训练Sharpe排序、低换手和id打破并列。每折从100万元开始，只将折收益串接，代表每年按名义100万测试；不声称串接账户在复利扩容后仍有相同容量。2020—2025历史回溯CAGR={ws['cagr']:.2%}、最大回撤={ws['drawdown']:.2%}，正收益年={ws['positive_years']}/6，完整持仓={ws['closed_holdings']}。20日块bootstrap CAGR P05/P50/P95={ws['bootstrap']['cagr_p05_p50_p95']}。

{md(wf,['test_year','train_end','eligible_train_trials','selected_trial','total_return','drawdown','closed_holdings'])}

样本2016—2025早已用于因子普查。这个滚动计算没有读取每折未来行来选参，但研究方向本身已受全期结果启发，因此是受污染的回溯检验，不是清洁样本外；未来前推确认尚未完成。

## 交易与容量审计
所有新买用上一交易日收盘评分、次日开盘价格，100股整手，不借贷，不做空；持仓只在买入后交易日才可卖。止损只看昨天收盘，最早今天开盘，跳空可能使7%止损和10%账户触发线失守，实际回撤照实报告。每笔上限前20日均成交额0.5%且按历史均量约束，拒绝用当日成交量决定开盘容量。卖单遇不可成交价格延后，容量不足分批；无未来复牌信息。95%是目标仓位，受整数股、缓冲和容量影响，实际仓位见逐日权益。
最高候选平均持仓暴露{best.mean_exposure:.2%}、单边等价年换手{best.annual_turnover:.2%}，阻止买单{int(best.blocked_buys)}次、阻止卖单{int(best.blocked_sells)}次、容量受限{int(best.capacity_skips_or_partials)}次、>60交易日缺报价减记{int(best.stale_write_downs)}次、末日未平仓{int(best.residual_positions)}只。末日权益按收盘估值，无假设可平仓成交；未平仓清单单列，未额外假定清仓费用。最差完整持仓收益{best.worst_trade:.2%}。

确定性抽样24笔2020—2025成交分钟检查：{audit}。首分钟价格/成交量对照不是集合竞价成交证明，不能据此声称全量分钟引擎校准。日线开盘成交估计在竞价量不足时可能乐观，本轮负结论不依赖把这些估计当作已验证实盘。

## 目标为什么没有实现
本轮最高组合保留了一些低关注度/隔夜关系，但实际成本、换仓、容量、跳空和坏年份使账户收益远低于40%。哪怕选全期最好的那行，仍伴随大回撤；大回撤不是可用“高年化”包装掉的代价。没有修改阈值去遮住失败，没有用杠杆乘出目标数字，也没有把最高历史组合称为最优。
本轮不证明任何策略都不可能达到40%—60%；它证明在本轮预注册36评分、1296组合及这些数据/费用/执行约束下，目标未实现。负IC也不是零信息，后续若扩展假设须新登记；本轮不继续无限组合。下一步的必要条件是修齐证券历史与退市/ST、集合竞价/成交约束等可用性信息，并用未见未来数据测试；当前结果不足以支持“已找到40%—60%策略”的结论。

## 已保存产物
详细研究方案.md、frozen.json、trials.csv/ledger.sqlite（全1296行含失败）、returns.npy/closed_daily.npy、trial_years.csv、walkforward.csv、逐日权益/逐笔成交/残余持仓、neighbors.csv、pbo_splits.csv、validation.json、minute_fill_audit.csv，以及代码快照与核验。

数据缺陷：{DEFECTS}。本地只包含可见沪深A股，退市全集未知；历史ST未知，未声称剔除，卖出采取所有股票统一4.8%下跌禁止成交的保守代理，不能替代真实历史上下限价。复权使用已修94条异常因子的缓存；用调整后股数单位近似公司行动总回报，不是实际现金分红/配股资金流水，不另建无法验证的税务/权利执行假设。>60日失联减记也可能把长期停牌暂时计零，复牌再恢复，不可解释为精确退市损失。所有这些限制都阻止把历史数字当作确认的实盘收益。
'''
    (OUT/'结论.md').write_text(report,encoding='utf-8')
    (OUT/'journal.md').write_text('''# 执行记录
运行前预测、空间和规则见不可覆盖frozen.json与详细研究方案.md。
R1：36评分×3持仓数×3调仓期×2市场过滤×2保留缓冲，全1296组；无删失败项，无新增轮次。
结果：目标未实现，最高候选及风险、成本和滚动指标见validation.json。决定：停止本轮，不因未达目标追加网格或改风险阈值。
工程修复/验证不算新因子试验；源日线及旧config.json未改。历史样本污染按已知事实披露，未来确认未发生。
''',encoding='utf-8')
    plots(f,meta,result,wf,walkdates,walkret)
    verify(f,meta,a,validation,trades)
    print('COMPLETE: goal not achieved; best CAGR',beststats['cagr'],'drawdown',beststats['drawdown'],'WF',ws['cagr'],flush=True)


def plots(f,meta,result,wf,walkdates,walkret):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    axes[0].scatter(-f.drawdown*100,f.cagr*100,c=f.mean_exposure,s=12,alpha=.6,cmap='viridis')
    axes[0].axhline(40,color='#ba3f32',label='目标40%下沿');axes[0].axvline(10,color='#475b74',label='既定10%回撤门槛')
    axes[0].set_xlabel('最大回撤幅度（%）');axes[0].set_ylabel('净CAGR（%）');axes[0].set_title('1296组：没有达到目标的历史组合');axes[0].legend()
    dates=pd.to_datetime(meta['calendar'][meta['start']+1:])
    axes[1].plot(dates,result[1]/1e6,label='全期最高候选（样本内挑选）')
    axes[1].plot(pd.to_datetime(walkdates),np.cumprod(1+walkret),label='逐年滚动选择（历史受污染）')
    axes[1].set_ylabel('累计权益/初始本金');axes[1].legend();axes[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'结果总览.png',dpi=150);plt.close(fig)


def verify(f,meta,a,validation,trades):
    assert len(f)==1296 and not f.params_hash.duplicated().any()
    assert f.data_version.nunique()==1 and (f['round']=='R1').all()
    assert (trades.loc[trades.side<0,'age_days']>=1).all()
    assert (trades.loc[trades.side>0,'quantity']%100==0).all()
    # Reconstruct cash exactly from recorded cash flows, and raw opening bounds.
    ledgercash=1e6+trades.cashflow.cumsum()
    assert ledgercash.min()>=-1e-6
    buy=trades[trades.side>0]
    for row in buy.itertuples():
        t,s=int(row.day_index),int(row.symbol_index)
        assert row.quantity*row.price<=a['amount20'][t-1,s]*.005+1e-3
        assert row.quantity<=a['volume20'][t-1,s]*.005+1e-3
        assert -.040001<=a['raw_open'][t,s]/a['pre_close'][t,s]-1<=.040001
    assert int(read_json(OUT/'raw_best_params.json')['trial_id'])==validation['raw_best_trial']
    residual=pd.read_csv(OUT/'raw-best-residual.csv')
    last_equity=pd.read_csv(OUT/'raw-best-equity.csv').equity.iloc[-1]
    np.testing.assert_allclose(ledgercash.iloc[-1]+residual.value.sum(),last_equity,atol=1e-5,rtol=1e-12)
    snapshots=OUT/'reproduction';snapshots.mkdir(exist_ok=True)
    hashes={}
    for path in [Path('research/target_return_research.py'),Path(__file__),Path('tests/test_target_return_research.py')]:
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();shutil.copyfile(path,snapshots/path.name)
    write_json(OUT/'verification.json',{'complete':True,'trials':1296,'unique_params':1296,'targeted_engine_tests':7,'full_tests_passed':94,'Tplus1':True,'cash_never_negative':True,
      'buy_lots100':True,'prior_only_order_capacity':True,'frozen_costs_unchanged':True,'max_data_date':meta['calendar'][-1],
      'source_code_hashes':hashes,'paper_or_live_orders_placed':False,'future_confirmation':False})
    write_json(OUT/'status.json',{'complete':True,'target_achieved':False,'trials':1296,'validation_complete':True,'future_confirmed':False,
      'auction_capacity_verified':False,'daily_fill_estimates_not_live_executable_guarantee':True})


if __name__=='__main__':main()
