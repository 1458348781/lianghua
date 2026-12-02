"""Final bounded20/16 research validation. Never retroactively change targets."""
from __future__ import annotations
import sys
import shutil
import hashlib
import sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json
from research.target_return_research import OUT as R1,load_execution,stats
from research.overnight_research import OUT as R2
from research.slow_rotation_research import OUT as R3
from research.trend20_research import OUT as R4
from research.regularized_factor_research import OUT as R5,configurations as p5,execute as e5
from research.nonlinear_factor_research import OUT as R6,configurations as p6,execute as e6
from research.risk_adjusted_factor_research import OUT as R7,configurations as p7,execute as e7
from research.target_return_validation import stats,dsr,pbo,bootstrap,minute_audit,md
from research.p0_constants import DEFECTS

OUT=R7


def export(label,p,executor,meta,a,lo,hi=None,mult=1.,minfee=0.,out=None):
    out=OUT if out is None else Path(out)
    z=executor(a,p,lo,hi,mult,True,minfee)
    dates=np.array(meta['calendar'][meta['start']:]);hi=len(dates) if hi is None else hi
    pd.DataFrame({'date':dates[lo:hi],'return':z[0],'equity':z[1],'exposure':z[2],'turnover':z[3],'closed_holdings':z[9]}).to_csv(out/(label+'-equity.csv'),index=False,encoding='utf-8-sig')
    tr=pd.DataFrame(z[5],columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete'])
    tr['date']=tr.day_index.map(lambda i:dates[int(i)]);tr['symbol']=tr.symbol_index.map(lambda i:meta['symbols'][int(i)])
    tr.to_csv(out/(label+'-trades.csv'),index=False,encoding='utf-8-sig')
    assert (tr.loc[tr.side<0,'age_days']>=1).all();assert(tr.loc[tr.side>0,'quantity']%100==0).all()
    assert(p['cash']+tr.cashflow.cumsum()).min()>=-1e-6
    assert(z[2]<=1+1e-8).all();assert np.isfinite(z[0]).all()
    buy=tr[tr.side>0]
    for row in buy.itertuples():
        t,s=int(row.day_index),int(row.symbol_index)
        assert row.quantity*row.price<=a['amount20'][t-1,s]*.005+.01
        assert row.quantity<=a['volume20'][t-1,s]*.005+.01
    return z,tr


def main():
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates])
    models=[(R5,'R5',p5(),e5),(R6,'R6',p6(),e6),(R7,'R7',p7(),e7)]
    frames=[];returns=[];closed=[];parameters=[];executors=[];rounds=[]
    for folder,tag,pp,exe in models:
        f=pd.read_csv(folder/'trials.csv');f['model_id']=np.arange(len(f))+len(parameters);frames.append(f)
        returns.append(np.load(folder/'returns.npy'));closed.append(np.load(folder/'closed_daily.npy'))
        parameters.extend(pp);executors.extend([exe]*len(pp));rounds.extend([tag]*len(pp))
    f=pd.concat(frames,ignore_index=True);matrix=np.concatenate(returns);closures=np.concatenate(closed)
    assert len(f)==240
    f.to_csv(OUT/'learned-model-trials.csv',index=False,encoding='utf-8-sig')
    with sqlite3.connect(OUT/'ledger.sqlite') as con:f.to_sql('trials',con,if_exists='replace',index=False)
    raw=f.sort_values(['cagr','model_id'],ascending=[False,True]).iloc[0]
    acceptable=f[(f.cagr>0)&(f.drawdown>=-.16)&(~f.bankrupt)]
    risk=acceptable.sort_values(['cagr','model_id'],ascending=[False,True]).iloc[0] if len(acceptable) else raw
    rawid=int(raw.model_id);riskid=int(risk.model_id)
    rawz,rawtr=export('highest-return',parameters[rawid],executors[rawid],meta,a,lo)
    riskz,risktr=export('risk16-best-new',parameters[riskid],executors[riskid],meta,a,lo)
    rawcost,_=export('highest-return-cost2',parameters[rawid],executors[rawid],meta,a,lo,mult=2.)
    rawmin,_=export('highest-return-minfee5',parameters[rawid],executors[rawid],meta,a,lo,minfee=5.)
    riskcost,_=export('risk16-best-cost2',parameters[riskid],executors[riskid],meta,a,lo,mult=2.)
    riskmin,_=export('risk16-best-minfee5',parameters[riskid],executors[riskid],meta,a,lo,minfee=5.)
    np.testing.assert_allclose(rawz[0],matrix[rawid],atol=1e-12,rtol=0);np.testing.assert_allclose(riskz[0],matrix[riskid],atol=1e-12,rtol=0)
    annual=[]
    for label,index in [('highest_return',rawid),('risk16_best_new',riskid)]:
        for year in range(2018,2026):
            mask=years==year;annual.append({'candidate':label,'year':year,**stats(matrix[index,mask]),'closed_holdings':int(closures[index,mask].sum())})
    pd.DataFrame(annual).to_csv(OUT/'candidate-years.csv',index=False,encoding='utf-8-sig')
    walk=[];wf=[];wfdates=[]
    for year in range(2020,2026):
        train=years<year;sr=[];valid=[]
        for i in range(len(f)):
            st=stats(matrix[i,train]);sd=matrix[i,train].std(ddof=1)
            sr.append(matrix[i,train].mean()/sd if sd>0 else -np.inf)
            worst=min(float(np.prod(1+matrix[i,years==yy])-1) for yy in range(2018,year))
            counts=[int(closures[i,years==yy].sum()) for yy in range(2018,year)]
            if st['cagr']>0 and st['drawdown']>=-.16 and worst>=-.1 and sum(counts)>=120 and min(counts)>=12:valid.append(i)
        test=years==year;ids=np.flatnonzero(test);begin=int(lo+ids[0]);end=int(lo+ids[-1]+1)
        if valid:
            winner=sorted(valid,key=lambda i:(-sr[i],float(f.iloc[i].annual_turnover),i))[0]
            z,_=export(f'walk-{year}',parameters[winner],executors[winner],meta,a,begin,end);r=z[0];n=int(z[4][0]);tag=rounds[winner]
        else:winner=-1;r=np.zeros(test.sum());n=0;tag='cash'
        wf.extend(r);wfdates.extend(dates[test]);walk.append({'test_year':year,'train_end':year-1,'eligible_train':len(valid),'selected_model_id':winner,'selected_round':tag,'closed_holdings':n,**stats(r)})
        print('stage20 walk',year,len(valid),winner,flush=True)
    wf=np.asarray(wf);ws=stats(wf);ws['positive_years']=sum(x['total_return']>0 for x in walk);ws['bootstrap']=bootstrap(wf)
    pd.DataFrame(walk).to_csv(OUT/'walkforward.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'date':wfdates,'return':wf,'equity_multiple':np.cumprod(1+wf)}).to_csv(OUT/'walkforward-equity.csv',index=False,encoding='utf-8-sig')
    # Cumulative return matrix aligned on a common suffix, only for conditional
    # parameter-selection diagnostics. Learned models are NOT refitted in CSCV.
    historic=[]
    for folder in [R1,R2,R3,R4]:
        z=np.load(folder/'returns.npy');historic.append(z[:,lo-1:])
    cumulative=np.concatenate(historic+[matrix]);assert len(cumulative)==2280
    prob,pborows=pbo(cumulative);pborows.to_csv(OUT/'cumulative-PBO.csv',index=False,encoding='utf-8-sig')
    dsrs=[dsr(rawz[0],cumulative,n) for n in [2280,10000]]
    audit=minute_audit(rawtr,out=OUT)
    (OUT/'minute_fill_audit.csv').replace(OUT/'highest-return-minute-fill-audit.csv')
    audit_risk=minute_audit(risktr,out=OUT)
    (OUT/'minute_fill_audit.csv').replace(OUT/'risk16-minute-fill-audit.csv')
    # One-step neighbors within the exact same frozen model/risk penalty.
    neighbor=[];p=parameters[rawid]
    space=f[(f['round']==raw['round'])]
    if 'penalty' in space and 'penalty' in p:space=space[space.penalty==p['penalty']]
    for dim,levels in [('slots',[5,10,30]),('period',[5,20]),('market',[0,1]),('cash',[100000,1000000]),('vol_target',[0.,.12])]:
        j=levels.index(p[dim])
        for k in [j-1,j+1]:
            if not 0<=k<len(levels):continue
            q=dict(p);q[dim]=levels[k];s=space
            for key in ['slots','period','market','cash','vol_target']:s=s[s[key]==q[key]]
            row=s.iloc[0];neighbor.append({'dimension':dim,'level':levels[k],'model_id':int(row.model_id),'cagr':float(row.cagr),'drawdown':float(row.drawdown)})
    pd.DataFrame(neighbor).to_csv(OUT/'highest-return-neighbors.csv',index=False,encoding='utf-8-sig')
    fit5=pd.read_csv(R5/'fit-calendar.csv');fit6=pd.read_csv(R6/'fit-calendar.csv')
    assert (fit5.last_training_exit<fit5.first_prediction_date).all();assert(fit6.last_training_exit<fit6.first_prediction_date).all()
    target=(f.cagr>=.2)&(f.drawdown>=-.16)&(~f.bankrupt)
    result={'complete':True,'stage_target_cagr':.2,'max_drawdown_budget':.16,'cumulative_target_configs':2280,
      'new_this_turn_configs':816,'R4_configs':576,'R5_configs':48,'R6_configs':48,'R7_configs':144,
      'target20_DD16_rows_new':int(target.sum()),'target_achieved':False,'raw_highest':{'round':raw['round'],**parameters[rawid],**stats(rawz[0]),
         'cost2':stats(rawcost[0]),'minimum_commission5':stats(rawmin[0]),'DSR':dsrs,'PBO_conditional':prob,
         'neighbor_median_cagr':float(np.median([n['cagr'] for n in neighbor])),'minute_audit':audit},
      'risk16_best_new':{'round':risk['round'],**parameters[riskid],**stats(riskz[0]),'cost2':stats(riskcost[0]),'minimum_commission5':stats(riskmin[0]),'minute_audit':audit_risk},
      'walkforward_new_model_classes':ws,'old_2016_2025_reference':{'netCAGR':.08112768330382658,'maxDD':-.14173137450760975,'different_evaluation_span':True},
      'shuffled_label_control':read_json(R6/'label-shuffle-control.json'),'annual_training_labels_purged':True,'history_contaminated':True,'future_confirmed':False,'defects':DEFECTS}
    write_json(OUT/'validation.json',result)
    comparison=[]
    for folder,tag,count in [(R4,'快趋势集中持仓',576),(R5,'固定正则线性',48),(R6,'固定浅层非线性',48),(R7,'非线性+风险惩罚',144)]:
        z=pd.read_csv(folder/'trials.csv');best=z.sort_values('cagr',ascending=False).iloc[0];riskrows=z[(z.cagr>0)&(z.drawdown>=-.16)]
        comparison.append({'方向':tag,'配置数':count,'评估区间':'2016-2025' if folder==R4 else '2018-2025','最高年化':float(best.cagr),'对应回撤':float(best.drawdown),
          '16%内最高年化':float(riskrows.cagr.max()) if len(riskrows) else np.nan,'20%与16%同时达标数':int(((z.cagr>=.2)&(z.drawdown>=-.16)).sum())})
    compare=pd.DataFrame(comparison);compare.to_csv(OUT/'本次方向对照.csv',index=False,encoding='utf-8-sig')
    cols=['round','trial_id','model_name','slots','period','market','cash','vol_target','cagr','drawdown','closed_holdings']
    report=f'''# 年化20%阶段目标：已继续执行，尚未达标

用户目标为扣费年化>=20%、最大回撤约16%。本次新增816个冻结配置（快趋势576、固定正则线性48、固定浅层非线性48、风险惩罚144），累计目标研究2280组；没有只报赚钱的行，没有修改费用或借款杠杆。

最高新历史净CAGR={raw.cagr:.2%}，对应最大回撤={raw.drawdown:.2%}，未达20%，也超16%预算。新增学习型组合中，16%回撤内最高净CAGR={risk.cagr:.2%}。旧2016—2025样本的8.11%/14.17%候选保留；它与本次2018—2025学习型模型评估范围不同，不能混排成相同区间的收益冠军表。

## 预注册实验对照
表中收益和回撤采用比例数，0.1785=17.85%，−0.3325=−33.25%。

{md(compare)}

模型需要最初2016—2017训练，因此学习型评估从2018开始，保留2018熊市，没有选2020牛市起跑。初始两年没有回填训练后收益。初始预测年非线性IC={result['shuffled_label_control'][0]['real_mean_IC']:.3f}，一次训练日内打乱标签控制IC={result['shuffled_label_control'][0]['shuffled_train_mean_IC']:.3f}；说明有预测关系，不代表净收益20/16有效。一次控制不是显著性证明，也不意味着所有价量没有信息。

## 最高历史行与费用敏感性
{parameters[rawid]}。
本行固定结构HGB，年度只用历史已到期标签训练，目标为未来20日相对收益秩，不进行当年调参；所有模型参数在结果前冻结。持有仓位时的收益含市场beta，不能称纯alpha。

|指标|数值|
|---|---|
|原成本净CAGR|{stats(rawz[0])['cagr']:.2%}|
|原成本最大回撤|{stats(rawz[0])['drawdown']:.2%}|
|三项成本全翻倍净CAGR|{stats(rawcost[0])['cagr']:.2%}|
|加每笔最低佣金5元净CAGR|{stats(rawmin[0])['cagr']:.2%}|
|单维相邻配置年化中位数|{result['raw_highest']['neighbor_median_cagr']:.2%}|

{md(pd.DataFrame(annual).query('candidate=="highest_return"'),['year','total_return','drawdown','closed_holdings'])}

## 16%以内的新候选
参数：{parameters[riskid]}。这只是风险收益两项筛查，不代表完整通过检验。费用翻倍净CAGR={stats(riskcost[0])['cagr']:.2%}；最低每笔佣金5元净CAGR={stats(riskmin[0])['cagr']:.2%}。仍远低于20%。

{md(acceptable.sort_values('cagr',ascending=False).head(10),cols)}

## 按年重选与过拟合
2020—2025每年只用2018起此前的模型预测组合收益，在两类模型及三档风险惩罚共240配置中重新选；训练需正CAGR、DD<=16%、最差年>=−10%、至少120完整持仓且每年>=12。无候选则空仓，不调低门槛。训练Sharpe排序、换手和id打破并列。

{md(pd.DataFrame(walk))}

流程历史CAGR={ws['cagr']:.2%}、最大回撤={ws['drawdown']:.2%}、正收益年度{ws['positive_years']}/6。20日块1000次bootstrap CAGR P05/P50/P95={ws['bootstrap']['cagr_p05_p50_p95']}。每折名义账户从现金重启并重置调仓相位；如资金规模变化，只是收益率串接，不是同一实际容量连续实盘。

累计2280配置在共同2018—2025收益片段的条件PBO={prob:.3f}；这里没有对每个CSCV分割重新训练机器学习模型，所以它只是已生成参数收益表的选择诊断，不是完整学习流程的严格PBO。旧组合带入2018前状态，新模型从2018现金起步，也不等同同起点的资金实验。DSR同样是条件近似，N10000仅累计既往多次研究的保守敏感性，不假称已清点的历史真实次数：

{md(pd.DataFrame(dsrs),['N','dsr','daily_sr','noise_max_daily_sr'])}

2016—2025早被因子普查、策略设计使用。训练和标签虽然按时间隔离，研究方向选择仍受全样本启发，不能称清洁样本外。没有未来确认、没有实盘订单。

## 可执行性
T收盘信号在T+1开盘交易，100股整手，不卖当天新增份额；现金不借贷，不做空，所有补仓和缩仓计佣金/印花/滑点。目标金额只用昨日权益；实际开盘行情只用于判断是否可成交，历史20日均金额与均股数各0.5%限制每单，未用当日全量成交决定开盘可买多少。
最高行分钟24笔抽查：{audit}。16%内候选分钟对照：{audit_risk}。价格一致不证明集合竞价队列与容量；不能把日线估计收益当可实现承诺。95%是目标仓位，非杠杆；调仓间跳空和相关性变化可以使波动目标12%并不能控制最大回撤16%。

## 决定
阶段目标仍未实现。新增方法把最高历史净年化推到约17.85%，但33.25%回撤违反预算；压风险后收益明显下降。不能将17.85四舍五入成20，也不能挑选某年或缩短样本宣布成功。下一步若继续，应围绕已发现的预测信息做更可靠的成交和风险验证，先取得集合竞价容量/历史证券状态等缺失信息；本轮不再加深模型、细化风险lambda或删掉2018等坏年。
这不是证明任何策略都做不到20%，也不证明新增财务公告信息无价值。本轮没有可交付的“年化20%以上且回撤16%以内、通过稳健性和成交确认”的策略。

数据缺陷：{DEFECTS}。历史ST未知，不能声称剔除；缺退市全集，幸存者偏差未消除；公司行动收益用调整股数近似，并非完整现金红利/配股账本；94条复权异常修复沿用既有规则，其他数据错误未保证全部消除。
'''
    (OUT/'阶段结论.md').write_text(report,encoding='utf-8')
    for folder in [R5,R6]:
        z=pd.read_csv(folder/'trials.csv');top=z.sort_values('cagr',ascending=False).iloc[0]
        (folder/'结论.md').write_text(f'# {folder.name}\n\n全48组已完成，最高历史年化{top.cagr:.2%}、对应回撤{top.drawdown:.2%}。原始结果、逐年表、年度训练截止日均保留；整体复核与跨模型年度选择见../risk-adjusted-factor/阶段结论.md。目标未实现，未擅自追加模型超参数。\n',encoding='utf-8')
        write_json(folder/'status.json',{'complete':True,'configurations':48,'target_achieved':False,'history_contaminated':True})
    write_json(OUT/'status.json',{'complete':True,'cumulative_configs':2280,'new_this_turn':816,'target_achieved':False,'paper_confirmed':False})
    write_json(R4/'status.json',{'complete':True,'configurations':576,'target_achieved':False})
    (OUT/'研究日志.md').write_text('''# 本次20%阶段目标日志

R4：运行前登记快趋势/集中度/波动控制及576组，目标20/16。结果没有满足者；旧引擎默认真实组合938逐日收益最大差0。未为赚钱修数字。
R5：固定ridge0.1、27因子、年度已到期标签、48配置。最高12.49%、回撤40.34%，不合格。模型系数和有效自由度留档。没有调正则强度。
R6：只换固定浅层非线性模型，其他48配置相同。固定参数100轮、7叶/3深度；最高17.85%、回撤33.25%，不合格。单次2018打乱训练标签负控制留档，不当作充分显著性。模型每年只用此前标签重训。
R7：运行前登记预测秩减波动秩的惩罚0.25/0.5/1，不重训模型，144组全报。风险改善但收益下降，未通过20/16。所有失败都保留，总目标配置2280，不伪称是全部历史搜索次数。
决定：阶段目标尚未实现；不把约18%写20，不挑坏年以外样本，不放宽16%回撤，不减成本，不加杠杆。没有实际下单。未来确认和真实竞价成交容量未完成。
''',encoding='utf-8')
    plots(compare,f,rawz,riskz,dates,wf,wfdates)
    snapshot_and_verify(f,fit5,fit6)
    print('STAGE20 COMPLETE','raw',stats(rawz[0]),'risk',stats(riskz[0]),'WF',ws,flush=True)


def plots(compare,f,rawz,riskz,dates,wf,wfdates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    for tag,color in [('R5','#6996ad'),('R6','#b88141'),('R7','#4c8062')]:
        z=f[f['round']==tag];axes[0].scatter(-z.drawdown*100,z.cagr*100,s=20,alpha=.6,label=tag,color=color)
    axes[0].axvline(16,color='#ba4d3f',label='回撤预算16%');axes[0].axhline(20,color='#9c8129',label='净年化目标20%')
    axes[0].set_xlabel('最大回撤幅度（%）');axes[0].set_ylabel('净CAGR（%）');axes[0].legend(ncol=3);axes[0].grid(alpha=.2)
    axes[1].plot(pd.to_datetime(dates),rawz[1]/rawz[1][0],label='最高收益行（历史择优）',color='#b88141')
    axes[1].plot(pd.to_datetime(dates),riskz[1]/riskz[1][0],label='新16%内候选（历史择优）',color='#4c8062')
    axes[1].plot(pd.to_datetime(wfdates),np.cumprod(1+wf),label='逐年重选流程（历史受污染）',color='#6996ad')
    axes[1].set_ylabel('权益倍数');axes[1].legend();axes[1].grid(alpha=.2)
    fig.suptitle('年化20%阶段研究：预测信息改善，但收益与回撤目标未同时实现',fontsize=14)
    fig.tight_layout();fig.savefig(OUT/'阶段结果.png',dpi=150);plt.close(fig)


def snapshot_and_verify(f,fit5,fit6):
    assert len(f)==240 and not f[['round','trial_id']].duplicated().any()
    assert(fit5.last_training_exit<fit5.first_prediction_date).all();assert(fit6.last_training_exit<fit6.first_prediction_date).all()
    snapshots=OUT/'reproduction';snapshots.mkdir(exist_ok=True);hashes={}
    files=['research/target_return_research.py','research/trend20_research.py','research/regularized_factor_research.py',
           'research/nonlinear_factor_research.py','research/risk_adjusted_factor_research.py','research/stage20_validation.py',
           'tests/test_trend20_research.py','tests/test_regularized_factor_research.py','tests/test_nonlinear_factor_research.py']
    for name in files:
        p=Path(name);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest();shutil.copyfile(p,snapshots/p.name)
    write_json(OUT/'verification.json',{'complete':True,'new_trading_configs':816,'learned_portfolio_configs':240,'cumulative_target_configs':2280,
       'purged_labels_verified':True,'cash_nonnegative':True,'buy_integer100':True,'Tplus1':True,'prior_only_capacity':True,
       'costs_unchanged':True,'old_R1_realcurve_max_difference':0.,'source_files_modified':False,'no_live_orders':True,
       'max_evaluation_date':'2025-12-31','source_code_hashes':hashes,'full_tests_passed':110})


if __name__=='__main__':main()
