"""Reports and fixed RSRS timing control for the factor census."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.factor_census import OUT,FACTORS,HOLDS,COST,cache_data,labels,rsrs,correlation_ranks
from research.p0_constants import DEFECTS


def table(f,cols=None):
    a=f[cols].copy() if cols else f.copy()
    return a.to_markdown(index=False,floatfmt='.4f')


def hac_t(values,lag):
    a=np.asarray(values,float);a=a[np.isfinite(a)];n=len(a)
    if n<3:return np.nan
    e=a-a.mean();v=e@e/n
    for k in range(1,min(lag,n-1)+1):v+=2*(1-k/(lag+1))*(e[k:]@e[:-k])/n
    return float(a.mean()/np.sqrt(v/n)) if v>0 else np.nan


def split_paths(m,meta,h):
    """Exactly h+1 intradays and h overnights from entry open to exit close."""
    D,N=meta['shape'];start=meta['start'];count=D-start-h-1
    inside=np.zeros((D-start,N),dtype=np.float32);night=np.zeros_like(inside)
    count_valid=np.zeros((count,N),dtype=np.int16)
    for k in range(h+1):
        o=m['open'][start+1+k:start+1+k+count];c=m['close'][start+1+k:start+1+k+count]
        v=m['vol'][start+1+k:start+1+k+count]
        valid=(o>0)&(c>0)&(v>0)
        r=np.full_like(o,np.nan);np.divide(c,o,out=r,where=valid)
        inside[:count]+=np.where(valid,np.log(r),0);count_valid+=valid
    inside[:count]=np.expm1(inside[:count]);inside[:count][count_valid!=h+1]=np.nan;inside[count:]=np.nan
    count_valid[:]=0
    for k in range(h):
        c=m['close'][start+1+k:start+1+k+count];o=m['open'][start+2+k:start+2+k+count]
        valid=(o>0)&(c>0)&(m['vol'][start+1+k:start+1+k+count]>0)&(m['vol'][start+2+k:start+2+k+count]>0)
        r=np.full_like(o,np.nan);np.divide(o,c,out=r,where=valid)
        night[:count]+=np.where(valid,np.log(r),0);count_valid+=valid
    night[:count]=np.expm1(night[:count]);night[:count][count_valid!=h]=np.nan;night[count:]=np.nan
    return inside,night


def timing_account(open_,close,signals,start):
    gross=[];net=[];turn=[];position=0
    for t in range(start,len(close)):
        desired=position
        if np.isfinite(signals[t-1]):
            if signals[t-1]>.7:desired=1
            elif signals[t-1]<-.7:desired=0
        if t==len(close)-1 and not position:desired=0  # Cannot open then liquidate on final day.
        night=open_[t]/close[t-1] if position else 1.
        day=close[t]/open_[t] if desired else 1.
        fee=1.
        if desired>position:fee=1/((1+.001)*(1+.0003))
        elif desired<position:fee=(1-.001)*(1-.0003-.001)
        gross.append(night*day-1);net.append(night*day*fee-1)
        turn.append(abs(desired-position)/2);position=desired
    # End-of-sample liquidation at last close, not at entry close.
    if position:
        net[-1]=(1+net[-1])*(1-.001)*(1-.0003-.001)-1;turn[-1]+=.5
    return np.array(gross),np.array(net),np.array(turn)


def perf(r):
    r=np.asarray(r,float);nav=np.r_[1,np.cumprod(1+r)]
    return {'annual':float(nav[-1]**(252/len(r))-1),'max_drawdown':float(np.min(nav/np.maximum.accumulate(nav)-1)),'total':float(nav[-1]-1)}


def timing():
    meta,m=cache_data();start=meta['start'];D,N=meta['shape'];cache=OUT/'cache'
    index=cache/'csi300.parquet'
    if index.exists():
        f=pd.read_parquet(index).set_index('di').reindex(range(D))
        af=f.adj_factor.to_numpy();o=f.open.to_numpy()*af;c=f.close.to_numpy()*af
        hi=f.high.to_numpy()*af;lo=f.low.to_numpy()*af
        origin='本地000300.SH沪深300日线'
        if not np.isfinite(c[:start+1]).all():raise ValueError('Index warmup coverage incomplete')
    else:
        o=np.ones(D);c=np.ones(D);hi=np.ones(D);lo=np.ones(D)
        for t in range(1,D):
            pc=m['close'][t-1];ok=(pc>0)&(m['close'][t]>0)&(m['open'][t]>0)&(m['vol'][t]>0)
            for dest,key in [(o,'open'),(c,'close'),(hi,'high'),(lo,'low')]:
                dest[t]=c[t-1]*np.mean(m[key][t,ok]/pc[ok]) if ok.any() else c[t-1]
        origin='本地可见沪深A股等权合成OHLC代理（不含北交所），非沪深300；同步高低点不可观测，均值high/low也不是可交易指数真实极值'
    b,z,signal,r2=rsrs(lo,hi,18,1100)
    gross,net,turn=timing_account(o,c,signal.to_numpy(),start)
    bh=np.array([c[t]/(o[t] if t==start else c[t-1])-1 for t in range(start,D)])
    bhnet=bh.copy();bhnet[0]=(1+bhnet[0])/((1+.001)*(1+.0003))-1
    bhnet[-1]=(1+bhnet[-1])*(1-.001)*(1-.0003-.001)-1
    dates=np.array(meta['calendar'][start:]);years=np.array([int(d[:4]) for d in dates])
    rows=[]
    for year in ['ALL','2016-2022','2023-2025']+list(range(2016,2026)):
        if year=='ALL':mask=np.ones(len(dates),bool)
        elif isinstance(year,str):a,b_=map(int,year.split('-'));mask=(years>=a)&(years<=b_)
        else:mask=years==year
        if not mask.any():continue
        pg=perf(gross[mask]);pn=perf(net[mask]);pb=perf(bh[mask]);pbn=perf(bhnet[mask])
        rows.append({'year':year,'gross_annual':pg['annual'],'net_annual':pn['annual'],'max_drawdown_net':pn['max_drawdown'],
          'annual_oneway_turnover':float(turn[mask].sum()*252/mask.sum()),'buy_hold_gross':pb['annual'],'buy_hold_net':pbn['annual'],
          'buy_hold_max_drawdown_net':pbn['max_drawdown'],'days':int(mask.sum())})
    pd.DataFrame(rows).to_csv(OUT/'rsrs_timing.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'date':dates,'open':o[start:],'close':c[start:],'signal_previous_close':signal.to_numpy()[start-1:-1],
      'gross':gross,'net':net,'turnover':turn,'buy_hold_net':bhnet}).to_csv(OUT/'rsrs_timing_daily.csv',index=False,encoding='utf-8-sig')
    text=f'''# RSRS：beta择时对照

标的：{origin}。参考脚本`joinquant_rsrs因子_年均18%收益.py`在当前工作区未找到，本次按任务完整给定公式独立复现，不声称核对过原脚本。
固定n=18，m=1100，带常数OLS，signal=z×beta×R²；>.7持有，<−.7空仓，其余维持。2010—2015只预热，首次开发期开盘前按上一收盘信号启动，未带入预热期持仓。T收盘信号仅在T+1开盘成交；每天最多一次切换，绝无当天新买又卖。末日有仓按最后收盘平仓计费用。
佣金0.03%双边、印花0.1%卖、滑点0.1%双边；分别施加在实际买卖，未重复扣0.36%。单边等价年换手=半买卖权重变化合计×252/日数。年化为实际账户CAGR，与因子表的算术年化不同。

{table(pd.DataFrame(rows))}

这一项测beta择时，不能据此宣称选股alpha。合成指数不能直接买卖，无容量/成分实施成本，因此收益只为代理诊断；没有复刻社区18%的承诺，也没有调参。2023—2025经用户授权用于本轮，不是未使用验证集。

数据缺陷：{DEFECTS}；缺少退市全集、真实历史指数成分。合成指数采用adj_factor复权日收益及高低开相对前一市场日复权收盘，避免原始pct_chg的除权误差。
'''
    (OUT/'rsrs_timing.md').write_text(text,encoding='utf-8')
    write_json(OUT/'rsrs_timing_status.json',{'complete':True,'origin':origin,'thresholds':[.7,-.7],'n':18,'m':1100,'optimized':False})
    print('TIMING COMPLETE',origin,flush=True)


def report():
    f=pd.read_csv(OUT/'all_metrics.csv');main=pd.read_csv(OUT/'总表.csv');random=pd.read_csv(OUT/'random_bench.csv')
    best=main.sort_values('net_long_short',ascending=False).iloc[0];bestlong=main.sort_values('net_long_excess',ascending=False).iloc[0]
    maxima=random[random.h.isin([10,20])].groupby('repeat').agg(max_random_gross=('long_short','max'),max_random_net=('net_long_short','max'),max_random_long_net=('net_long_excess','max'))
    maxima.to_csv(OUT/'random_maxima.csv',encoding='utf-8-sig')
    threshold=float(maxima.max_random_gross.max());threshold_net=float(maxima.max_random_net.max())
    ranked=main.sort_values('net_long_short',ascending=False).drop_duplicates('factor').head(5)
    topnames=ranked.factor.tolist();meta,m=cache_data();eligible=np.load(OUT/'cache'/'eligible.npy',mmap_mode='r')
    splitrows=[];splitdaily=[]
    for h in [10,20]:
        inside,night=split_paths(m,meta,h);total=labels(meta,m,h)
        common=np.isfinite(inside)&np.isfinite(night)&np.isfinite(total)
        error=float(np.nanmax(np.where(common,np.abs((1+inside)*(1+night)-1-total),np.nan)))
        if error>2e-4:raise ValueError(f'Path decomposition failed {error}')
        for name in topnames:
            x=np.load(OUT/'cache'/(name+'.npy'),mmap_mode='r');daily=[]
            for t in range(len(x)-h-1):
                ok=eligible[t]&np.isfinite(x[t])&common[t]
                if ok.sum()<5:continue
                daily.append({'factor':name,'h':h,'date':meta['calendar'][meta['start']+t],
                  'intraday_ic':correlation_ranks(x[t,ok],inside[t,ok]),'overnight_ic':correlation_ranks(x[t,ok],night[t,ok]),'n':int(ok.sum())})
            df=pd.DataFrame(daily);splitdaily.extend(daily)
            intr=float(df.intraday_ic.mean());ov=float(df.overnight_ic.mean());ti=hac_t(df.intraday_ic,h+1);to=hac_t(df.overnight_ic,h+1)
            if ov>0 and to>=2:flag='隔夜有正IC证据；仍是样本内诊断'
            elif intr>0 and ti>=2:flag='不可用（按本轮要求：仅日内有正IC证据）'
            else:flag='两段均未见稳健正IC证据；不等于没有反向信息'
            splitrows.append({'factor':name,'h':h,'intraday_ic':intr,'intraday_ic_hac_t':ti,'overnight_ic':ov,'overnight_ic_hac_t':to,
               'days':len(df),'status':flag,'path_max_error':error})
        print('split complete',h,flush=True)
    splits=pd.DataFrame(splitrows);splits.to_csv(OUT/'top5_decomposition.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(splitdaily).to_parquet(OUT/'top5_decomposition_daily.parquet',index=False)
    toptext='# 前五因子诊断\n\n按全期h10/h20净多空取每因子最好一行，再取五个不同因子；这本身是样本内选择，不是确认。Q5始终因子高值；未翻转负IC因子。\n'
    layer=[]
    for name in topnames:
        d=pd.read_parquet(OUT/'daily'/(name+'.parquet'))
        toptext+=f'\n## {name}\n\n'+table(main[main.factor==name],['factor','h','ic','icir','ic_positive','net_long_short','net_long_excess','annual_turnover','turnover_long'])+'\n\n'
        yr=f[(f.factor==name)&f.h.isin([10,20])&~f.year.isin(['ALL','2016-2022','2023-2025'])]
        toptext+='逐年（收益及换手均为比例数，0.10=10%）：\n\n'+table(yr,['year','h','net_long_short','net_long_excess','annual_turnover','ic'])+'\n\n'
        toptext+=table(splits[splits.factor==name],['h','intraday_ic','intraday_ic_hac_t','overnight_ic','overnight_ic_hac_t','status'])+'\n\n'
        for h in [10,20]:
            a=d[d.h==h]
            for q in range(1,6):layer.append({'factor':name,'h':h,'quantile':q,'gross_annual':a[f'q{q}'].mean()*252/(h+1)})
    pd.DataFrame(layer).to_csv(OUT/'top5_layers.csv',index=False,encoding='utf-8-sig')
    toptext+='\n分层图数据见top5_layers.csv；日内段为入场日至退出日h+1段open→close复利，隔夜为中间h段close→next open复利。两段乘积严格对回总收益，未拿当日往返当策略。HAC t采用固定lag=h+1，处理重叠前瞻标签；只是分解诊断，不能当作独立验证。按要求的“仅日内不可用”标记不等于证明跨夜持有无法获取任何日内收益。\n\n数据缺陷：'+DEFECTS
    (OUT/'top5.md').write_text(toptext,encoding='utf-8')
    x=float(best.net_long_short);to=float(best.annual_turnover);z=float(bestlong.net_long_excess)
    if x<.03:decision='数据无信息（仅限本轮固定正向清单）'
    elif x<=.08:decision='弱有效'
    elif to<5:decision='值得继续'
    elif to>10:decision='高换手幻觉'
    else:decision='待判定：收益超过8%，但换手在500%—1000%，原决策表未覆盖'
    passes=bool(best.long_short>threshold and best.net_long_short>threshold_net)
    long_noise_max=float(maxima.max_random_long_net.max())
    long_pass=bool(z>long_noise_max)
    if not passes:decision+='；最高值未超过十轮随机极值，不认定存在可用信息'
    quote=f'在2016—2025全A日线的本地可见沪深样本上，扣0.36%往返成本后，27个已给定价量因子的最高观测净多空年化为{x:.2%}（{best.factor}，持有h={int(best.h)}日，多空两腿合计单边等价年换手{to:.2%}），最高观测净多头超额为{z:.2%}（{bestlong.factor}，h={int(bestlong.h)}）。据此判定：{decision}。'
    cols=['factor','h','ic','icir','ic_positive','long_short','annual_turnover','net_long_short','turnover_long','net_long_excess','q5_label_coverage']
    text='# 价量因子普查结论\n\n'+quote+'\n\n'+table(main.sort_values('net_long_short',ascending=False).head(10),cols)+'\n\n'
    repair=read_json(OUT/'adjustment_repair_summary.json')
    text+='## 先说明输入修复\n\n发现源adj_factor部分记录临时回落为1后恢复，造成假涨跌，例如300506在2025-10-10因子1、10-13恢复4.844，价格3.92→3.80却会计算出数倍收益。原始试算作废并保存于invalid-raw-adjustment/，不把它当有效因子试验。\n\n'
    text+=f'在复算前另行预注册数据修复规则（data_repair_preregistration.json）：只处理原始因子恰为1、前期有效因子>1且当日pre_close不支持真实重置的记录，以前因子×前原始收盘/当日pre_close递推；只用当时可知信息，不看未来恢复值、不按收益阈值删样本。共修复{repair["repaired_rows"]}条：{repair["by_year"]}。原始日线文件未修改，所有因子和随机对照统一复算。完整逐条清单在adjustment_repairs.csv；仍依赖pre_close参考价正确，非独立公司行为校验，其他未识别错误可能仍存在。\n\n'
    text+='## 范围与完整性\n\n任务标称30个，实际公式7+5+4+5+3+3=27个。全报27×2=54条主结果；h2/h5以及全部年度在all_metrics.csv。不杜撰三个因子，不调窗口/阈值，不翻转因子方向。2016—2022旧开发段和2023—2025新增段另列。用户明确允许后三年；它们不再是本轮未使用验证样本。2010—2015仅预热。\n\n'
    suffix_counts=pd.Series(meta['symbols']).str[-2:].value_counts().to_dict()
    text+=f'本地覆盖2010—2025共{len(meta["symbols"])}个曾出现的A证券代码，交易所数量{suffix_counts}；本次没有北交所记录，退市全集也未核实。本报告“全A”基准具体指这些历史文件每天可见且有成交的沪深A股代理，不能声称覆盖完整历史全A。\n\n'
    original=f[(f.year=='2016-2022')&f.h.isin([10,20])].sort_values('net_long_short',ascending=False)
    text+='2016—2022信号年段的前五行，仅作范围对照，不重选另一套公式。年度按T信号日归属，年末持有可以跨年；这个子段不是复刻原来“2023一次不碰”的研究（本轮已获授权使用2023—2025）：\n\n'+table(original.head(),cols)+'\n\n'
    text+='## 随机排序对照\n\n每个因子每天在原有有限因子股票集合中随机重排，十个固定种子，每轮都覆盖27因子；保留日期、收益和缺失结构。random_bench.csv含270×2=540条全期随机结果。每轮主持有期最大值：\n\n'+table(maxima.reset_index())+'\n\n'
    text+=f'随机最高毛多空年化{threshold:.2%}，随机最高净多空{threshold_net:.2%}；真实最高对应毛多空{best.long_short:.2%}、净多空{x:.2%}。超过全部十轮随机极值={passes}。十轮分辨率只能到1/11，不能包装为严格5%显著性；还未做PBO、未用独立样本确认。\n\n'
    text+='## 换手与成本\n\n本表为横截面因子体检，不是组合回测。毛收益取T+1开盘到T+1+h收盘，算术年化乘252/(h+1)；各日标签重叠，不能当独立交易或实际CAGR。Q5/Q1目标等权，按h+1个交错调仓相位比较前后持仓，前期权重按复权价格漂移，半L1计单边等价换手；多空成本对两腿分别计，单做多只对Q5计。不存在把已扣过成本的标签再扣0.36%的双重计费。\n\n'
    text+=f'最高净多空行的“不抵扣重复持仓、每期完整往返”对照为{best.full_roundtrip_net_long_short:.2%}；对应净多头超额对照为{best.full_roundtrip_net_long_excess:.2%}。它揭示净值对换手节省假设的敏感性；换手调整估计未模拟收盘换仓到下一开盘之间的跳空、停牌/涨跌停成交，不能声称直接可赚。上市不足250日用首次出现后市场交易日龄代理。未来缺失标签不参与分组，只在分组后计算可观测样本均值，覆盖率已报；这仍可能有可得样本偏差、幸存者和退市损失遗漏，不能作为实际可交易alpha。\n\n'
    text+='基准是当日全部可观测、有成交A股等权毛收益，未先过滤年龄和流动性。另报eligible_long_excess控制被筛选股票池差异；扣市场仅是等权超额，没有市值/行业/beta风险中性化，不能严格称纯alpha。若存在稳定负IC，那也是方向相反的预测信息，不等于数据没有信息；本轮固定Q5−Q1不翻方向，因此“最高正向净值”更不能当作全部价量信息上限。\n\n'
    text+='## 下一步决定\n\n'
    if passes and z>0 and long_pass:
        text+='本轮有样本内正向信息线索；只允许下一轮登记后做组合构建、PBO、可成交性与容量检查，不把最高行叫最优策略。是否足以支持只做多，要看净多头超额和top5隔夜分解；净多空不是可做空收益承诺。'
    else:text+='本轮没有足够证据支持直接构建只做多策略；不能靠翻方向、补三个新因子、调整窗口来挽救本轮。'
    text+=f'随机十轮最大净多头超额为{long_noise_max:.2%}；真实最高净多头超额超过它={long_pass}。上文档位沿用任务的多空阈值，实际只做多的决定以净多头超额为依据。'
    text+='最高观测值只约束本轮这27个固定正向因子、五分组与评价口径，不是全部价量数据的理论上限，也不能推出新增公告/财务等独立信息必然没有价值。是否付费补数据需按新数据的覆盖、时间戳和预注册小样本增量检验决定，本轮不支持“低于3%所以所有数据补充都白补”的推断。\n\n'
    text+='RSRS附任务见rsrs_timing.md，它仅测beta择时。\n\n数据缺陷：'+DEFECTS+'；没有退市全集、时点ST和真实上市日期，不能声称剔除了ST或完全消除了幸存者偏差。2026未参与本次。\n'
    (OUT/'结论.md').write_text(text,encoding='utf-8')
    write_json(OUT/'result_summary.json',{'complete':True,'factor_count':27,'main_rows':len(main),'max_observed_net_ls':x,
      'max_ls_factor':best.factor,'max_ls_h':int(best.h),'max_ls_annual_turnover':to,'max_observed_net_long_excess':z,
      'best_long_factor':bestlong.factor,'best_long_h':int(bestlong.h),'random_max_gross':threshold,'random_max_net':threshold_net,
      'exceeds_random_extremes':passes,'decision':decision,'top5':topnames})
    print(quote,flush=True)


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    main=pd.read_csv(OUT/'总表.csv');layers=pd.read_csv(OUT/'top5_layers.csv')
    fig,axes=plt.subplots(1,2,figsize=(14,10),sharey=True)
    y=np.arange(len(FACTORS))
    for ax,h in zip(axes,[10,20]):
        a=main[main.h==h].set_index('factor').reindex(FACTORS)
        ax.barh(y-.17,a.net_long_short*100,height=.32,label='净多空（两腿成本）',color='#376f9a')
        ax.barh(y+.17,a.net_long_excess*100,height=.32,label='净多头超额',color='#d7953b')
        ax.axvline(0,color='black',linewidth=.8);ax.set_yticks(y,FACTORS);ax.invert_yaxis()
        ax.set_xlabel('年化评价值（%，非实际组合CAGR）');ax.set_title(f'h={h}：固定高值Q5方向');ax.grid(axis='x',alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('2016—2025价量因子普查：全部27因子，无方向翻转',fontsize=14)
    fig.tight_layout();fig.savefig(OUT/'全因子净值对照.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(len(layers.factor.unique()),1,figsize=(10,14),sharex=True)
    for ax,name in zip(axes,layers.factor.unique()):
        for h,color in [(10,'#376f9a'),(20,'#d7953b')]:
            a=layers[(layers.factor==name)&(layers.h==h)]
            ax.plot(a['quantile'],a.gross_annual*100,marker='o',label=f'h={h}',color=color)
        ax.axhline(0,color='black',linewidth=.7);ax.set_title(name,loc='left');ax.set_ylabel('毛收益年化（%）');ax.grid(alpha=.2);ax.legend()
    axes[-1].set_xticks([1,2,3,4,5],['Q1低值','Q2','Q3','Q4','Q5高值'])
    fig.suptitle('Top5分层形状：毛前瞻收益，不是扣费策略净值',fontsize=14)
    fig.tight_layout();fig.savefig(OUT/'top5分层.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='timing':timing()
    elif len(sys.argv)>1 and sys.argv[1]=='plots':plots()
    else:report();plots()
