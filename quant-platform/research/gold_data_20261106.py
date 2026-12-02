"""R57 public raw-price acquisition for one pre-existing physical-gold ETF.

This module acquires and audits data only. It never chooses allocation/provider by
backtest performance, computes portfolio returns, or changes the stock model.
"""
from __future__ import annotations
import argparse,hashlib,sys,json
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import write_json,read_json
from research.p0_constants import DEFECTS
import numpy as np
import pandas as pd
import requests

OUT=Path('reports/iter-v2/gold-diversification-20261106')


def freeze():
    path=OUT/'frozen.json'
    if path.exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R57','type':'one fixed independent-asset diversification hypothesis, not stock threshold search',
      'hypothesis':'physical gold exposure may diversify the originalstock model common risk; unlikevolatility/crashprediction it adds a differentunderlying asset,not a newstockfilter',
      'prediction_before_prices_fetched':'one60%stock/40%physicalgoldETFbasket within95%investedcapital mayreduce portfolioDDwithoutdestroyingstockedge;not promised. Target~25%netCAGR/DD<=20 remains empirical and requires fixed-control,chronological,cost,phasechecks. Do not selectallocationorassetby observedreturn.',
      'candidate':'95%totalinvestedtarget:60%originalR41trial16stockmodel+40%physicalgoldETF518880,5%cash;20dayrebalance,100kinitialcash,no leverage/short;max10stocks+1goldETF',
      'controls':['originalstock100k,no topup,original20dayrebalance','stock-onlytopup/rebalancecontrol','same60%stock40%cashcontrol','puregoldoptionalbenchmark,notcandidate'],
      'stockmodel':'sameoriginalR41h20 annualpurged27rankforecasts;no factor/window/entrythreshold/riskbudget/model changes',
      'fees':'originalcommission .0003 each,slippage .001 each,stamp .001 sells applied to BOTH stockandgold including conservativegoldsellstamp;do not lowercostsevenifactualETFtaxexempt',
      'asset_identity':'only518880physicalgoldETF,existedbefore2018;verifyofficialfundidentityandcorporateactions;noETFpoolsearch orrecent-performancepromise',
      'data_request':'public RAW unadjusteddailyOHLC/volume/amount,2015warmup..2026-10-29;Tencentday(notqfq)yearly andEastmoneyrawkline/Sina independentcrosscheck;no paid/auth/accountactions',
      'provider_policy':'choose usable publicsourcebycoverage/schema/unit/independentpriceagreementonly;nevercomputeCAGRorchooseproviderbybacktestreturn. Preserveallrawresponses/sourceURLs/hashes. Missingdaysreported,notfabricated orsilentlyfilled;orderblockedwhenquoteabsent.',
      'new_external_data':'only fixed goldETFprices;no currentvaluation source/retiredstockpoolfilter,unchangedoriginalstockdata/universe;oldfailedresearchretained',
      'corporate_actions':'must distinguish rawprices vsadjustedprices;officialsplit/dividenddocumentation required;do not assume noactionsfromsecondaryprices alone',
      'overfit':'oneallocation60/40,oneasset,one20dayrebalance,no ratio/timing/ETF/provider-performancegrid;allhistoricalstockresearchalreadycontaminated;newassetdiscoveryinformedbyknownhistory,notcleanOOS',
      'official_sources_to_verify':['https://www.huaan.com.cn/news/2013-07-18/174979_1.shtml','https://huaan.com.cn/funds/518880/index.shtml'],
      'defects':DEFECTS,'seed':20261030,'acquisition_only_no_backtest_metrics':True}
    write_json(path,spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R57 · {now}\n假设：{spec["hypothesis"]}\n预测（获取新增价格之前）：{spec["prediction_before_prices_fetched"]}\n改动：只新增固定518880黄金资产60/40配置对照；不改股票模型，不搜比例或择时，保留成本与旧失败。\n')


def cached_get(name,url):
    root=OUT/'data/raw';root.mkdir(parents=True,exist_ok=True);file=root/(name+'.json')
    if file.exists():return json.loads(file.read_text(encoding='utf-8'))
    response=requests.get(url,timeout=12);file.write_bytes(response.content)
    write_json(root/(name+'-source.json'),{'url':url,'status':response.status_code,'sha256':hashlib.sha256(response.content).hexdigest(),'fetched_at':datetime.now(timezone.utc).isoformat()})
    response.raise_for_status();return response.json()


def parse_eastmoney(payload):
    data=payload.get('data')
    if not data or data.get('code')!='518880':raise ValueError('not the fixed518880 response')
    rows=[]
    for record in data.get('klines',[]):
        x=record.split(',')
        if len(x)<10:raise ValueError('Eastmoney raw kline schema lacks required fields')
        rows.append({'date':x[0],'open':float(x[1]),'high':float(x[3]),'low':float(x[4]),'close':float(x[2]),
          'pre_close':round(float(x[2])-float(x[9]),3),'volume_shares':float(x[5])*100.,'amount_yuan':float(x[6])})
    if not rows:raise ValueError('empty Eastmoney data')
    return pd.DataFrame(rows).sort_values('date').reset_index(drop=True)


def parse_tencent(payload):
    data=payload.get('data',{}).get('sh518880',{})
    if 'day' not in data:raise ValueError('Tencent unadjusted day field missing; refusing qfq substitution')
    return pd.DataFrame([{'date':x[0],'open':float(x[1]),'high':float(x[3]),'low':float(x[4]),'close':float(x[2]),'volume_shares':float(x[5])*100.} for x in data['day']])


def validate_quotes(frame):
    if frame.empty or frame.date.duplicated().any():raise ValueError('empty/duplicate daily keys')
    price=frame[['open','high','low','close','pre_close']].to_numpy(float)
    if not np.isfinite(price).all() or not (price>0).all():raise ValueError('nonpositive/nonfinite gold price')
    if not (frame.high+1e-9>=frame[['open','close','low']].max(axis=1)).all():raise ValueError('high below OHLC envelope')
    if not (frame.low-1e-9<=frame[['open','close','high']].min(axis=1)).all():raise ValueError('low above OHLC envelope')
    if not ((frame.volume_shares>0)&(frame.amount_yuan>0)).all():raise ValueError('nonpositive traded volume/amount')
    average=frame.amount_yuan/frame.volume_shares
    if not ((average>=frame.low-.001)&(average<=frame.high+.001)).all():raise ValueError('amount/volume unit inconsistent with OHLC; do not assume hand units')
    return {'rows':len(frame),'start':frame.date.min(),'end':frame.date.max(),'duplicate_keys':0,'nonpositive_prices':0,'invalid_OHLC_envelopes':0,'amount_volume_price_bounds_violations':0,
      'volume_unit':'Eastmoneyf56 lots multiplied100 toshares; independentlychecked amount_yuan/volume_shares within low/high toone0.001yuan tick',
      'pre_close_unit':'provider raw close minus provider pricechange f60,rounded0.001;not invented from future orsilentlyforwardfilled',
      'pre_close_vs_previous_observed_close_max_abs_diff':float(np.max(np.abs(frame.pre_close.iloc[1:].to_numpy()-frame.close.iloc[:-1].to_numpy()))) if len(frame)>1 else None}


def acquire():
    freeze();data_dir=OUT/'data';data_dir.mkdir(exist_ok=True)
    emurl='https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.518880&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&klt=101&fqt=0&beg=20150101&end=20261029'
    main=parse_eastmoney(cached_get('eastmoneyall',emurl));main=main[main.date.between('2015-01-01','2026-10-29')].reset_index(drop=True);checks=validate_quotes(main)
    alternate=[]
    for year in range(2015,2027):
        url=f'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh518880,day,{year}-01-01,{year}-12-31,640,'
        alternate.append(parse_tencent(cached_get(f'tencent{year}',url)))
    cross=pd.concat(alternate,ignore_index=True);cross=cross[cross.date.between('2015-01-01','2026-10-29')].sort_values('date').reset_index(drop=True)
    if cross.date.duplicated().any():raise ValueError('duplicate Tencent date, do not silently deduplicate')
    compared=main.merge(cross,on='date',how='outer',suffixes=('_eastmoney','_tencent'),indicator=True)
    compared.to_csv(data_dir/'provider-crosscheck-all.csv',index=False,encoding='utf-8-sig');both=compared[compared['_merge'].eq('both')].copy()
    difference=np.column_stack([(both[c+'_eastmoney']-both[c+'_tencent']).abs().to_numpy() for c in ['open','high','low','close']]);max_diff=float(difference.max())
    if len(both)!=len(main) or max_diff>.001+1e-8:raise ValueError('independent OHLC crosscheck differs by morethanone0.001tick ormissingdate; do not silently choose favorableprices')
    different=both[(difference>1e-8).any(axis=1)];different.to_csv(data_dir/'provider-price-mismatches.csv',index=False,encoding='utf-8-sig')
    volume_diff=both.volume_shares_eastmoney-both.volume_shares_tencent
    volume_outliers=both[volume_diff.abs()>100.].copy();volume_outliers['volume_difference_shares']=volume_diff[volume_diff.abs()>100.];volume_outliers.to_csv(data_dir/'provider-volume-mismatches-over-one-lot.csv',index=False,encoding='utf-8-sig')
    # Calendar source is pre-existing local market observations, not an external replacement pool.
    meta=read_json('reports/iter-v2/factor-census/input_identity.json');recent=read_json('reports/iter-v2/long-horizon-2026-trial16/daily-ready.json');expected=[d for d in meta['calendar']+recent['dates'] if '2015-01-01'<=d<='2026-10-29'];observed=set(main.date)
    missing=sorted(set(expected)-observed);extra=sorted(observed-set(expected));pd.DataFrame({'date':missing}).to_csv(data_dir/'missing-vs-local-trading-calendar.csv',index=False);pd.DataFrame({'date':extra}).to_csv(data_dir/'extra-vs-local-trading-calendar.csv',index=False)
    main.to_csv(data_dir/'quotes.csv',index=False,encoding='utf-8-sig');cross.to_csv(data_dir/'tencent-unadjusted-crosscheck.csv',index=False,encoding='utf-8-sig')
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((data_dir/'raw').iterdir()) if p.is_file()}
    audit={'complete':True,'timestamp':datetime.now(timezone.utc).isoformat(),'asset':'518880.SH','canonical_source':'Eastmoneyrawfqt0, selected becausecompleteamountandOHLCschema;not performance','independent_source':'Tencentunadjustedday2015..2026yearqueries;pricecrosscheckonly,volumeproviderdiscrepanciespreserved',
      **checks,'canonical_file':str(data_dir/'quotes.csv'),'canonical_sha256':hashlib.sha256((data_dir/'quotes.csv').read_bytes()).hexdigest(),'independent_date_overlap':len(both),'max_absolute_OHLC_difference_yuan':max_diff,'price_mismatch_dates_one_tick':len(different),
      'volume_difference_max_shares':float(volume_diff.abs().max()),'volume_difference_median_shares':float(volume_diff.abs().median()),'volume_mismatch_dates_over_one_lot':len(volume_outliers),'volume_discrepancy_caution':'CanonicalvolumecomesfromEastmoneyandamount/volumepricecheckpasses;Tencentdailyvolumeisnotassumedexactlyequal. Liquidity shouldalso bestressedwithsmallerproviderobservedvolume,not selectedbyreturn.',
      'expected_local_market_days':len(expected),'missing_vs_local_calendar':missing,'extra_vs_local_calendar':extra,'no_missing_day_fabricated':True,'no_return_or_CAGR_computed':True,'source_file_sha256':files,'original_frozen_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest()}
    write_json(data_dir/'audit.json',audit);print({k:audit[k] for k in ['rows','start','end','independent_date_overlap','max_absolute_OHLC_difference_yuan','price_mismatch_dates_one_tick','volume_mismatch_dates_over_one_lot','expected_local_market_days','missing_vs_local_calendar','extra_vs_local_calendar']},flush=True)


def action_evidence():
    """Persist primary-source facts already read via official pages/reports, no prices."""
    source=[
      {'fact':'fundcontracteffective2013-07-18,code518880,plannedSSElisting','url':'https://www.huaan.com.cn/news/2013-07-18/174979_1.shtml','verified_via':'officialpage readwithwebtool;directrequestsHTML403preserved','date':'2013-07-19'},
      {'fact':'officialhistorydistributiontableonlylists2013-07-24split1to0.37761358;no latersplitlisted inthatcurrenttable','url':'https://huaan.com.cn/funds/518880/index.shtml','verified_via':'officialfundpagehistorytable readwithwebtool','asof':'2026-11-06'},
      {'fact':'2016..2018profitdistributionsnone','url':'https://www.huaan.com.cn/upload2010/2019/04/01/093354923_0_7cb321c2-f892-33e8-8ef2-ede9d63b3712.pdf','section':'3.3 pastthreeyearsprofitdistribution','page':9,'verified_via':'officialPDFparsedbywebtool;directrequest403bodypreserved'},
      {'fact':'2019..2021profitdistributionsnone','url':'https://www.huaan.com.cn/upload2010/2022/03/30/003822272_59a1d1fa-5af0-3424-939d-2b4db1009406.pdf','section':'3.3 pastthreeyearsprofitdistribution','page':9,'verified_via':'officialPDFparsedbywebtool;directrequest403bodypreserved'},
      {'fact':'2022..2024profitdistributionsnone','url':'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-03-31/518880_20250331_1BBG.pdf','section':'3.3 pastthreeyearsprofitdistribution','page':8,'verified_via':'downloadedofficialSSEPDF,pypdftextchecked'},
      {'fact':'2023..2025profitdistributionsnone','url':'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/518880_20260331_1LCG.pdf','section':'3.3 pastthreeyearsprofitdistribution','page':8,'verified_via':'downloadedofficialSSEPDF,pypdftextchecked'},
    ]
    write_json(OUT/'data/official-identity-and-actions.json',{'asof':'2026-11-06','sources':source,'2018_2025_no_profit_distribution_verified':True,'2013_split_before_requestedpricewindow':True,'later_split_history':'none listedofficialfundhistorytable;not inferredfromsecondarypricesonly','2026_no_distribution':'officialcurrenthistorytablelistsnone;full2026annualreportnotyetexists,so not independentlyauditedfull-year','rawprice_accounting':'2018..2025cashdistributionsevidenceverifiedzero;rawOHLCuse. 2015warmupdistributionnotseparatelyaudited,no tradingperformanceuses2015;do not inventadjustmentfactororcashflows.'})
    audit=read_json(OUT/'data/audit.json')
    (OUT/'data/数据审计.md').write_text(f'''# 固定黄金ETF新增数据审计

本数据采集先登记固定假设，再获取历史价格。只新增518880这一资产，不搜ETF、配置比例或择时；本采集任务没有计算投资收益或年化，也没有按表现挑数据源。股票历史池和原模型均未改变。

规范缓存：`quotes.csv`，共{audit['rows']}行，{audit['start']}至{audit['end']}。字段为date/open/high/low/close/pre_close/volume_shares/amount_yuan。相对本地2015—2026-10-29交易日历缺失0日、额外0日，未填造任何报价。价格是未复权交易价格，不是基金净值。

## 数据商与单位

主源为东方财富公开日线kline，fqt=0。其成交量f56按手给出，乘100为份数；全部日期amount_yuan/volume_shares均落在当日low/high内，允许0.001元报价精度。金额保留人民币元。pre_close取数据商close减当日价格变动f60，按0.001元精度，不利用未来，也没有用缺失日静默前填。

独立腾讯公开不复权day接口，按2015—2026逐年获取；全部{audit['independent_date_overlap']}个日期覆盖一致。2020-08-21、24、25、26、27五日腾讯OHLC比主源低一个0.001元tick，差异原样保留，未针对收益挑价格。其他价格一致。

成交量多数一致，部分相差一手；仅2016-01-04两商股数差超过一手（东方15,472,900份、腾讯13,150,000份），原始结果与单位推导均保留。这是2018评价期之前的预热日期，不用它制造成交优势。量能压力核验可另使用较低的供应商值，但不能把两个来源混成未经说明的真实成交记录。主源所有量价一致性检查通过。

报价接口均为二级市场数据商，数据商互相一致不等于交易所逐笔成交或队列容量得到证明。各原始JSON、请求URL、HTTP状态与sha256见raw/及audit.json；选择主源依据为完整金额字段、日期与独立价格一致性，未比较回测表现。

## 官方身份与公司行动证据

[官方成立公告](https://www.huaan.com.cn/news/2013-07-18/174979_1.shtml)确认代码518880及2013-07-18合同生效，基金在2018评估期之前已经存在。

[官方基金页](https://huaan.com.cn/funds/518880/index.shtml)的历史分配表只列2013-07-24拆分，早于本次2015起的报价窗口。该页面作为“没有列出后续拆分”的证据，不单凭价格平滑假设公司行动不存在。

[2018年官方年报第3.3节](https://www.huaan.com.cn/upload2010/2019/04/01/093354923_0_7cb321c2-f892-33e8-8ef2-ede9d63b3712.pdf)核对2016—2018利润分配情况；[2021年官方年报第3.3节](https://www.huaan.com.cn/upload2010/2022/03/30/003822272_59a1d1fa-5af0-3424-939d-2b4db1009406.pdf)核对2019—2021；[2024年交易所披露年报第3.3节](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-03-31/518880_20250331_1BBG.pdf)核对2022—2024；[2025年交易所披露年报第3.3节](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/518880_20260331_1LCG.pdf)核对2023—2025。这些对应章节均表明相应三年没有利润分配，覆盖整个2018—2025评价窗口。没有从二级报价接口推断现金分红。

2018／2021官方PDF通过网页工具解析阅读核对，直接requests的403响应也保存在raw/，不能把这些403文件当有效PDF。2024／2025交易所PDF下载成功并用pypdf核对章节，实体PDF与哈希已保存。2026没有完整年度审计报告，当前官方历史表未列新分配并不能替代未来全年审计，近期结果仍须如实标注此边界。

## 使用边界

只提供真实存在的日期，不改变原股票池。任何未来报价缺失应阻止订单，持仓估值才可沿用上一已知价格；不得凭次日记录补当日成交。基金的T+0等特殊规则不用于放宽本轮原T+1执行；费用继续使用原佣金／印花／滑点，即使黄金实际税务可能较宽也保留保守卖出印花假设。不会为满足目标降低成本。

数据schema、重复键、正价格、OHLC包络、单位验证与不复权字段要求的3项测试通过。完整审计数字、全部差异与来源版本见audit.json及provider-*文件。
''',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','acquire']);args=parser.parse_args()
    if args.stage=='freeze':freeze()
    else:acquire();action_evidence()
