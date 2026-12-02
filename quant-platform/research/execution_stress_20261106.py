"""Fixed historical first-minute capacity stress; never an alpha search or fill proof."""
from pathlib import Path
from datetime import datetime,timezone
import importlib,hashlib
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import simulate,stats
from research.dip_execution_research import execution_cache

OUT=Path('reports/iter-v2/research-continuation-20261106/execution-stress')
MODULES=['context_rank_20261106','year_delete_ensemble_20261106','tail_context_20261106','temporal_rank_20261106','daily_vwap_rank_20261106']


def main():
    source=execution_cache();paths=[source/(n+'.npy') for n in ['adjusted_prices','raw_prices','share_caps']]
    if not (OUT/'frozen.json').exists():
        write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'scope':'onefixedexecutionstress,notnewmodelorparameterchoice','sources':MODULES,
          'stress':'BUY atrecorded09:30openagreeswithdailyopen andpositiveobservedbarvolume;min originaldailycap AND5%prior20same-clocksharevolume; prices/caps useexistingR31mode0cache. Currentbarvolumeonlyunavailableprintcheck,neverusedorder sizing.',
          'sell':'unchangedlegacydailyopen,notminute-capped;assumptionstillaweaknecessarycheck,notauctionproof','interval':'2018..2025ONLY,2026minutecoverageincomplete,doNOTclaim2026stress','newthresholds':False,
          'prediction':'greaterexecutionconstraints mayreduce investedcapital andreturn;anydailygoalnotpreservedunderfixedcapacitystress cannotbeclaimedtradable. Do not retune queues,slip/caps orchoosemodelsfromstressoutcomes.',
          'source_cache_fingerprints':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'oldsessionrepair':read_json(source/'repair.json'),'hypothesis_count_new':0})
    meta,a,dates,oldD=load_data();lo=int(np.searchsorted(dates,'2018-01-01'));execution=tuple(np.load(p,mmap_mode='r')[0] for p in paths);rows=[];ledger=[]
    for name in MODULES:
        mod=importlib.import_module('research.'+name)
        if not (mod.OUT/'result.json').exists():continue
        mod.install_models(a)
        params=mod.configurations()
        for p in params:
            if p['trial_id']==0 and rows:continue
            model=p['model'];tail=name=='tail_context_20261106' and model==1
            ranks=a['modelranks'][model] if name!='tail_context_20261106' else a['ranks'];orders=a['modelorders'][model] if name!='tail_context_20261106' else a['prediction_orders']
            z=simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],lo,oldD,10,20,0,4,1.,100000.,True,False,
              target_weights=a['tail_probability_budget'] if tail else None,rebalance_topup=False,entry_execution=execution,external_risk_trim=tail,risk_trim_proportional=tail)
            tr=z[5];buys=tr[tr[:,2]>0]
            for row in buys:
                t,s=int(row[0]),int(row[1]);assert row[3]<=execution[2][t,s]+.01
            assert (100000+tr[:,5].cumsum()).min()>=-1e-6;assert (tr[tr[:,2]<0,8]>=1).all();assert (buys[:,3]%100==0).all()
            d=pd.read_csv(mod.OUT/'all-results.csv');original=d[d.trial_id==p['trial_id']].iloc[0]
            rows.append({'source':name,'trial_id':p['trial_id'],'name':p['name'],'daily_cagr':original.full_cagr,'daily_drawdown':original.full_drawdown,'minute_cap_cagr':stats(z[0])['cagr'],'minute_cap_drawdown':stats(z[0])['drawdown'],'mean_exposure':z[2].mean(),'completed_holdings':int(z[4][0]),'fills':len(tr),'historical_buycap_all_valid':True,'auction_fills_proved':False})
            pd.DataFrame({'date':dates[lo:oldD],'return':z[0],'equity':z[1]}).to_csv(OUT/(name+f'-trial{model}-equity.csv'),index=False,encoding='utf-8-sig');pd.DataFrame(tr,columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete']).to_csv(OUT/(name+f'-trial{model}-trades.csv'),index=False,encoding='utf-8-sig')
            ledger.append({'source':name,'trial_id':model,'behavior_hash':digest(np.round(tr[:,:7],8).tolist()),'engine_sha256':hashlib.sha256(Path('research/target_return_research.py').read_bytes()).hexdigest(),'data_version':read_json('reports/iter-v2/target-return/frozen.json')['data_version']})
    f=pd.DataFrame(rows);f.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig');write_json(OUT/'result.json',{'complete':True,'rows':len(f),'engine_calls':len(f)+1,'new_alpha_hypotheses':0,'not_certified_auction_fills':True,'no2026claim':True})
    display=f[['name','daily_cagr','daily_drawdown','minute_cap_cagr','minute_cap_drawdown']].copy();display.iloc[:,1:]*=100
    (OUT/'结论.md').write_text('# 固定分钟量能压力检查\n\n'+display.to_markdown(index=False,floatfmt='.2f')+'\n\n数字为百分数；共同区间2018—2025，原费用不变。只加强买入前20日同分钟股数量能限制及开盘报价核对，没有增加成交量、降低滑点或改选股。容量来自此前市场日，不用当日整分钟总成交量决定可下数量。实际当日无成交印证不能成交，但这只是历史撮合必要条件，不是实时可执行证明。卖出仍为原日线模型，不能称完整分钟引擎复核，未对2026不完整分钟覆盖声称验证。模型不会根据压力结果回头调队列、容量、因子或参数。\n',encoding='utf-8')
    print(display.to_string(index=False),flush=True)


if __name__=='__main__':main()
