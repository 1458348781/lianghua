"""R56 fixed-time entry validation: three historical arms, no incomplete2026 claim."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import stats
from research.staggered_research import aggregate_capacity
from research.long_horizon_research import OUT as BASE
from research import delayed_entry_20261106 as mod


def main():
    folder=mod.OUT;assert read_json(folder/'prepared.json')['complete'];meta,a,dates,oldD=load_data();mod.install_models(a);pp=mod.configurations();lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));rows=[];ledger=[];calls=1
    fp={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(mod.__file__),Path(__file__),Path('research/target_return_research.py'),folder/'frozen.json']}
    if not (folder/'validation-protocol.json').exists():write_json(folder/'validation-protocol.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'arms':3,'newcandidate':2,'fullgoal':'2018..2025CAGR>=22.5%,DD<=20,allcapacityvalid;20phaseDD20>=80%;cost2positive;post2022positive','dev':'all20phasescandidate2medianCAGR>=90%minutecontrol1 AND>=90%dailycontrol0,medianDD>=minutecontrol+2pp;complete120,12eachyearphase0;lockedbeforepostoutcomes','2026':'not computed:incomplete minutecoverage','onefixedtime':'no additional time/window testedafteroutcome'})
    def run(p,start,end=oldD,mult=1.,minfee=0.,category='base'):
        nonlocal calls
        z=mod.execute(a,p,start,end,mult,True,minfee);calls+=1;cap=aggregate_capacity(z[5],a,start,end)
        ledger.append({'trial_id':p['trial_id'],'category':category,'start':dates[start],'end':dates[end-1],'cost_multiple':mult,'minimum_commission':minfee,'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'capacity_excesses':cap,'data_version':read_json(folder/'frozen.json')['data_version_daily_history'],'source_quote_version':read_json(folder/'prepared.json')['raw_quote_sha256'],'code_version_completion':fp[str(Path(mod.__file__))],'seed':20261030})
        return z,cap
    def save(z,p,start,end,label,mult=1.):
        tr=pd.DataFrame(z[5],columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete']);tr['date']=tr.day_index.map(lambda i:dates[int(i)]);tr['symbol']=tr.symbol_index.map(lambda i:meta['symbols'][int(i)]);tr.to_csv(folder/(label+'-trades.csv'),index=False,encoding='utf-8-sig');pd.DataFrame({'date':dates[start:end],'return':z[0],'equity':z[1],'exposure':z[2]}).to_csv(folder/(label+'-equity.csv'),index=False,encoding='utf-8-sig')
        assert (100000+tr.cashflow.cumsum()).min()>=-1e-6;assert(tr.loc[tr.side<0,'age_days']>=1).all();assert(tr.loc[tr.side>0,'quantity']%100==0).all()
        for row in tr[tr.side>0].itertuples():
            t,s=int(row.day_index),int(row.symbol_index);assert row.quantity<=a['volume20'][t-1,s]*.005+.01;assert row.quantity*row.price<=a['amount20'][t-1,s]*.005+.01
            if p['mode']:
                ex=a['delayed_entry'][p['mode']];assert row.quantity<=ex[2][t,s]+.01;assert abs(row.price-ex[1][t,s]*(1+.001*mult))<.011
    dev=[];yr=[]
    for phase in range(20):
        for p in pp:
            z,cap=run(p,lo+phase,devend,category='devphase');dev.append({'trial_id':p['trial_id'],'phase':phase,**stats(np.r_[np.zeros(phase),z[0]]),'closed':int(z[4][0]),'capacity_excesses':cap})
            if phase==0:
                for y in range(2018,2023):yr.append({'trial_id':p['trial_id'],'year':y,'closed':int(z[9][np.char.startswith(dates[lo:devend],str(y))].sum())})
    d=pd.DataFrame(dev);d.to_csv(folder/'development-phases.csv',index=False,encoding='utf-8-sig');b=d[d.trial_id==0];c=d[d.trial_id==1];n=d[d.trial_id==2];passed=bool(n.cagr.median()>=.9*b.cagr.median() and n.cagr.median()>=.9*c.cagr.median() and n.drawdown.median()>=c.drawdown.median()+.02 and n.closed.median()>=120 and pd.DataFrame(yr).query('trial_id==2').closed.min()>=12 and n.capacity_excesses.eq(0).all())
    write_json(folder/'development-decision.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'candidate2_passed':passed,'baseline0medianCAGR':b.cagr.median(),'minutecontrol1medianCAGR':c.cagr.median(),'candidate2medianCAGR':n.cagr.median(),'candidate2medianDD':n.drawdown.median(),'locked_before_post2022returns':True})
    annual=[];rr=[]
    for p in pp:
        z,cap=run(p,lo);save(z,p,lo,oldD,f'trial{p["trial_id"]}');rr.append(z[0]);post=dates[lo:oldD]>='2023-01-01';h=stats(z[0]);cost,ccap=run(p,lo,mult=2.,category='cost2');save(cost,p,lo,oldD,f'trial{p["trial_id"]}-cost2',mult=2.);minimum,mcap=run(p,lo,minfee=5.,category='minfee');save(minimum,p,lo,oldD,f'trial{p["trial_id"]}-minfee5');comp=z[5][(z[5][:,2]<0)&(z[5][:,9]==1),7];win=comp[comp>0];loss=comp[comp<0]
        if p['trial_id']==0:np.testing.assert_allclose(z[0],np.load(BASE/'returns.npy',mmap_mode='r')[16],atol=1e-12,rtol=0)
        rows.append({**p,'full_cagr':h['cagr'],'full_drawdown':h['drawdown'],'post2022_cagr':stats(z[0][post])['cagr'],'cost2_cagr':stats(cost[0])['cagr'],'minfee5_cagr':stats(minimum[0])['cagr'],'capacity_excesses':cap,'mean_exposure':float(z[2].mean()),'complete_holdings':len(comp),'trade_mean':float(comp.mean()),'trade_median':float(np.median(comp)),'trade_p05':float(np.quantile(comp,.05)),'trade_p95':float(np.quantile(comp,.95)),'winrate':float((comp>0).mean()),'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_complete_holdings':len(comp)/len(z[0])*252,'slot_occupancy':z[4][11],'skipped_no_slot':int(z[4][10]),'annual_turnover':float(z[3].mean()*252)})
        for y in range(2018,2026):
            mask=np.char.startswith(dates[lo:oldD],str(y));s=stats(z[0][mask]);annual.append({'trial_id':p['trial_id'],'year':y,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        print('R56',p['name'],round(h['cagr'],4),round(h['drawdown'],4),flush=True)
    f=pd.DataFrame(rows);f.to_csv(folder/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(folder/'years.csv',index=False,encoding='utf-8-sig');np.save(folder/'returns.npy',rr);np.save(folder/'dates.npy',dates[lo:oldD]);ph=[]
    for phase in range(20):
        for p in pp:
            z,cap=run(p,lo+phase,category='fullphase');ph.append({'trial_id':p['trial_id'],'phase':phase,**stats(np.r_[np.zeros(phase),z[0]]),'capacity_excesses':cap})
    ph=pd.DataFrame(ph);ph.to_csv(folder/'full-phases.csv',index=False,encoding='utf-8-sig');n=ph[ph.trial_id==2];base=ph[ph.trial_id==0];candidate=f[f.trial_id==2].iloc[0];numeric=bool(candidate.full_cagr>=.225 and candidate.full_drawdown>=-.2);ph_pass=bool(n.cagr.median()>=.9*base.cagr.median() and (n.drawdown>=-.2).mean()>=.8 and n.capacity_excesses.eq(0).all());qualified=bool(passed and numeric and ph_pass and candidate.cost2_cagr>0 and candidate.post2022_cagr>0 and all(x['capacity_excesses']==0 for x in ledger))
    pd.DataFrame(ledger).to_csv(folder/'ledger.csv',index=False,encoding='utf-8-sig');write_json(folder/'result.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'complete':True,'new_execution_candidate':1,'arms':3,'development_passed':passed,'full_numeric_goal_passed':numeric,'full_allphase_passed':ph_pass,'historical_qualified':qualified,'future_confirmed':False,'2026_execution_computed':False,'engine_calls':calls,'all_logged_capacity_valid':all(x['capacity_excesses']==0 for x in ledger),'source_fingerprints':fp,'source_fingerprints_completion':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in fp}})
    display=f[['name','full_cagr','full_drawdown','cost2_cagr','post2022_cagr','mean_exposure']].copy();display.iloc[:,1:]*=100
    (folder/'结论.md').write_text(f'''# 固定10:00买入时点：R56

开发期通过={passed}，完整数值目标通过={numeric}，全起点通过={ph_pass}，历史合格={qualified}。仅一个新增时点，不试其他分钟救结果。

{display.to_markdown(index=False,floatfmt='.2f')}

数字为百分数，区间2018—2025。原模型、费用、10万元资金、10只、20日调仓、前40名保留保持；只将新买安排在10:00分钟OPEN，卖出仍是原日线开盘。原±4%报价带作用于实际买入时点，因而变化包含报价可接受性和错过机会，并非纯价格变化。09:30分钟容量对照帮助区分原日线理想成交与后续时点。

所有买入受前20市场日同钟点历史股数5%、原日成交额／股数0.5%、整手、现金、T+1限制。当前整分钟量不参与预算，只用实际无成交作为不成交的必要检查。未读取当天高低收来挑成交；10:00开盘印价也不能证明自己的挂单会成交。没有对卖出逐分钟排队建模，不能称完整分钟引擎或实盘证明。

未来队列只用于提取历史列，逐个候选的前20日数据覆盖已证明，未改变当前候选、排序或资格。开发期2018—2022全部20起点状态先落盘，随后才计算2023—2025替代收益。所有年份已反复研究，不是清洁样本外；旧股票池退市全集和ST资料不足。

2026分钟覆盖有断档，本轮明确未运行2026，不用缺失日补成零收益声称验证。若历史数值偶然通过，仍待完整2026数据及真正前推验证。
''',encoding='utf-8')


if __name__=='__main__':main()
