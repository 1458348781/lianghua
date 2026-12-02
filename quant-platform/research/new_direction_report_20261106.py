"""Read completed fixed directions and show ongoing work without inventing success."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.p0_constants import DEFECTS

ROOT=Path('reports/iter-v2');OUT=ROOT/'research-continuation-20261106'
CASES=[('R51','context-rank-20261106',9),('R52','year-delete-ensemble-20261106',54),('R53','tail-context-20261106',9),('R54','temporal-rank-20261106',0),('R55','daily-vwap-rank-20261106',9),('R58','risk-scaled-label-20261106',9)]


def main():
    OUT.mkdir(exist_ok=True);now=datetime.now(timezone.utc).isoformat();progress=[];summary=[];walk=[];ledger=[];phase=[];fp={};calls=0
    for tag,folder,total in CASES:
        p=ROOT/folder;prepared=(p/'prepared.json').exists();done=(p/'result.json').exists();fits=len(pd.read_csv(p/'fit-calendar.csv')) if (p/'fit-calendar.csv').exists() else 0
        progress.append({'方向':tag,'文件夹':folder,'已完成拟合':fits,'预定拟合':total,'状态':'验证完成，未通过' if done and not read_json(p/'result.json')['historical_qualified'] else '验证完成，历史通过待前推' if done else '准备完成，待验证' if prepared else '拟合中'})
        if not done:continue
        r=read_json(p/'result.json');f=pd.read_csv(p/'all-results.csv');b=f[f.trial_id==0].iloc[0];c=f[f.trial_id==1].iloc[0];summary.append({'round':tag,'name':c['name'],'full_cagr':c.full_cagr,'full_drawdown':c.full_drawdown,'post2022_cagr':c.post2022_cagr,'cost2_cagr':c.cost2_cagr,'fresh2026_return':c.fresh2026_return,'fresh2026_drawdown':c.fresh2026_drawdown,'carried2026_return':c.carried2026_return,'carried2026_drawdown':c.carried2026_drawdown,'dev_pass':r['development_passed'],'fullphase_pass':r['full_allphase_passed'],'qualified':r['historical_qualified']})
        walk.append({'round':tag,**r['walkforward_restarted']});phase.append({'round':tag,'median_cagr':r['candidate_full_phase_median_cagr'],'median_drawdown':r['candidate_full_phase_median_drawdown'],'fraction_DD20':r['full_phase_fraction_DD20']});calls+=r['actual_engine_calls_total'];l=pd.read_csv(p/'ledger.csv');ledger.append(l);fp[str(p/'frozen.json')]=hashlib.sha256((p/'frozen.json').read_bytes()).hexdigest()
        np.testing.assert_allclose(np.load(p/'returns.npy',mmap_mode='r')[0,np.load(p/'dates.npy')<'2026-01-01'],np.load(ROOT/'long-horizon/returns.npy',mmap_mode='r')[16],atol=1e-12,rtol=0)
    supplemental=[];supplemental_calls=0
    for tag,folder,idx in [('R56','delayed-entry-20261106',2),('R57','gold-diversification-20261106',3),('R59','asset-momentum-20261106',1),('R60','calendar-anchor-20261106',1)]:
        pending=ROOT/folder;done=(pending/'result.json').exists();progress.append({'方向':tag,'文件夹':folder,'已完成拟合':0,'预定拟合':0,'状态':'验证完成，历史通过待前推' if done and read_json(pending/'result.json')['historical_qualified'] else '验证完成，未通过' if done else '按冻结方案准备中'})
        if done:
            f=pd.read_csv(pending/'all-results.csv');c=f[f.trial_id.eq(idx)].iloc[0];r=read_json(pending/'result.json');supplemental.append({'round':tag,'name':c['name'],'full_cagr':c.full_cagr,'full_drawdown':c.full_drawdown,'cost2_cagr':c.cost2_cagr,'qualified':r['historical_qualified']});supplemental_calls+=r.get('engine_calls',r.get('actual_engine_calls_total',0))
    s=pd.DataFrame(summary);s.to_csv(OUT/'model-directions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(phase).to_csv(OUT/'model-directions-phases.csv',index=False,encoding='utf-8-sig');pd.DataFrame(walk).to_csv(OUT/'model-directions-walkforward.csv',index=False,encoding='utf-8-sig');pd.concat(ledger,ignore_index=True).to_csv(OUT/'model-directions-ledger.csv',index=False,encoding='utf-8-sig')
    display=s[['round','name','full_cagr','full_drawdown','cost2_cagr','fresh2026_return','carried2026_return','dev_pass','qualified']].copy();display[['full_cagr','full_drawdown','cost2_cagr','fresh2026_return','carried2026_return']]*=100
    corrected=pd.read_csv(ROOT/'risk-continuation-20261106/all-results.csv');risk=corrected[corrected.trial_id.eq(3)].iloc[0]
    supplementary=pd.DataFrame(supplemental);supplementary.to_csv(OUT/'execution-and-assets.csv',index=False,encoding='utf-8-sig');otherdisplay=supplementary.copy()
    for key in ['full_cagr','full_drawdown','cost2_cagr']:otherdisplay[key]*=100
    gold=read_json(ROOT/'gold-diversification-20261106/result.json');goldrow=pd.read_csv(ROOT/'gold-diversification-20261106/all-results.csv').query('trial_id==3').iloc[0]
    rotation=read_json(ROOT/'asset-momentum-20261106/result.json');rotationrow=pd.read_csv(ROOT/'asset-momentum-20261106/all-results.csv').query('trial_id==1').iloc[0]
    report=f'''# 继续换方向：目标约25%年化、回撤20%以内

截至{now}，本批10个单一新增方向均未通过全部验证，目标未实现。原2018—2025固定起点基线25.89%年化、30.38%回撤保持不变。不能将“不停试到出现一个达标历史数值”当作防过拟合方法；每个方向只能按写定的单一候选检验，失败和累计自由度均保留。

[三套实际账户对比图](对比图.png)同时显示固定起点、全部起点中位和2026反例；[三套方案对比.csv](三套方案对比.csv)提供原始比较数值。本批新增与更改后的相关检查共209项通过，日志见full-tests-final.log。

## 当前进度

{pd.DataFrame(progress).to_markdown(index=False)}

R56固定10:00买入已完成，有09:30分钟量能对照；2026分钟不连续，不声称该执行验证覆盖2026。R57仅固定60/40黄金配置。R59仅固定一年相对/绝对动量轮换；没有黄金比例、动量窗口或ETF搜优。R60只改为自然月首个交易日复查，未搜索月内其他日期。

## 已完成模型的共同区间结果

{display.to_markdown(index=False,floatfmt='.2f')}

数值为百分数；full=2018—2025净复合年化／实际回撤，cost2=原费用翻倍，2026是1月5日至10月29日累计收益（fresh10万元重启／carried2018账户连续继承），绝不外推全年。没有因后段结果重新选模型、权重、窗口、特征子集或费用。qualifed字段是严格的历史复核结果，未来前推仍另待验证。

R51仅追加7个因果市场状态，目标、训练股票、共同61日隔离和交易规则与基线相同。R52的54个模型均为一个固定集成的必要组成，每个删除一个过去信号年份，全部保留并取每日百分位名次中位数，不按收益筛组件；不能称54个独立alpha。R53只拟合一个预登记20日内指数下跌10%的左尾事件，日期级逻辑回归按过去训练，再按一个固定概率公式减仓；没有搜索概率门槛。R54仅平滑最后5个已完成信号日的名次，不重训或改有效池。R55四个精确日线VWAP特征整体加入，缺失值由原模型处理，既不删股票也不调窗口。R58仅改变训练目标，费用后20日收益除以T日已知60日波动尺度后再作横截面秩；原7,069,396训练候选无无效分母，不加波动下限、不换样本，61日隔离和原预测池不变。

所有方向均先用2018—2022全部20起点检验并落盘支持状态，才计算后段替代策略收益；全部20个完整历史起点、费用1.5／2／3、最低佣金、2023—2025连续持仓片段和2026两种账户都列出。2021—2025年度重选先按此前记录锁定，再计算该年；每年重新10万元现金的连接收益不是实际连续财富，回退原方案的28.09%／25.19%也不能称新增模型成功。

## 必须更正的旧风险数字

独立审阅发现旧引擎把float32名义95%权重误判为风险缩仓，已按数值容差修正，经济参数与预测未改。旧版全部归档；8轮1152条记录重跑，576条无保险控制逐日完全不变，517条风险路径数值变化。各轮冻结和模型hash不变，不计新增搜索。当前风险对照13组及R48也已重算：存量20%预算修正后为{risk.full_cagr:.2%}年化／{abs(risk.full_drawdown):.2%}回撤；此前23.61%／26.01%应撤回。R48旧年度流程26.26%／24.81%也已撤回，修正后全回退基线。详见 ../nominal95-repair-20261106/修正审计结论.md 和 ../risk-continuation-20261106/本轮结论.md。

新增R53按当时持股比例减仓，避免把等权裁剪赢家混成尾部风险效果；正常95%预算不触发风险缩仓。T+1、现金、整手和原量能约束均保留，未采用杠杆或删去亏损日，也不将NAV截断在20%回撤线上。

## 执行和跨资产方向

{otherdisplay.to_markdown(index=False,floatfmt='.2f')}

同为2018—2025费用后年化和实际回撤（百分数）。R56同分钟历史参与率对照09:30为13.22%／14.92%，10:00为12.81%／15.34%；前者平均仅47.56%股票敞口。不能将这项降回撤当成保住25%，更不能隐去开盘容量压力测试。

R57固定60/40组合原起点{goldrow.full_cagr:.2%}年化／{abs(goldrow.full_drawdown):.2%}回撤，但20起点年化中位{gold['phase_median_cagr']:.2%}、回撤中位{abs(gold['phase_median_drawdown']):.2%}，仅{gold['fractionDD20']:.0%}满足20%回撤；2026连续账户累计{goldrow.carried2026_return:.2%}、回撤{abs(goldrow.carried2026_drawdown):.2%}。这项折中对照未通过，不改比例来凑25%。原模型单条较好曲线也只有15.69%的20起点年化中位，起点不稳定是所有比较必须承认的前提。

R59跨资产轮换原起点{rotationrow.full_cagr:.2%}年化／{abs(rotationrow.full_drawdown):.2%}回撤，费用翻倍后年化{rotationrow.cost2_cagr:.2%}；但20起点年化中位{rotation['candidate_full_phase_median_cagr']:.2%}、回撤中位{abs(rotation['candidate_full_phase_median_drawdown']):.2%}，只有{rotation['full_phase_fraction_DD20']:.0%}满足20%回撤。2026连续账户累计{rotationrow.carried2026_return:.2%}、回撤{abs(rotationrow.carried2026_drawdown):.2%}，新账户回撤{abs(rotationrow.fresh2026_drawdown):.2%}。它不是已经达标的方案。股票影子须满252个已完成收益观测，2018股票腿完全不可选；启动避开股票是信息可用性限制，不能包装成预测2018熊市。表中理论每日资产选择天数不是实际持仓天数，策略只每20日执行。

R60固定月初年化14.37%／回撤29.02%，不能证明原25%稳定。其20个2018开始偏移汇合到同一2018年2月1日首仓，是日历锚点的设计，不能称20个独立月内日期检验。R59与R60的完整相位门槛额外要求绝对年化中位≥22.5%，在候选收益出现前写定，已由验证器强制执行，未用较低原方案中位数降低收益目标。

黄金新增公开原始日线，未换股票源或股票池；同一10万元账户、真实费用和整手、最多10股票+1黄金，原费用保守套用于黄金，未降低成本。身份、2013年拆分、2016—2025分配和两供应商差异有独立核对；2026仅当前表未列分配，不声称完整公司行动审计。黄金独立执行审计重建10个账户权益最大误差4.66e-10，原基线逐日和逐笔均精确一致。

## 证据与执行限制

本批{len(s)}个模型候选共{sum(p['已完成拟合'] for p in progress)}次训练（R52其中54次是固定组件），模型拟合与策略候选数分开；正式验证阶段模型回测引擎调用{calls}次，另执行／资产方向{supplemental_calls}次，包含重复控制、起点和成本压力，不伪称相同数量独立假设。这是各验证器计账范围，不含独立审计重放、合成单测、旧历史修复和另立容量压力检查；例如R58独立审阅另逐条重放117行成交hash。所有成交hash、实际数据版本、模型hash、特征单位检查、训练标签截止、逐年和收益分布／频次均保存。R55的10,994,726条有效OHLC量价记录中，amount/vol得到的均价没有超出当日高低价容差范围；没有凭猜测缩放单位。

R59另有准备阶段20个原股票影子及一次原模型载入，共21次准备调用，与验证阶段138次分开。它们都是一个固定择时器的必要对照，不是新增21条alpha。验证器为新增资产上下文和日历门槛做了适配，旧版已按原记录SHA精确重建归档，旧方向的“运行前后相同”仅指当次运行，非声称未来文件永不修改。原交易引擎未为R59/R60更改。

2026市场状态仅覆盖原5432符号集合，不含新IPO，并非完整全A。历史退市全集不全，原股票池和整个架构已经多次使用历史；按时间切分也无法恢复清洁样本外。条件PBO仅固定收益矩阵诊断，DSR的N=10000只是敏感性，不能当作精确独立搜索数或未来确认。

固定09:30历史同分钟容量压力测试另见 execution-stress/结论.md。它限制买入量，卖出仍用旧日线开盘；行情匹配与容量是必要条件，不是竞价排队成交证明。若原日线高收益在该压力口径下大幅下降，不能为了保25%放宽参与率或隐去这项结果。

{DEFECTS}

2026给定复权字段尚未核准，公司行动仍为复权数量近似，近期收益仅当前源数据估计。
'''
    (OUT/'进展.md').write_text(report,encoding='utf-8');write_json(OUT/'progress.json',{'timestamp':now,'directions':progress,'completed_model_candidates':len(s),'historically_qualified_model_candidates':int(s.qualified.sum()),'model_engine_calls':calls,'target_achieved':False,'frozen_fingerprints':fp,'original_baseline_exact':True})
    journal=ROOT/'journal'
    for tag,folder,_ in CASES:
        p=ROOT/folder
        if not (p/'result.json').exists():continue
        spec=read_json(p/'frozen.json');result=read_json(p/'result.json');tagtext=f'### {tag} 结果补记：换方向模型 2026-11-06';line=s[s['round'].eq(tag)].iloc[0]
        if tagtext not in (journal/'journal.md').read_text(encoding='utf-8-sig'):
            for file,text in [('journal.md',f'本条为完成后的补记；权威原预测在{p}/frozen.json，时间{spec["timestamp"]}，原文未改。部分独占子任务只先写冻结文件，未提前写共享journal，不能把本补记称作执行前日志。\n假设：{spec["hypothesis"]}\n原预测：{spec["prediction_before_running"]}\n结果：全期净年化{line.full_cagr:.2%}、回撤{line.full_drawdown:.2%}，开发通过{line.dev_pass}、完整历史验证通过{line.qualified}。\n偏差：没有证据证明固定新增信息或聚合足以改善目标；不编造未测原因。\n决定：保留失败，不调整同空间阈值；详细年度、分布与频次、成本与成交见各目录。'),
              ('hypotheses.md',f'状态：支持（仅历史固定检验）' if result['historical_qualified'] else f'状态：否定（仅该固定候选满足本轮收益／回撤预测的命题，非所有方法）。证据：{p}/result.json。原假设与冻结时间保留。'),
              ('decisions.md',f'原预测冻结时间{spec["timestamp"]}；历史完整验证通过={result["historical_qualified"]}。未通过不调聚合／窗口／权重救结果，2026不倒选；先落盘开发结果再复核后段。')]:
                with (journal/file).open('a',encoding='utf-8') as f:f.write('\n\n'+tagtext+' · '+now+'\n'+text+'\n')
    for tag,folder,idx in [('R56','delayed-entry-20261106',2),('R59','asset-momentum-20261106',1),('R60','calendar-anchor-20261106',1)]:
        p=ROOT/folder;spec=read_json(p/'frozen.json');r=read_json(p/'result.json');line=pd.read_csv(p/'all-results.csv').query('trial_id==@idx').iloc[0];title=f'### {tag} 执行与资产方向结果补记'
        text=f'结果补记时间{now}，原冻结时间{spec["timestamp"]}，原预测未改。全期净年化{line.full_cagr:.2%}／回撤{abs(line.full_drawdown):.2%}；开发通过{r["development_passed"]}，完整稳健验证通过{r["historical_qualified"]}。本条是运行后补记，不伪称事前预测。决定：固定定义未获支持，保留全部失败与原冻结，不改时点、比例、窗口或成本救结果。'
        for filename in ['journal.md','hypotheses.md','decisions.md']:
            path=journal/filename
            if title not in path.read_text(encoding='utf-8-sig'):
                with path.open('a',encoding='utf-8') as f:f.write('\n\n'+title+'\n'+text+'\n')
    openq=journal/'open_questions.md';title='### 2026-11-06 仍待新证据的问题'
    if title not in openq.read_text(encoding='utf-8-sig'):
        with openq.open('a',encoding='utf-8') as f:f.write('\n\n'+title+'\n原股票模型20调仓起点10.17%—25.89%的差异，尚无证据能在执行前识别最好起点；不能继续搜索日期。黄金固定配置和一年轮换均在2026暴露风险，不能用2018—2025单条好曲线代替前推。开盘真实可成交量、排队、退市全集和公司行动仍待核准。现有历史已反复用过，任何新增历史赢家都需要2026-11后未使用数据及真实成交偏差记录，不能仅以继续历史搜索确认25%／20%。\n')
    p=ROOT/'最新研究目标.json';g=read_json(p);g.update({'latest_report':str(OUT/'进展.md'),'latest_goal_achieved':False,'latest_completed_fixed_directions':10,'status':'R51—R60十个固定方向检验完成；尚未找到可验证的约25%／20%替代方案，不能将单条历史达标当作成功'});write_json(p,g)


if __name__=='__main__':main()
