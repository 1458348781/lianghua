"""Sequential gate report with all mandatory descriptive readouts, no post-failure selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research.common import read_json,write_json
from research.event_family_screen import OUT,HOLDS,daily_stats,NAMES
from research.p0_constants import DEFECTS


def pct(x):return '未检验' if x is None or pd.isna(x) else f'{100*float(x):+.3f}%'
def num(x):return '—' if x is None or pd.isna(x) else f'{float(x):.3f}'


def main():
    result=read_json(OUT/'results.json');families=result['families']
    audit=read_json(OUT/'construction_audit.json');frozen=read_json(OUT/'frozen.json')
    mechanisms={
      'E1':'未观察到除权后新资金可获得的最短合法正漂移，不能用较长持有的按笔微正替代失败的最短闸门。',
      'E2':'恢复报价后最短持有描述收益为负且随持有期继续恶化，但正式淘汰原因先是年度样本密度不足，不能越门另判。',
      'E3':'首次出现及历史限价代理下的严格high<涨停价事件样本不足，不能确认开板后的买盘延续机制，也不能外推为所有次新股事件无效。',
      'E4':'波动压缩后创新高没有在下一次合法退出前提供费用后正漂移，后段按笔均值微正不通过这道最短闸门。',
      'E5':'放量新高未观察到费用后最短延续，持有更久的描述均值仍为负，不支持本定义中的持续买盘假设。',
      'E6':'按公式样本的按笔均值略正，但年度数量不足、日均序列t很小，反弹持续性证据不足，不能据此确认也不能断言没有任何反弹边际。'}
    common_rows=[]
    total=['|族|事件数n|交易日G|年均n|最短持有均值|t_cluster（日均序列）|分年为正（描述）|扣市场后|判定|死在哪一道|',
           '|---|---:|---:|---:|---:|---:|---:|---|---|---|']
    for family,x in families.items():
        s=x['summary'];y=x['yearly_descriptive'];a=audit['families'][family]
        min_years=[str(r['year']) for r in y if r['n']==s['min_year_n']]
        total.append(f"|{family} {NAMES[family]}|{s['n']}|{s['G']}|{s['annual_average_n']:.1f}|{pct(s['mean'])}|{num(s['t_cluster'])}|{s['positive_years_descriptive']}/7|{'未到达G0.5' if s['G0.5'] is None else pct(s['excess_mean'])}|{s['status']}|{s['death_gate'] or '—'}|")
        event=pd.read_parquet(OUT/f'{family}-events.parquet')
        complete=event.dropna(subset=[f'ret_{h}' for h in HOLDS])
        for hold in HOLDS:
            sub=complete.rename(columns={f'ret_{hold}':'net_return'})
            common_rows.append({'family':family,'hold':hold,**daily_stats(sub)})
        lines=[f'# {family} · {NAMES[family]}','',mechanisms[family],'',
          f"正式判定：淘汰于 **{s['death_gate']}**。最少年度为{','.join(min_years)}，{s['min_year_n']}笔。G0.1指预先登记的观测价量定义可复现，不代表独立核实真实公司行为、停复牌或IPO。",'',
          f"原始信号{a['raw_signals']}；无可执行入场价格/无成交记录{a['unavailable_entry']}；E2开盘触正常上限排除{a['e2_open_limit_excluded']}；可定义入场{ x['entry_count']}；最短退出无报价/无成交或越过期末{x['unavailable_ret1']}。",'',
          '## 1. 最短合法持有',
          f"入场日开盘买、下一市场交易日收盘卖；n={s['n']}，G={s['G']}。按笔均值{pct(s['mean'])}；中位数{pct(s['median'])}；胜率{100*s['win_rate']:.2f}%；按日等权均值{pct(s['daily_mean'])}；t_cluster={num(s['t_cluster'])}。",
          't严格先把每个入场日所有事件聚成均值，再对日均序列作t；它检验按日等权均值，不能把它误标为对按笔加权均值的CR1检验。','',
          '## 2. 持有期形状',
          '|持有交易日|n|G|按笔均值|按日等权均值|t_cluster|','|---|---:|---:|---:|---:|---:|']
        for r in x['curve']:lines.append(f"|{r['hold']}|{r['n']}|{r['G']}|{pct(r['mean'])}|{pct(r['daily_mean'])}|{num(r['t_cluster'])}|")
        lines+=['所有持有期至少跨一个交易日，不含当天买卖。主曲线逐点使用该持有期可定价的样本；为辨别样本构成变化，共同完整标签曲线另见holding_curves_common_complete.csv，它不替换闸门。','',
          '## 3. 盈亏形状',
          f"盈利笔占比{100*s['win_rate']:.2f}%，盈利笔均值{pct(s['winning_mean'])}，非盈利笔均值{pct(s['losing_mean'])}，盈亏比{num(s['payoff_ratio'])}；P05={pct(s['p05'])}，P95={pct(s['p95'])}。非盈利包括零收益。",'',
          '## 4. 入场gap',
          f"P10={x['gap']['p10']:+.3f}%，中位={x['gap']['median']:+.3f}%，P90={x['gap']['p90']:+.3f}%。分布以最短持有可评估队列计，未按gap筛选。",'',
          '## 5. 七年描述读数',
          '|年份|n|G|按笔均值|按日等权均值|','|---|---:|---:|---:|---:|']
        for r in y:lines.append(f"|{r['year']}|{r['n']}|{r['G']}|{pct(r['mean'])}|{pct(r['daily_mean'])}|")
        lines+=['上述年度表是预先要求的全量描述，不是前序门失败后再按好年份筛选。未到G0.4不作该门判定；未到G0.5不计算该族超额。','',
          '构造定义：'+frozen[family],
          '数据缺陷：'+DEFECTS,
          '额外限制：来源中的首次出现、缺口、因子跳变只是观测代理；历史上市退市全集和代码映射未核实。价格路径按入场基准复权，不代表真实股数、现金红利和红利税记账；日线开收盘价不证明能成交。']
        if family=='E3':
            lines+=['历史限价制度依据：[深交所首日申报价格范围](https://www.szse.cn/aboutus/trends/news/t20140613_518480.html)、[创业板前五日规则](https://www.szse.cn/www/investor/index/update/t20200729_580056.html)、[科创板开市规则](https://star.sse.com.cn/star/media/news/c/c_20190719_4866789.shtml)。无首日限价的板块不虚构从上市首日连续涨停链。']
        if family=='E6':lines+=['名称中的“首根/阳线”没有附加可执行窗口；本轮以明确的三个公式为准，不加入首根去重或close>open，否则会形成未经登记的新族。']
        (OUT/f'{family}.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    pd.DataFrame(common_rows).to_csv(OUT/'holding_curves_common_complete.csv',index=False,encoding='utf-8-sig')
    (OUT/'总表.md').write_text('\n'.join(total)+'\n\n分年为正是描述读数，未到达的后续门不评定。数据缺陷：'+DEFECTS+'\n',encoding='utf8')
    passed=[s for s,x in families.items() if x['summary']['death_gate'] is None]
    conclusion=total+['','## 结论',
      f"通过族数：{len(passed)}。本轮六个预注册事件族中，没有池子获准进入下一轮。没有运行因子筛选或参数搜索，没有重开已关闭的涨停分歧突破族。",'',
      '### 淘汰归因',
      '- E1、E4、E5：样本量通过，但最短合法持有均值分别−0.178%、−0.236%、−0.146%，日均序列t分别−2.635、−5.883、−2.514，死于G0.3；不是靠改成当天卖出就可挽救的合法收益。',
      '- E2：总数3454、1045日，但最少年102笔不足150；E3：900笔且最少年43笔；E6：1638笔、688日但最少年125笔。三者正式止于G0.2。它们的收益数只是强制披露的描述，不越过样本门另判G0.3/4/5。',
      '- 没有族到G0.4/G0.5，因此不能归类为“只在某年有效”或“全是beta”。扣市场栏写未到达，不是0，也不是已检验不显著。',
      '', '### 持有期与机制',
      'E2、E3从最短持有起为负，持有期延长描述收益继续恶化，符合“入场后没有持续正漂移”的形状；这不证明此前事件当日已经把收益结算完，本轮未计算不合法的当日往返。',
      'E5各持有期均值均负。E4短期负，5/10日按笔均值有微正，但按日均序列t仍负；E1较长持有也出现按笔微正、日均t非正，体现事件数量在不同日期分布不均，不能选较好持有期推翻最短闸门。',
      'E6最短按笔均值+0.288%、中位−0.240%、盈利占48.11%、盈利均值+5.081%、非盈利均值−4.157%、盈亏比1.222；按日均值+0.097%、t=0.449。属于证据不足，不是已证明零漂移，也不能称确认了隔夜反弹。',
      '六族最短胜率约33%—48%、盈亏比约0.82—1.22，本轮未出现典型“20%暴赚、80%小亏”的最短收益形状。年度表全量列在每族一页，不挑年份。',
      '', '### 是否需要补数据',
      '在这六族、冻结定义、固定费用和顺序门槛下，**这份数据不足以支撑获准进入下一轮的long-only事件池**。这不是“long-only策略不存在”的证明，也不能扩张为“所有价量事件都没用”。',
      '尤其E6最短按笔均值为正而未达样本和统计要求，所以“六族T+1起收益全部≤0”的前提并不成立；不能因此断言全部信息在收盘时已完全定价。按照本轮停止规则，不再试第七族，也不放宽阈值。',
      '优先补：①含时间戳的业绩预告、财报和公告及可用时点，用于识别收盘后仍在发酵的信息；②真实上市日期、历史证券代码映射、退市全集和历史ST，修复观测代理和幸存者风险；③实际除权除息、停复牌及涨跌幅价格记录，核实事件和可买卖性；④如研究信息扩散，再补时点行业分类及龙虎榜等数据，而不是用当前分类回填历史。',
      '补齐之后须新一轮登记事件定义和未使用的验证计划，本轮不把2023—2025并入开发期。',
      '', '### 口径与可复现性',
      'E1、E2、E3均明确是观测价量代理，G0.1可构造不等同真实公司行为已核实。E3使用允许的首次出现代理和历史正常上市限价制度；没有ST标签，不能保证历史真实限价完全正确。首次源数据在2010年的老股票左截断，不能视为真实2010上市。',
      '2010—2015仅特征与首次观测预热；全部事件入场及退出均在2016—2022，绝无当日买卖。ATR和收盘序列按复权因子统一价格基准；收益出场等值价=原始收盘×出场因子/入场因子，避免把除权价格跳变当作真实亏损。未用除权日pct_chg做跌幅阈值。',
      '佣金0.03%双边、印花0.1%卖出、滑点0.1%双边原封不动；平价往返净收益约−0.3594%，即约0.36%。t为各入场日日均收益序列的t，统计量对应按日等权均值；按笔均值、中位和胜率分开报告，不能混写成按笔显著性。',
      '不可定价或零成交量的入场/到期退出不伪造交易；原始信号数、未可评估数、E2不可买数量均在construction_audit.json和各族页。不同持有期有效n变化已明示，共同完整队列曲线另列，不替换原门槛。',
      '全部原始路径、定义、输入文件清单、代码与数据版本见frozen.json/input_identity.json/各族events.parquet。年度描述不能当作已评定G0.4；无族到G0.5，所以本轮没有计算族级市场超额或声称排除beta。',
      '数据缺陷：'+DEFECTS]
    (OUT/'结论.md').write_text('\n'.join(conclusion)+'\n',encoding='utf8')
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
    for ax,(family,x) in zip(axes.flat,families.items()):
        c=pd.DataFrame(x['curve'])
        ax.plot(c.hold,c['mean']*100,marker='o',label='按笔均值')
        ax.plot(c.hold,c.daily_mean*100,marker='s',label='按日等权均值')
        ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(HOLDS);ax.grid(alpha=.2)
        ax.set_title(f"{family} {NAMES[family]} · 止于{x['summary']['death_gate']}")
        ax.set_xlabel('入场后持有交易日（最少1日）');ax.set_ylabel('费用后均值（%）');ax.legend(fontsize=8)
    fig.suptitle('事件族持有期形状：只有H=1用于核心闸门，其他读数不参与择优\n各点n见holding_curves.csv；按笔均值和日均t的目标权重不同',fontsize=12)
    fig.savefig(OUT/'持有期曲线.png',dpi=160);plt.close(fig)
    write_json(OUT/'status.json',{'complete':True,'families_tested':6,'families_passed':passed,
        'gate_failures':{k:v['summary']['death_gate'] for k,v in families.items()},
        'year2023_used':False,'parameters_searched':False,'later_gates_skipped_after_failure':True,'defects':DEFECTS})
    print('family reports exported; passed',passed)


if __name__=='__main__':main()
