"""Tables, fixed-cell plots and candidate evidence; never selects trading parameters."""
import sys
import argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from research.common import read_json,write_json
from research.regime_diagnosis import statistics
from research.gap_breakout_diagnosis import OUT,PRIOR,LABELS
from research.p0_constants import DEFECTS


def pct(value):return '—' if pd.isna(value) else f'{100*float(value):+.2f}%'
def num(value):return '—' if pd.isna(value) else f'{float(value):.3f}'


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=str(OUT))
    OUT=Path(parser.parse_args().out)
    cells=pd.read_csv(OUT/'cells44.csv');bins=pd.read_csv(OUT/'gap22_summary.csv')
    diff=pd.read_csv(OUT/'within_gap_differences.csv');summary=read_json(OUT/'summary.json')
    robust=read_json(OUT/'candidate_robustness.json')['candidates'];trend=read_json(OUT/'trend_diagnostic.json')
    events=pd.read_parquet(OUT/'event_labels_returns.parquet')
    calendar=pd.read_csv(PRIOR/'market_regimes.csv',index_col=0).index
    calendar=[d for d in calendar if '2016-01-01'<=d<='2022-12-31']
    high=[]
    for state in [None,False,True]:
        f=events[events.gap_bin==21]
        if state is not None:f=f[f.breakout_tag==state]
        high.append({'breakout_tag':state,'original_n':len(f),'locked_up_n':int(f.locked_up.sum()),
                     'raw':statistics(f,'net_return',calendar),
                     'excluding_suspected_locked_up':statistics(f[~f.locked_up],'net_return',calendar)})
    write_json(OUT/'high_gap_lock_audit.json',{'rows':high,'not_primary_filter':True,'defects':DEFECTS})
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    norm=TwoSlopeNorm(vmin=-.10,vcenter=0,vmax=.10)
    fig,axes=plt.subplots(1,2,figsize=(12,13),sharey=True,layout='constrained')
    for ax,column,title in zip(axes,['mean','excess_mean'],['费用后单笔均值','同期市场超额均值']):
        values=cells.pivot(index='gap_bin',columns='breakout_tag',values=column).reindex(index=range(22),columns=[False,True]).to_numpy()
        im=ax.imshow(values,cmap='RdYlBu_r',norm=norm,aspect='auto')
        ax.set_xticks([0,1],['未突破','突破（事后标签）']);ax.set_yticks(range(22),LABELS)
        ax.set_title(title,pad=14)
        for _,r in cells.iterrows():
            x=int(r.breakout_tag);y=int(r.gap_bin)
            text=f"{pct(r[column])}\nn={int(r.n)}, G={int(r.G)}"
            if not r.sufficient:text+='\n证据不足';ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,hatch='///',edgecolor='#777',linewidth=0))
            if r.candidate:ax.add_patch(Rectangle((x-.47,y-.47),.94,.94,fill=False,edgecolor='#007a42',linewidth=2.3))
            ax.text(x,y,text,ha='center',va='center',fontsize=8.5,color='white' if abs(r[column])>.08 else '#222')
    bar=fig.colorbar(im,ax=axes,label='收益（色阶固定±10%，数字保留真实值）',fraction=.03)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.suptitle('22档 gap × 2状态：统一开盘入场、持5日、无止损\n绿色边框＝初筛候选，尚未通过稳健性；标签不可在开盘时获知',fontsize=13)
    fig.savefig(OUT/'定位热图.png',dpi=180);fig.savefig(OUT/'定位热图.pdf');plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(15,12),sharex=True,layout='constrained')
    for state,color,label in [(False,'#0072B2','未突破'),(True,'#D55E00','事后突破')]:
        f=cells[cells.breakout_tag==state].sort_values('gap_bin');x=f.gap_bin.to_numpy()
        for ax,mean_col,t_col in [(axes[0],'mean','t_cluster'),(axes[1],'excess_mean','excess_t_cluster')]:
            ax.plot(x,100*f[mean_col],color=color,linewidth=1.5,label=label)
            good=f.sufficient & f[t_col].notna() & f[t_col].ne(0)
            se=np.abs(f.loc[good,mean_col]/f.loc[good,t_col])
            ci=student_t.ppf(.975,f.loc[good,'G']-1)*se*100
            ax.errorbar(f.loc[good,'gap_bin'],100*f.loc[good,mean_col],yerr=ci,fmt='o',markersize=4,capsize=2,color=color)
            ax.scatter(f.loc[~f.sufficient,'gap_bin'],100*f.loc[~f.sufficient,mean_col],facecolors='white',edgecolors=color,marker='s',s=35,zorder=5)
    axes[0].plot(bins.gap_bin,100*bins['mean'],color='#333',linestyle='--',label='不分突破标签的整档均值')
    axes[2].plot(diff.gap_bin,100*diff.difference,color='#555',label='同档突破 − 未突破（开盘价相同口径）')
    adequate={b:bool(g.sufficient.all()) for b,g in cells.groupby('gap_bin')}
    for _,r in diff.iterrows():
        axes[2].scatter(r.gap_bin,100*r.difference,marker='o' if adequate[r.gap_bin] else 's',
                        facecolors='#555' if adequate[r.gap_bin] else 'white',edgecolors='#555',zorder=5)
    for ax in axes:ax.axhline(0,color='black',linewidth=.8);ax.grid(alpha=.18);ax.legend(loc='best')
    axes[0].set_ylabel('费用后单笔均值（%）');axes[1].set_ylabel('同期市场超额（%）');axes[2].set_ylabel('同档收益差（百分点）')
    axes[2].set_xticks(range(22),LABELS,rotation=45,ha='right')
    fig.suptitle('gap定位曲线：误差线为日期聚类95%区间；空心方块＝样本不足\n开口档仅作类别显示，不代表与邻档等数值距离；事后突破关联不等于可交易预测',fontsize=13)
    fig.savefig(OUT/'定位曲线.png',dpi=180);fig.savefig(OUT/'定位曲线.pdf');plt.close(fig)
    lines=['# gap × 事后突破状态：44格完整证据','',
      '全部69003个完整标签开发期事件，统一T+2开盘入场、无止损持5日；22档不变、无状态过滤。用入场日期CR1聚类标准误计算t，再以t分布G−1自由度计算正向单侧p；全部44格进入BH，不能估计的p仅在校正数组中置1。证据不足格即使q小也不参与候选判定。',
      '', '|gap|状态|n|G|均值|中位数|胜率|t_cluster|超额均值|超额t_cluster|单侧p|BH q|判定|',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for _,r in cells.iterrows():
        status='证据不足' if not r.sufficient else '初筛候选，待稳健性' if r.candidate else '不满足候选条件'
        lines.append(f"|{r.gap_label}|{'突破' if r.breakout_tag else '未突破'}|{int(r.n)}|{int(r.G)}|{pct(r['mean'])}|{pct(r['median'])}|{pct(r.win_rate)}|{num(r.t_cluster)}|{pct(r.excess_mean)}|{num(r.excess_t_cluster)}|{r.p_one_sided:.4g}|{r.q_bh44:.4g}|{status}|")
    lines+=['','数据缺陷：'+DEFECTS,'历史ST、退市全集和代码别名未完全核实；日线收益不保证可成交。突破标签含T+2盘中未来信息，不可用于开盘选股。']
    (OUT/'44格完整证据.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    robust_lines=['# 初筛候选稳健性','', '四项全部通过数为0。以下每格仍是原1%档，不合并，不改边界。','']
    for c in robust:
        robust_lines +=[f"## {c['gap_label']} · {'突破' if c['breakout_tag'] else '未突破'}",'',
          f"通过情况：{c['checks']}；换突破价后均值={pct(c['price_switch'].get('mean'))}，t_cluster={num(c['price_switch'].get('t_cluster'))}，q={c['price_switch_q_bh44']:.4g}。",
          '', '|年份|n|G|均值|t_cluster|超额|','|---|---:|---:|---:|---:|---:|']
        for r in c['yearly']:robust_lines.append(f"|{r['year']}|{r['n']}|{r['G']}|{pct(r.get('mean'))}|{num(r.get('t_cluster'))}|{pct(r.get('excess_mean'))}|")
        robust_lines+=['','|维度|档位|n|G|均值|t_cluster|超额|','|---|---|---:|---:|---:|---:|---:|']
        for r in c['regimes']:robust_lines.append(f"|{r['dimension']}|{r['regime']}|{r['n']}|{r['G']}|{pct(r.get('mean'))}|{num(r.get('t_cluster'))}|{pct(r.get('excess_mean'))}|")
        robust_lines+=['', '邻档：'+ '; '.join(f"{r['gap_label']} mean={pct(r['mean'])}, n={r['n']}, G={r['G']}" for r in c['neighbors']),
          '各子样本n<100或G<50的证据不足状态保留在candidate_robustness.json；年度及市场分层仅按原定方向规则复核，未通过另搜阈值补救。','']
    robust_lines+=['突破价稳健性的市场基准仍为开盘至退出，不能当成严格同一突破时刻的市场alpha；费用后单笔均值已全部转负，不影响本次不晋级判定。','数据缺陷：'+DEFECTS]
    (OUT/'候选稳健性.md').write_text('\n'.join(robust_lines)+'\n',encoding='utf8')
    candidates=cells[cells.candidate]
    conclusion=['# gap与突破状态定位结论','',
      f"本轮不是全池全区间都负：44格中18格样本均值为正，37格样本量合格，8格同时通过BH44(q≤0.10)、t_cluster≥2和超额>0。另1格q≤0.10但n=53/G=47，按预登记规则只能标证据不足。四项稳健性全部通过的格子数为0，没有可晋级的待验证假设，也不产出策略参数。",
      '', '## 1. 哪里出现正期望样本均值',
      '8个初筛候选为[-6,-5)、[-5,-4)、[-4,-3)、[-3,-2)、[-2,-1)、[-1,0)、[0,1)、[1,2)这8个相邻1%档，均属于事后“突破”标签。仅汇总档位位置，未把它们合并重做检验。',
      '', '|gap|n|G|开盘入场均值|t_cluster|BH q|超额|换突破价后均值|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in candidates.iterrows():
        c=next(x for x in robust if x['gap_bin']==r.gap_bin and x['breakout_tag']==r.breakout_tag)
        conclusion.append(f"|{r.gap_label}|{int(r.n)}|{int(r.G)}|{pct(r['mean'])}|{num(r.t_cluster)}|{r.q_bh44:.4g}|{pct(r.excess_mean)}|{pct(c['price_switch'].get('mean'))}|")
    conclusion+=['', '## 2. 同档突破与未突破的差异',
      '这里不是“未突破为正、突破为负”。低开至小幅高开档内，按同一开盘价计，事后突破组往往更好。逐档差值及日期聚类t见within_gap_differences.csv，全部44格见44格完整证据.md。',
      '例如[-2,-1)%中，突破组均值+2.93%，未突破组−1.43%，差约+4.36个百分点；[-1,0)%差约+4.38个百分点。两组均使用开盘价，因此这个差异不是入场定价差。',
      '但当日高点及突破结果在开盘时未知。这里是带有未来标签的条件收益，不是开盘可交易信号，也不能直接解释为突破造成了未来收益。',
      '', '## 3. 是否只有某年或某种市场状态贡献',
      '7个较低gap候选有6/7或7/7年均值为正，且在情绪三档、趋势三档内的样本均值都为正；[1,2)%候选仅5/7年为正，市场状态也有一档转负。因此前7格的开盘假想条件收益不只来自单一年份或单一regime。各年度和状态的n/G/t/超额全部保留，薄样本不作确认。',
      '然而换成候选定义中的实际突破价后，8格均值全部为负，约−4.80%至−1.00%。它们都失败于同一项：知道突破后才能按突破价买入，无法回到开盘价成交。不能把这些候选写成已发现可交易alpha。',
      '', '## 高gap正值与锁板复核',
      f">10%的整档原始均值为{pct(high[0]['raw']['mean'])}，但该档两种状态都没有通过候选条件。1196笔中514笔是按正常涨跌幅规则识别的疑似一字涨停，开盘价成交假设明显可疑。只作数据质量敏感性核对，剔除这些记录后剩682笔，均值{pct(high[0]['excluding_suspected_locked_up']['mean'])}、G=458、t_cluster={num(high[0]['excluding_suspected_locked_up']['t_cluster'])}。这不是替换主样本或重新挑档；原始44格和FDR保持不变。历史ST未知，锁板识别并不完备。",
      '', '## “高开越大越差”是否成立',
      f"有总体反向关联的描述性证据，但严格单调关系不成立。在固定[-10,10]范围内，gap每增加1个百分点，费用后收益的OLS斜率约{100*trend['raw']['slope_per_gap_percentage_point']:.3f}个百分点，日期聚类t={trend['raw']['t_cluster']:.2f}；超额收益斜率约{100*trend['excess']['slope_per_gap_percentage_point']:.3f}个百分点，t={trend['excess']['t_cluster']:.2f}。",
      '不能据此说“gap越低就必然越好”：极端低开档也亏损，整档曲线并非一路下降，>10%还受锁板成交假设影响。这个回归是描述性对照，不是44格之外再挑选的新候选检验。',
      '', '## 结论范围',
      '没有改1%粒度、止损或持有期，没有使用2023数据。沿用上一轮全部69003个完整标签事件、开盘入场费用后收益和同区间沪深A股等权毛收益基准。没有沿用分钟缺失的3事件排除。边界为<-10、[-10,-9)…[9,10]、>10；恰好+10归[9,10]。',
      '本轮定位到的是“低开后当日反包突破”的事后条件收益，未形成四项全过、可晋级的交易假设。若另行研究，必须寻找在开盘前或触发时已经可知的信息，并用当时可成交价验证；本轮不开展该轮，也不输出参数。',
      '数据缺陷：'+DEFECTS,
      '历史证券全集、ST和旧代码映射仍未独立核实；复权价格是合成总回报近似，日线开盘/收盘成交并非实际可成交证明。按日聚类控制同日依赖，持有期重叠HAC另有原始字段；FDR44只校正冻结的44个主检验，候选子分层不构成独立确认。']
    (OUT/'结论.md').write_text('\n'.join(conclusion)+'\n',encoding='utf8')
    print('report and plots exported')


if __name__=='__main__':main()
