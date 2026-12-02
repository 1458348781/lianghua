"""A fixed comparison of completed directions, with phase and recent evidence visible."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from research.common import read_json,write_json

ROOT=Path('reports/iter-v2');OUT=ROOT/'research-continuation-20261106'
CASES=[('原股票模型','gold-diversification-20261106',0),('固定60/40分散','gold-diversification-20261106',3),('固定一年动量轮换','asset-momentum-20261106',1)]


def main():
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(14,9));colors=['#3d5a80','#16817a','#ac611a'];rows=[]
    for color,(label,folder,idx) in zip(colors,CASES):
        p=ROOT/folder;f=pd.read_csv(p/'all-results.csv');r=f[f.trial_id.eq(idx)].iloc[0];ph=pd.read_csv(p/'full-phases.csv');ph=ph[ph.trial_id.eq(idx)];ret=np.load(p/'returns.npy')[idx];dates=np.load(p/'dates.npy');hist=dates<'2026-01-01';wealth=np.cumprod(1+ret)*100000;peak=np.maximum.accumulate(np.r_[100000,wealth])[1:];dd=wealth/peak-1;dt=pd.to_datetime(dates)
        axes[0,0].plot(dt,wealth/10000,label=label,color=color,lw=1.4);axes[1,0].plot(dt,dd*100,color=color,lw=1.1)
        x,y=abs(r.full_drawdown)*100,r.full_cagr*100;mx,my=abs(ph.drawdown.median())*100,ph.cagr.median()*100
        axes[0,1].plot([x,mx],[y,my],color=color,lw=1);axes[0,1].scatter(x,y,color=color,s=65);axes[0,1].scatter(mx,my,color=color,s=65,marker='D',facecolors='white',linewidths=1.5)
        axes[0,1].annotate(label,(mx,my),xytext=(5,5 if idx==0 else -13),textcoords='offset points',color=color,fontsize=9)
        rows.append({'方案':label,'固定起点净年化':r.full_cagr,'固定起点最大回撤':abs(r.full_drawdown),'20起点年化中位':ph.cagr.median(),'20起点回撤中位':abs(ph.drawdown.median()),'20起点回撤合格占比':float((ph.drawdown>=-.2).mean()),'2026连续累计':r.carried2026_return,'2026连续最大回撤':abs(r.carried2026_drawdown)})
    axes[0,0].set_title('同一10万元账户：固定起点净权益');axes[0,0].set_ylabel('万元');axes[0,0].legend(frameon=False,loc='upper left')
    axes[1,0].set_title('实际回撤：包含2026源数据估计');axes[1,0].set_ylabel('相对此前高点（%）');axes[1,0].axhline(-20,color='#9c3030',ls='--',lw=.9)
    for ax in [axes[0,0],axes[1,0]]:ax.axvspan(pd.Timestamp('2026-01-01'),pd.Timestamp('2026-10-29'),color='#e6e8eb',alpha=.6);ax.grid(axis='y',alpha=.18)
    axes[0,1].axvline(20,color='#9c3030',ls='--',lw=.9);axes[0,1].axhline(25,color='#9c3030',ls='--',lw=.9);axes[0,1].set(xlim=(12,37),ylim=(10,29),xlabel='2018—2025最大回撤（%）',ylabel='2018—2025净复合年化（%）',title='实心=固定起点；空心菱形=20起点中位')
    table=pd.DataFrame(rows);display=table.copy();display.iloc[:,1:]*=100;axes[1,1].axis('off');cells=[]
    for r in display.itertuples(index=False):cells.append([r[0],f'{r[1]:.2f} / {r[2]:.2f}',f'{r[3]:.2f} / {r[4]:.2f}',f'{r[6]:+.2f} / {r[7]:.2f}'])
    t=axes[1,1].table(cellText=cells,colLabels=['方案','固定年化/回撤','起点中位','2026累计/回撤'],loc='upper center',cellLoc='center',colWidths=[.26,.25,.25,.26]);t.auto_set_font_size(False);t.set_fontsize(8.3);t.scale(1,1.8)
    axes[1,1].text(0,.54,'数字均为%；历史截至2025年末，近期截至2026-10-29。\n\n三套方案均未通过全部稳健要求，不是收益承诺。\n2026股票复权与公司行动仍有缺陷；不得外推年化。\n费用、整手、T+1及现金约束按原口径保留。\n历史已反复使用，下一阶段需新的前推证据。',va='top',fontsize=10,color='#454d58',linespacing=1.7)
    fig.suptitle('接近目标的历史曲线，仍未通过稳健验证',fontsize=17,y=.98);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'对比图.png',dpi=170);plt.close(fig);table.to_csv(OUT/'三套方案对比.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'comparison-chart.json',{'fixed_cases_only':True,'history_end':'2025-12-31','recent_end':'2026-10-29','all_qualified':False,'metrics_source':'original all-results and all20 full-phase data; independent medians, not average CAGRs'})


if __name__=='__main__':main()
