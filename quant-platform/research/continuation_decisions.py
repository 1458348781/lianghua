"""Append completed, fixed-hypothesis decisions without rewriting predictions."""
import hashlib,importlib,json
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from research.common import read_json
from research.continuation_validation import MODULES


def main():
    now=datetime.now(timezone.utc).isoformat();root=Path('reports/iter-v2/journal')
    for name in MODULES:
        mod=importlib.import_module('research.'+name);folder=mod.OUT;result_file=folder/'prediction-result.json'
        if not result_file.exists() or not (folder/'search_status.json').exists():continue
        frozen=read_json(folder/'frozen.json');result=read_json(result_file);round_=frozen['round'];fingerprint=hashlib.sha256(result_file.read_bytes()).hexdigest()[:12]
        tag=f'### {round_} 固定预测判定 {fingerprint}'
        journal=root/'journal.md'
        if tag in journal.read_text(encoding='utf-8-sig'):continue
        support=bool(result['prediction_supported']);state='支持' if support else '否定'
        trials=pd.read_csv(folder/'trials.csv');target=int(((trials.cagr>=.3)&(trials.drawdown>=-.2)).sum())
        conclusion=('支持本次固定实现的相对改善假设，仍须单独检验收益目标与前推证据。' if support else '本次固定实现未达到事前预测，保留失败项，不追加本空间的阈值微调；不据此否定所有可能实现。')
        with journal.open('a',encoding='utf-8') as f:
            f.write(f'\n\n{tag} · {now}\n假设：{frozen["hypothesis"]}\n预测：原文在{folder}/frozen.json，时间{frozen["timestamp"]}，未修改。\n结果：{json.dumps(result,ensure_ascii=False)}\n偏差：仅解释已测固定实现；没有为未观察的原因编造归因。逐年、分布、频次及费用敏感性见该目录的validation.json与years.csv。\n决定：{conclusion} 数值30/20行数{target}，不等于策略通过或未来确认。\n')
        with (root/'hypotheses.md').open('a',encoding='utf-8') as f:
            f.write(f'\n\n{tag} · {now}\n状态：{state}（仅本次固定预测）；机制：{frozen["hypothesis"]}\n证据：{folder}/prediction-result.json；{json.dumps(result,ensure_ascii=False)}\n')
        with (root/'decisions.md').open('a',encoding='utf-8') as f:
            f.write(f'\n\n{tag} · {now}\n{conclusion}\n依据：{folder}/prediction-result.json（摘要{fingerprint}），实际数值联合达标{target}行。若有旧撮合版本，archive-before-session-fix-20261030仅用于审计，不作为有效成交证据。\n')


if __name__=='__main__':main()
