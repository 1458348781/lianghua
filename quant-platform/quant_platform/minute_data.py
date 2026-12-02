"""Coverage checks for the one-minute data used by the execution engine."""
from collections import defaultdict


def complete_symbols(rows):
    times = defaultdict(set)
    for row in rows:
        times[str(row['symbol'])].add(str(row['trade_time'])[11:16])
    return {symbol for symbol, values in times.items() if len(values) >= 240 and min(values) <= '09:31' and max(values) >= '15:00'}


def require_coverage(rows, symbols, trade_date):
    """Detect absent symbols and materially truncated sessions; not tick validation."""
    counts = defaultdict(set)
    for row in rows:
        counts[str(row['symbol'])].add(str(row['trade_time'])[11:16])
    incomplete = []
    for symbol in symbols:
        times = counts[symbol]
        if len(times) < 230 or min(times) > '09:35' or max(times) < '14:55':
            incomplete.append(f'{symbol}({len(times)}分钟)')
    if incomplete:
        raise ValueError(f'{trade_date} 分钟数据缺失或明显不完整，请补数后重试: ' + ', '.join(incomplete[:10]))
