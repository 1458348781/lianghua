"""Fetch current display names for the local stock directory.

Names are display metadata only, not point-in-time ST or historical name data.
"""
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'web' / 'local-symbols.json'
CACHE = ROOT / 'data' / 'database' / 'stock_display_names.json'


def fetch_batch(symbols):
    keys = [symbol.split('.')[1].lower() + symbol.split('.')[0] for symbol in symbols]
    request = urllib.request.Request('https://qt.gtimg.cn/q=' + ','.join(keys), headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://gu.qq.com/'})
    with urllib.request.urlopen(request, timeout=20) as response:
        data = response.read().decode('gb18030', errors='replace')
    names = {}
    for exchange, code, value in re.findall(r'v_(sh|sz)(\d{6})="([^"]*)"', data):
        parts = value.split('~')
        if len(parts) > 2 and parts[2] == code and parts[1].strip():
            names[f'{code}.{exchange.upper()}'] = parts[1].strip()
    return names


def fetch_last_known_sina(symbol):
    code, exchange = symbol.split('.')
    request = urllib.request.Request('https://hq.sinajs.cn/list=' + exchange.lower() + code,
                                     headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://finance.sina.com.cn/'})
    with urllib.request.urlopen(request, timeout=10) as response:
        data = response.read().decode('gb18030', errors='replace')
    match = re.search(r'="([^"]+)"', data)
    fields = match.group(1).split(',') if match else []
    if len(fields) > 30 and fields[0].strip() and fields[30]:
        return f'{fields[0].strip()}（历史名称）'
    return ''


def main():
    payload = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    symbols = [row['symbol'] for row in payload['symbols'] if row['symbol'].endswith(('.SZ', '.SH'))]
    names = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_batch, symbols[i:i + 80]) for i in range(0, len(symbols), 80)]
        for future in futures:
            try:
                names.update(future.result())
            except Exception as exc:
                failures += 1
                print(f'名称批次获取失败: {exc}', flush=True)
    if not names:
        raise SystemExit('没有取得名称，保留现有股票目录。')
    previous = json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.exists() else {}
    previous.update(names)
    for symbol in symbols:
        if symbol not in previous:
            try:
                historical_name = fetch_last_known_sina(symbol)
                if historical_name:
                    previous[symbol] = historical_name
            except Exception as exc:
                print(f'{symbol} 的历史名称获取失败: {exc}', flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(previous, ensure_ascii=False), encoding='utf-8')
    for row in payload['symbols']:
        row['name'] = previous.get(row['symbol']) or row.get('name', '')
    payload['names_source'] = '腾讯行情当前名称；无当前名称时采用新浪最后记录并标注历史名称，不代表历史ST状态'
    payload['names_updated_at'] = datetime.now().isoformat(timespec='seconds')
    temporary = SNAPSHOT.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    temporary.replace(SNAPSHOT)
    print(f'已取得 {len(names)} 个名称；未匹配 {sum(not row.get("name") for row in payload["symbols"])} 只；失败批次 {failures}', flush=True)


if __name__ == '__main__':
    main()
