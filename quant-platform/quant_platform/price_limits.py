"""Historical price-limit policy used by research and simulated execution."""
from decimal import Decimal, ROUND_HALF_UP


def limit_ratio(symbol: str, trade_date: str, is_st=False) -> float:
    code = symbol.split('.')[0]
    if symbol.endswith('.BJ') or code.startswith(('4', '8', '920')):
        return .30
    if code.startswith(('688', '689')):
        return .20
    if code.startswith(('300', '301')) and trade_date >= '2020-08-24':
        return .20
    return .05 if is_st else .10


def limit_price(previous_close, ratio, direction=1):
    return float((Decimal(str(previous_close)) * (Decimal('1') + Decimal(str(ratio)) * direction)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP))


def locked_bar(row, previous_close, side):
    if previous_close <= 0 or float(row['high']) - float(row['low']) > .0001:
        return False
    ratio = limit_ratio(str(row['symbol']), str(row['trade_time'])[:10])
    boundary = limit_price(previous_close, ratio, 1 if side == 'buy' else -1)
    price = float(row['close'])
    return price >= boundary - .005 if side == 'buy' else price <= boundary + .005
