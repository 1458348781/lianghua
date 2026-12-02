"""Freeze R87 and audit the two new ETFs' daily market data."""

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP, localcontext
from html import unescape
from pathlib import Path

import requests


ROOT = Path("reports/iter-v2")
OUT = ROOT / "opt-20261202-r87"
DATA = OUT / "data"
RAW = DATA / "raw"
R85 = ROOT / "opt-20261202-r85/frozen.json"
CALENDAR = ROOT / "factor-census/input_identity.json"
GOLD = ROOT / "gold-diversification-20261106/data/quotes.csv"
WINDOW = ("2015-01-01", "2025-12-31")
YEARS = range(2015, 2026)
ASSETS = {"513100": "国泰纳斯达克100ETF", "511010": "国泰上证5年期国债ETF"}
TICK = Decimal("0.001")
JUMP = Decimal("0.0015")
OHLC = ("open", "high", "low", "close")
QUOTE_FIELDS = ("date", *OHLC, "pre_close", "volume_shares", "amount_yuan")
EM_KLINE = (
    "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.{code}"
    "&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
    "&klt=101&fqt={fqt}&beg=20150101&end=20251231"
)
TENCENT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh{code},day,{year}-01-01,{year}-12-31,640,"
FUND_EVENTS = "https://fundf10.eastmoney.com/fhsp_{code}.html"
ANNOUNCEMENTS = {
    "513100-split-plan": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-01-04/513100_20220104_1_0U96WMU8.pdf",
    "513100-split-result": "https://static.cninfo.com.cn/finalpage/2022-01-14/1212179309.PDF",
    "511010-2015-10-09": (
        "https://www.gtfund.com/upload/pdf/2015-09-24-175820-20150925"
        "国泰基金管理有限公司上证5年期国债交易型开放式指数证券投资基金分红公告.pdf"
    ),
    "511010-2025-09-23": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-18/511010_20250918_FU3S.pdf",
    "511010-2025-12-26": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-12-23/511010_20251223_0M89.pdf",
}
OFFICIAL_EVENTS = {
    "513100": [{
        "kind": "split", "date": "2022-01-13", "market_effect_date": "2022-01-14",
        "record_date": "2022-01-12", "new_shares_per_old_share": Decimal("5"),
        "announcement_sources": ["513100-split-plan", "513100-split-result"],
    }],
    "511010": [
        {
            "kind": "cash_dividend", "date": date, "market_effect_date": date, "record_date": record,
            "payment_date": payment, "cash_yuan_per_share": Decimal(cash),
            "announcement_sources": [f"511010-{date}"],
        }
        for date, record, payment, cash in [
            ("2015-10-09", "2015-10-08", "2015-10-14", "1.000"),
            ("2025-09-23", "2025-09-22", "2025-09-26", "1.450"),
            ("2025-12-26", "2025-12-25", "2025-12-31", "0.6542"),
        ]
    ],
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def freeze():
    upstream = json.loads(R85.read_bytes())
    shared = (GOLD.as_posix(), CALENDAR.as_posix())
    stock_prefixes = (
        f"{ROOT.as_posix()}/factor-census/cache/",
        f"{ROOT.as_posix()}/regularized-factor/cache/",
        f"{ROOT.as_posix()}/target-return/cache/",
        f"{ROOT.as_posix()}/opt-20261202-r81/cache/R77_A3_full/",
    )
    paths = [name for name in upstream["identity"] if name in shared or name.startswith(stock_prefixes)]
    if upstream["round"] != "R85" or not set(shared).issubset(paths) or len(paths) != 17:
        raise ValueError("R85 shared gold and stock identity set differs from the expected inputs")
    identity = {}
    for name in paths:
        path = Path(name)
        stat = path.stat()
        fingerprint = [stat.st_size, stat.st_mtime_ns]
        digest = sha256(path)
        if fingerprint != upstream["identity"][name] or digest != upstream["sha256"][name]:
            raise ValueError(f"R85 identity mismatch: {name}")
        identity[name] = {"size": fingerprint[0], "mtime_ns": fingerprint[1], "sha256": digest}
    dates = json.loads(CALENDAR.read_bytes())["calendar"]
    calendar = sorted(day for day in dates if WINDOW[0] <= day <= WINDOW[1])
    if len(set(calendar)) != len(calendar) or sum(day >= "2016-01-01" for day in calendar) != 2430:
        raise ValueError("Unexpected factor-census calendar")

    eq3 = {"stock": .95 / 3, "gold": .95 / 3, "nasdaq": .95 / 3, "cash": .05}
    frozen = {
        "round": "R87",
        "stage": 1,
        "scope": "freeze and audit source data only",
        "upstream": {"path": R85.as_posix(), "sha256": sha256(R85), "verified_inputs": identity},
        "asset_codes": {"gold": "518880.SH", "nasdaq": "513100.SH", "bond": "511010.SH"},
        "arms": {
            "C0": {"weights": {"stock": .475, "gold": .475, "cash": .05}, "baseline": "R85 C0"},
            "E_EQ3": {"weights": eq3, "stock_gold_nasdaq_each": "0.95 / 3"},
            "E_4ASSET": {
                "weights": {"stock": .85 / 3, "gold": .85 / 3, "nasdaq": .85 / 3, "bond": .10, "cash": .05},
                "stock_gold_nasdaq_each": "0.85 / 3",
            },
            "E_MOM2": {
                "schedule": "every 20 trading days anchored to each account's inception",
                "ranking": "60-trading-day adjusted cumulative return as of the previous close",
                "stock_signal": "independent pure-stock shadow NAV per start, with all execution constraints and 2x fees",
                "tie_priority": ["stock", "gold", "nasdaq"],
                "top_two_weight_each": .475,
                "cash_weight": .05,
                "nonpositive_selected_weight_destination": "bond",
                "insufficient_60_day_history": "E_EQ3",
                "while_stock_excluded": "keep updating all four shadow holding groups",
                "on_stock_reentry": "generate orders once from the four combined prior-close shadow positions",
                "order_sequence": "sell before buy",
                "restricted_residuals": "retry the remaining difference daily",
            },
        },
        "static_rebalance": {
            "arms": ["E_EQ3", "E_4ASSET"],
            "observation": "daily close",
            "trigger": "absolute deviation in any asset strictly exceeds 2 percentage points",
            "execution": "bring the entire allocation back to targets at the next open",
        },
        "execution": {
            "initial_cash_yuan": 100000,
            "stock_prediction": "R77_A3_full",
            "stock_slots": 12,
            "staggered_groups": 4,
            "stock_phase_schedule": upstream["execution"]["phase_schedule"],
            "settlement": "T+1",
            "fee_multipliers": [1, 2],
            "commission_each_side": upstream["execution"]["commission"],
            "slippage_each_side": upstream["execution"]["slippage"],
            "sell_stamp_tax": upstream["execution"]["sell_tax"],
            "fee_scope": "conservative full schedule on stock and ETF legs",
            "lot_size": 100,
            "prior_day_volume_cap_fraction": .005,
            "prior_day_amount_cap_fraction": .005,
            "buy_absolute_gap_max": .04,
            "buy_reference": "comparable ex-rights and ex-dividend previous close",
            "leverage": False,
            "long_only": True,
        },
        "promotion": {
            "period": ["2018-01-01", "2025-12-31"],
            "start_offsets": upstream["phases"],
            "2x_median": {"cagr_gte": .1812, "mdd_depth_lte": .1602, "sharpe_gte": 1.407},
            "1x_median_vs_C0": {"cagr": ">=", "mdd_depth": "<=", "sharpe": ">="},
            "violations": 0,
            "independent_prefix": {"end": "2021-06-30", "absolute_tolerance": 0, "relative_tolerance": 0},
            "final_acceptance": "review the first 252 new trading days per start after freeze",
        },
        "data": {
            "window": list(WINDOW),
            "calendar": CALENDAR.as_posix(),
            "calendar_days": len(calendar),
            "calendar_days_2016_2025": 2430,
            "main": "Eastmoney fqt=0",
            "independent": "Tencent unadjusted day, per calendar year",
            "action_crosschecks": ["Eastmoney fqt=1", "Eastmoney fqt=2", "public event records and announcements"],
            "price_tick_yuan": TICK,
            "action_jump_threshold_yuan_strict": JUMP,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "frozen.json"
    if path.exists():
        existing = json.loads(path.read_bytes())
        if {key: value for key, value in existing.items() if key != "frozen_at_utc"} != json.loads(
            json.dumps(frozen, default=float)
        ):
            raise ValueError(f"Existing freeze differs: {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"frozen_at_utc": utc_now(), **frozen}, stream, ensure_ascii=False, indent=2, default=float)
            stream.write("\n")
    print(f"R87 frozen: {sha256(path)} ({len(identity)} upstream inputs, {len(calendar)} market dates)", flush=True)
    return calendar


def fetch(name, url, extension):
    metadata = RAW / f"{name}-source.json"
    if metadata.exists():
        previous = json.loads(metadata.read_bytes())
        if previous["url"] != url:
            raise ValueError(f"Source URL changed for {name}")
        successful = previous["selected"]
        if successful:
            path = RAW / successful["file"]
            if sha256(path) != successful["sha256"]:
                raise ValueError(f"Raw response hash mismatch: {path}")
            return path.read_bytes(), previous
        attempts = previous["attempts"]
    else:
        attempts = []
    record = {"url": url, "attempts": attempts, "selected": None}
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
    for _ in range(2):
        attempt = {"requested_at_utc": utc_now(), "responses": []}
        attempts.append(attempt)
        try:
            response = requests.get(url, headers=headers, timeout=(7, 20))
        except requests.RequestException as error:
            attempt["error"] = str(error)
        else:
            for index, hop in enumerate([*response.history, response]):
                body = hop.content
                path = RAW / f"{name}-{len(attempts)}-{index}.{extension}"
                path.write_bytes(body)
                attempt["responses"].append({
                    "url": hop.url, "status_code": hop.status_code, "file": path.name,
                    "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
                    "content_type": hop.headers.get("Content-Type"),
                })
            if response.ok:
                record["selected"] = attempt["responses"][-1]
                break
        write_json(metadata, record)
    write_json(metadata, record)
    return (response.content if record["selected"] else None), record


def source_jobs():
    return [
        (f"{code}-eastmoney-fqt{fqt}", EM_KLINE.format(code=code, fqt=fqt), "json")
        for code in ASSETS for fqt in range(3)
    ] + [
        (f"{code}-tencent-{year}", TENCENT.format(code=code, year=year), "json")
        for code in ASSETS for year in YEARS
    ] + [
        (f"{code}-fund-events", FUND_EVENTS.format(code=code), "html") for code in ASSETS
    ] + [
        (name, url, "pdf") for name, url in ANNOUNCEMENTS.items()
    ]


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = source_jobs()

    def get(job):
        name, url, extension = job
        body, metadata = fetch(name, url, extension)
        return name, body, metadata

    bodies, sources = {}, {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for name, body, metadata in executor.map(get, jobs):
            bodies[name], sources[name] = body, metadata
    write_json(RAW / "manifest.json", sources)
    print(f"HTTP sources: {sum(body is not None for body in bodies.values())}/{len(jobs)}", flush=True)
    return bodies, sources


def load_archives():
    sources = json.loads((RAW / "manifest.json").read_bytes())
    frozen_at = json.loads((OUT / "frozen.json").read_bytes())["frozen_at_utc"]
    bodies = {}
    for name, url, extension in source_jobs():
        record = sources[name]
        selected = record["selected"]
        if record["url"] != url or not selected or selected["status_code"] != 200:
            raise ValueError(f"Required source is missing from the archive: {name}")
        for attempt in record["attempts"]:
            if attempt["requested_at_utc"] < frozen_at:
                raise ValueError(f"Source was requested before the freeze: {name}")
            for response in attempt["responses"]:
                path = RAW / response["file"]
                if path.stat().st_size != response["bytes"] or sha256(path) != response["sha256"]:
                    raise ValueError(f"Archived response failed identity check: {path}")
        body = (RAW / selected["file"]).read_bytes()
        if extension == "pdf" and not body.startswith(b"%PDF-"):
            raise ValueError(f"Recorded announcement is not a PDF: {name}")
        bodies[name] = body
    return bodies, sources


def quote_rows(records, eastmoney):
    rows = {}
    for entry in records:
        values = entry.split(",") if eastmoney else entry
        day, opened, closed, high, low, lots = values[:6]
        row = dict(zip(OHLC, map(Decimal, (opened, high, low, closed))))
        row["volume_shares"] = Decimal(lots) * 100
        if eastmoney:
            row["pre_close"] = row["close"] - Decimal(values[9])
            row["amount_yuan"] = Decimal(values[6])
        if day in rows or not WINDOW[0] <= day <= WINDOW[1]:
            raise ValueError(f"Duplicate or out-of-window quote: {day}")
        if any(not row[key].is_finite() or row[key] <= 0 for key in OHLC):
            raise ValueError(f"Invalid OHLC price: {day}")
        if not row["low"] <= min(row["open"], row["close"]) <= max(row["open"], row["close"]) <= row["high"]:
            raise ValueError(f"Invalid OHLC envelope: {day}")
        if any(row[key] < 0 for key in ("volume_shares", "amount_yuan") if key in row):
            raise ValueError(f"Negative turnover: {day}")
        rows[day] = row
    if not rows:
        raise ValueError("Empty quote series")
    return dict(sorted(rows.items()))


def parse_market_data(code, bodies):
    em = []
    for fqt in range(3):
        payload = json.loads(bodies[f"{code}-eastmoney-fqt{fqt}"])["data"]
        if payload["code"] != code or payload["market"] != 1 or payload["decimal"] != 3:
            raise ValueError(f"Invalid Eastmoney instrument or price precision: {code}, fqt={fqt}")
        em.append(quote_rows(payload["klines"], eastmoney=True))
    records = []
    for year in YEARS:
        payload = json.loads(bodies[f"{code}-tencent-{year}"])
        records.extend(payload["data"][f"sh{code}"]["day"])
    return *em, quote_rows(records, eastmoney=False)


def parse_fund_events(body):
    page = body.decode("gb18030", errors="replace")
    events = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        cells = [unescape(re.sub(r"<[^>]+>", "", cell)).strip()
                 for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) < 4 or not re.fullmatch(r"[0-9]{4}.*", cells[0]):
            continue
        if len(cells) == 5:
            _, record, date, terms, payment = cells
            cash = re.search(r"10[^0-9]+([0-9]+(?:[.][0-9]+)?)", terms)
            if not cash:
                raise ValueError(f"Unrecognized dividend terms: {terms}")
            events.append({
                "kind": "cash_dividend", "date": date, "record_date": record,
                "payment_date": payment, "cash_yuan_per_share": Decimal(cash[1]) / 10,
            })
        elif len(cells) == 4:
            _, date, description, ratio = cells
            old, new = map(Decimal, ratio.split(":"))
            events.append({
                "kind": "split", "date": date, "description": description, "new_shares_per_old_share": new / old,
            })
        else:
            raise ValueError(f"Unrecognized Eastmoney event row: {cells}")
    if not events:
        raise ValueError("Eastmoney fund event tables contain no recognized entries")
    return sorted(events, key=lambda event: event["date"])


def compare_providers(em, tx):
    fields = (
        "date", "ohlc_diff", "max_abs_ohlc_yuan", "volume_delta_shares",
        *(f"{key}_{source}" for key in (*OHLC, "volume_shares") for source in ("eastmoney", "tencent")),
    )
    overlap = sorted(em.keys() & tx.keys())
    differences = []
    max_ohlc = dict.fromkeys(OHLC, Decimal(0))
    for day in overlap:
        left, right = em[day], tx[day]
        deltas = {key: abs(left[key] - right[key]) for key in OHLC}
        max_ohlc = {key: max(max_ohlc[key], deltas[key]) for key in OHLC}
        fields_changed = [key for key, value in deltas.items() if value]
        volume_delta = left["volume_shares"] - right["volume_shares"]
        if fields_changed or volume_delta:
            differences.append({
                "date": day, "ohlc_diff": ",".join(fields_changed),
                "max_abs_ohlc_yuan": max(deltas.values()), "volume_delta_shares": volume_delta,
                **{f"{key}_{source}": row[key] for key in (*OHLC, "volume_shares")
                   for source, row in (("eastmoney", left), ("tencent", right))},
            })
    price_diffs = [row for row in differences if row["ohlc_diff"]]
    return fields, differences, {
        "overlap_days": len(overlap),
        "eastmoney_only_dates": sorted(em.keys() - tx.keys()),
        "tencent_only_dates": sorted(tx.keys() - em.keys()),
        "max_abs_ohlc_yuan": max(max_ohlc.values()) if overlap else None,
        "max_abs_by_field_yuan": max_ohlc if overlap else None,
        "price_difference_dates": price_diffs,
        "price_difference_dates_over_one_tick": [row["date"] for row in price_diffs if row["max_abs_ohlc_yuan"] > TICK],
        "volume_difference_count": sum(row["volume_delta_shares"] != 0 for row in differences),
        "volume_difference_over_one_lot_dates": [row["date"] for row in differences if abs(row["volume_delta_shares"]) > 100],
        "max_abs_volume_difference_shares": max((abs(row["volume_delta_shares"]) for row in differences), default=0),
    }


def audit_calendar(asset_dir, calendar, markets, suspensions):
    expected = set(calendar)
    calendar_checks = {}
    differences = []
    for source, series in markets.items():
        missing = sorted(expected - series.keys())
        extra = sorted(series.keys() - expected)
        calendar_checks[source] = {
            "rows": len(series), "start": min(series), "end": max(series),
            "missing_dates": missing, "extra_dates": extra,
            "unexplained_missing_dates": [day for day in missing if day not in suspensions],
            "announced_suspensions_with_quote": sorted(series.keys() & suspensions.keys()),
        }
        differences.extend({
            "source": source, "date": day, "status": "announced_full_day_suspension" if day in suspensions else "missing",
        } for day in missing)
        differences.extend({"source": source, "date": day, "status": "extra"} for day in extra)
    write_csv(asset_dir / "calendar-differences.csv", ("source", "date", "status"), differences)
    return calendar_checks


def adjustment_evidence(previous_day, day, em, qfq, hfq):
    before, after = em[previous_day]["close"], em[day]["close"]
    evidence = {}
    for label, series in (("qfq", qfq), ("hfq", hfq)):
        if previous_day not in series or day not in series:
            continue
        adjusted_before, adjusted_after = series[previous_day]["close"], series[day]["close"]
        ratio_before, ratio_after = adjusted_before / before, adjusted_after / after
        offset_before, offset_after = adjusted_before - before, adjusted_after - after
        evidence.update({
            f"{label}_close_before": adjusted_before, f"{label}_close_after": adjusted_after,
            f"{label}_factor_before": ratio_before, f"{label}_factor_after": ratio_after,
            f"{label}_factor_step": ratio_after / ratio_before if ratio_before else None,
            f"{label}_offset_before_yuan": offset_before, f"{label}_offset_after_yuan": offset_after,
            f"{label}_offset_step_yuan": offset_after - offset_before,
        })
    return evidence


DAILY_FIELDS = (
    "date", "previous_quote_date", "previous_raw_close", "pre_close", "pre_close_comparable",
    "previous_raw_close_minus_pre_close_yuan", "previous_raw_close_over_pre_close",
    "previous_raw_close_minus_comparable_yuan", "previous_raw_close_over_comparable",
    "raw_jump_gt_0_0015", "comparable_jump_gt_0_0015", "open_gap_raw", "open_gap_comparable",
    "amount_per_share_yuan", "within_low_high", "within_low_high_one_tick", "zero_trade",
    "amount_cap_yuan", "action_kind",
)


def audit_daily(em, qfq, hfq, official):
    quotes, daily, action_checks, unexplained = [], [], {}, []
    factor = Decimal(1)
    previous_day = None
    event_by_market_day = {event["market_effect_date"]: event for event in official}
    for day, row in em.items():
        event = event_by_market_day.get(day, {})
        shares = event.get("new_shares_per_old_share", Decimal(1))
        cash = event.get("cash_yuan_per_share", Decimal(0))
        previous_close = em[previous_day]["close"] if previous_day else None
        pre_close = row["pre_close"]
        if pre_close <= 0:
            raise ValueError(f"Nonpositive raw pre_close: {day}")
        comparable = pre_close
        if event:
            if previous_close is None:
                raise ValueError(f"Event has no prior raw close: {day}")
            comparable = ((previous_close - cash) / shares).quantize(TICK, rounding=ROUND_HALF_UP)
            factor *= shares + cash / row["close"]
        quote = {
            "date": day, **row, "pre_close_comparable": comparable,
            "adj_factor": factor, "adj_close": row["close"] * factor,
        }
        quotes.append(quote)
        raw_diff = previous_close - pre_close if previous_close is not None else None
        comparable_diff = previous_close - comparable if previous_close is not None else None
        zero = row["volume_shares"] == 0 or row["amount_yuan"] == 0
        avg = row["amount_yuan"] / row["volume_shares"] if not zero else None
        audit_row = {
            "date": day, "previous_quote_date": previous_day, "previous_raw_close": previous_close,
            "pre_close": pre_close, "pre_close_comparable": comparable,
            "previous_raw_close_minus_pre_close_yuan": raw_diff,
            "previous_raw_close_over_pre_close": previous_close / pre_close if previous_close else None,
            "previous_raw_close_minus_comparable_yuan": comparable_diff,
            "previous_raw_close_over_comparable": previous_close / comparable if previous_close else None,
            "raw_jump_gt_0_0015": raw_diff is not None and abs(raw_diff) > JUMP,
            "comparable_jump_gt_0_0015": comparable_diff is not None and abs(comparable_diff) > JUMP,
            "open_gap_raw": row["open"] / pre_close - 1,
            "open_gap_comparable": row["open"] / comparable - 1,
            "amount_per_share_yuan": avg,
            "within_low_high": row["low"] <= avg <= row["high"] if avg is not None else None,
            "within_low_high_one_tick": row["low"] - TICK <= avg <= row["high"] + TICK if avg is not None else None,
            "zero_trade": zero,
            "amount_cap_yuan": row["amount_yuan"] * Decimal(".005"),
            "action_kind": event.get("kind"),
        }
        daily.append(audit_row)
        evidence = adjustment_evidence(previous_day, day, em, qfq, hfq) if previous_day else {}
        # The provider uses a multiplicative adjustment for the split and additive offsets for cash.
        if event.get("kind") == "split":
            split_error = (evidence.get("hfq_close_after", 0) - row["close"] * shares
                           * evidence.get("hfq_factor_before", 0))
            qfq_error = (evidence.get("qfq_close_before", 0) - previous_close / shares
                         * evidence.get("qfq_factor_after", 0))
            adjusted_match = bool(evidence) and abs(split_error) <= TICK and abs(qfq_error) <= TICK
        elif event:
            adjusted_match = all(
                abs(evidence.get(f"{label}_offset_step_yuan", Decimal("Infinity")) - cash) <= TICK
                for label in ("qfq", "hfq")
            )
        else:
            adjusted_match = None
        if event or raw_diff:
            action_checks[day] = {
                **audit_row, **evidence, "secondary_adjustments_match_announcement": adjusted_match,
                "provider_pre_close_matches_comparable": pre_close == comparable,
            }
        if not event and previous_day:
            if any(item.get("kind") == "split" for item in official):
                step = evidence.get("hfq_factor_step")
                unexpected_adjustment = step is not None and abs(step - 1) > JUMP
            else:
                unexpected_adjustment = any(abs(evidence.get(f"{label}_offset_step_yuan", 0)) > JUMP
                                            for label in ("qfq", "hfq"))
            if audit_row["raw_jump_gt_0_0015"] or unexpected_adjustment:
                unexplained.append({**audit_row, **evidence, "unexpected_secondary_adjustment": unexpected_adjustment})
        previous_day = day
    return quotes, daily, action_checks, unexplained


def event_key(event):
    if event["kind"] == "cash_dividend":
        return tuple(event[key] for key in ("kind", "date", "record_date", "payment_date", "cash_yuan_per_share"))
    return event["kind"], event["date"], event["new_shares_per_old_share"]


def audit_asset(code, calendar, bodies, sources):
    asset_dir = DATA / code
    asset_dir.mkdir(parents=True, exist_ok=True)
    em, qfq, hfq, tx = parse_market_data(code, bodies)
    listed = parse_fund_events(bodies[f"{code}-fund-events"])
    in_window = [event for event in listed if WINDOW[0] <= event["date"] <= WINDOW[1]]
    table_keys = {event_key(event) for event in in_window}
    official = OFFICIAL_EVENTS[code]
    table_match = table_keys == {event_key(event) for event in official}
    suspensions = {event["date"]: event for event in official if event["kind"] == "split"
                   and event["date"] != event["market_effect_date"]}
    calendars = audit_calendar(asset_dir, calendar, {
        "eastmoney_fqt0": em, "tencent_day": tx, "eastmoney_fqt1": qfq, "eastmoney_fqt2": hfq,
    }, suspensions)
    diff_fields, differences, providers = compare_providers(em, tx)
    quotes, daily, event_checks, unexplained = audit_daily(em, qfq, hfq, official)
    events = [{
        **event,
        "fund_table_row_matches_announcement": event_key(event) in table_keys,
        "cached_announcements": [{"requested_url": sources[name]["url"], **sources[name]["selected"]}
                                 for name in event["announcement_sources"]],
        "full_day_suspension": event["date"] in suspensions,
        "quote_reference_audit": event_checks.get(event["market_effect_date"]),
    } for event in official]
    zero_em = [row["date"] for row in daily if row["zero_trade"]]
    zero_tx = [day for day, row in tx.items() if row["volume_shares"] == 0]
    volume_checks = {}
    for label, field in (("strict", "within_low_high"), ("one_tick", "within_low_high_one_tick")):
        violations = [{
            "date": row["date"], "amount_per_share_yuan": row["amount_per_share_yuan"],
            **{key: em[row["date"]][key] for key in ("low", "high", "volume_shares", "amount_yuan")},
        } for row in daily if row[field] is False]
        volume_checks[label] = {"checked_days": len(em) - len(zero_em), "violations": violations}
    raw_gaps = [row["date"] for row in daily if abs(row["open_gap_raw"]) > Decimal(".04")]
    comparable_gaps = [row["date"] for row in daily if abs(row["open_gap_comparable"]) > Decimal(".04")]
    low_turnover = [row for row in daily if row["amount_cap_yuan"] < 10000]
    min_amount = min(row["amount_yuan"] for row in em.values())

    quote_path = asset_dir / "quotes.csv"
    write_csv(quote_path, (*QUOTE_FIELDS, "pre_close_comparable", "adj_factor", "adj_close"), quotes)
    write_csv(asset_dir / "daily-audit.csv", DAILY_FIELDS, daily)
    write_csv(asset_dir / "provider-differences.csv", diff_fields, differences)
    if code == "513100":
        gap_dates = set(raw_gaps) | set(comparable_gaps)
        write_csv(asset_dir / "opening-gaps.csv", DAILY_FIELDS, (row for row in daily if row["date"] in gap_dates))
    if code == "511010":
        write_csv(asset_dir / "low-turnover.csv", DAILY_FIELDS, low_turnover)
    write_csv(asset_dir / "zero-trades.csv", ("source", "date", "volume_shares", "amount_yuan"), [
        {"source": source, "date": day, "volume_shares": series[day]["volume_shares"],
         "amount_yuan": series[day].get("amount_yuan")}
        for source, dates, series in (("eastmoney_fqt0", zero_em, em), ("tencent_day", zero_tx, tx))
        for day in dates
    ])
    changes = [row for row in daily if row["previous_raw_close_minus_pre_close_yuan"]]
    action_record = {
        "fund_table_url": FUND_EVENTS.format(code=code),
        "fund_table_matches_all_in_window_announcements": table_match,
        "fund_table_in_window": in_window,
        "fund_table_outside_window": [event for event in listed if event not in in_window],
        "confirmed_events": events,
        "confirmed_full_day_suspensions": sorted(suspensions),
        "raw_pre_close_all_nonzero_jumps": [event_checks[row["date"]] for row in changes],
        "raw_pre_close_jumps_gt_0_0015": [row["date"] for row in changes if row["raw_jump_gt_0_0015"]],
        "comparable_pre_close_jumps_gt_0_0015": [row["date"] for row in daily if row["comparable_jump_gt_0_0015"]],
        "unexplained_candidates": unexplained,
    }
    return {
        "name": ASSETS[code],
        "quotes_file": quote_path.relative_to(DATA).as_posix(),
        "quotes_sha256": sha256(quote_path),
        "calendar": calendars,
        "providers": providers,
        "amount_volume": volume_checks,
        "zero_trade_dates": {"eastmoney_fqt0": zero_em, "tencent_day": zero_tx},
        "opening_gap_gt_4pct": {
            "denominator": len(em), "raw_count": len(raw_gaps), "raw_fraction": Decimal(len(raw_gaps)) / len(em),
            "raw_dates": raw_gaps, "comparable_count": len(comparable_gaps),
            "comparable_fraction": Decimal(len(comparable_gaps)) / len(em), "comparable_dates": comparable_gaps,
        },
        "turnover_capacity": {
            "capacity_fraction": .005, "minimum_required_capacity_yuan": 10000,
            "minimum_amount_yuan": min_amount,
            "minimum_amount_dates": [day for day, row in em.items() if row["amount_yuan"] == min_amount],
            "minimum_capacity_yuan": min(row["amount_cap_yuan"] for row in daily),
            "low_capacity_dates": [row["date"] for row in low_turnover],
        },
        "corporate_actions": {
            "verified_event_count": len(events),
            "raw_pre_close_nonzero_count": len(changes),
            "confirmed_full_day_suspensions": sorted(suspensions),
            "archive_crosscheck_pass": table_match and not unexplained and all(
                event["quote_reference_audit"] and event["quote_reference_audit"]["secondary_adjustments_match_announcement"]
                for event in events
            ),
        },
    }, action_record


def replay_blockers(assets):
    blockers = []
    for code, asset in assets.items():
        if any(check["unexplained_missing_dates"] or check["extra_dates"] or check["announced_suspensions_with_quote"]
               for check in asset["calendar"].values()):
            blockers.append(f"{code} 存在未解释的交易日历差异")
        if asset["providers"]["price_difference_dates_over_one_tick"]:
            blockers.append(f"{code} 双源 OHLC 超过一档的日期待核对")
        if asset["amount_volume"]["one_tick"]["violations"]:
            blockers.append(f"{code} 东财成交额除以成交份数超出日内价区间一档的日期待核对")
        if not asset["corporate_actions"]["archive_crosscheck_pass"]:
            blockers.append(f"{code} 公司行动交叉核查存在未决项")
    return blockers


def markdown_report(audit, ledger):
    lines = [
        "# R87 第一阶段数据审计", "",
        f"区间为 2015-01-01 至 2025-12-31。本地交易日历有 {audit['calendar_days']} 天，"
        "其中 2016–2025 年 2,430 天。黄金和股票侧 17 项共享输入均通过 R85 身份复核。"
        f"本次审计使用冻结后归档的 {audit['source_count']} 份响应，未计算组合回测收益。", "",
        "| 代码 | 东财 / 腾讯 / 重叠日数 | 最大 OHLC 价差 / 差异日 | 缺日（东财 / 腾讯） | 多余日（东财 / 腾讯） | 零成交日（东财 / 腾讯） | 量价超界（严格 / 允许一档） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, asset in audit["assets"].items():
        em, tx = (asset["calendar"][label] for label in ("eastmoney_fqt0", "tencent_day"))
        cross, zero, volume = (asset[key] for key in ("providers", "zero_trade_dates", "amount_volume"))
        lines.append(
            f"| {code} | {em['rows']:,} / {tx['rows']:,} / {cross['overlap_days']:,} | "
            f"{cross['max_abs_ohlc_yuan']:.3f} 元 / {len(cross['price_difference_dates'])} 日 | "
            f"{len(em['missing_dates'])} / {len(tx['missing_dates'])} | {len(em['extra_dates'])} / {len(tx['extra_dates'])} | "
            f"{len(zero['eastmoney_fqt0'])} / {len(zero['tencent_day'])} | "
            f"{len(volume['strict']['violations'])} / {len(volume['one_tick']['violations'])} |"
        )
    lines += ["", "## 双源差异、停牌与流动性", ""]
    for code, asset in audit["assets"].items():
        cross = asset["providers"]
        dates = "、".join(row["date"] for row in cross["price_difference_dates"])
        halts = "、".join(asset["corporate_actions"]["confirmed_full_day_suspensions"]) or "无"
        lines.append(
            f"- **{code}** 全日停牌 {halts}。双源 OHLC 差异日为 {dates or '无'}。"
            f"成交量差异 {cross['volume_difference_count']} 日，最大相差 "
            f"{cross['max_abs_volume_difference_shares']:,} 份。"
        )
    gap = audit["assets"]["513100"]["opening_gap_gt_4pct"]
    bond = audit["assets"]["511010"]
    cap = bond["turnover_capacity"]
    outliers = "、".join(row["date"] for row in bond["amount_volume"]["one_tick"]["violations"])
    lines += [
        f"- **513100 开盘绝对跳空超过 4%**按原昨收计为 {gap['raw_count']}/{gap['denominator']:,}"
        f" 天（{gap['raw_fraction']:.4%}），按可比昨收计为 {gap['comparable_count']} 天"
        f"（{gap['comparable_fraction']:.4%}）。两种口径差异日期为 "
        f"{'、'.join(sorted(set(gap['raw_dates']) ^ set(gap['comparable_dates']))) or '无'}。",
        f"- **511010 流动性**按日成交额的 0.5% 计，低于 10,000 元有 {len(cap['low_capacity_dates'])} 天。"
        f"最低日成交额为 {cap['minimum_amount_yuan']:,.2f} 元（{'、'.join(cap['minimum_amount_dates'])}），"
        f"对应容量 {cap['minimum_capacity_yuan']:,.2f} 元。",
        "- 成交量以手乘 100 换算为份，成交额为元。腾讯 day 无成交额字段，量价区间使用东财字段。"
        f"511010 允许一档仍超界的日期为 {outliers or '无'}。盘中临停时长需要盘中数据。", "",
        "## 公司行动", "",
        "| 代码 | 生效日 | 事项 | 公告发放日 | 行情核验 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for code, asset in ledger["assets"].items():
        for event in asset["confirmed_events"]:
            check = event["quote_reference_audit"]
            if event["kind"] == "split":
                terms = f"1 份拆为 {event['new_shares_per_old_share']:.0f} 份，当日停牌，{event['market_effect_date']} 复牌"
            else:
                terms = f"每份现金 {event['cash_yuan_per_share']:.4f} 元"
            if check and event["kind"] == "split":
                reference = f"可比昨收 {check['pre_close_comparable']:.3f} 元，后复权因子阶跃 {check['hfq_factor_step']:.3f} 倍"
            elif check:
                reference = f"可比昨收 {check['pre_close_comparable']:.3f} 元，后复权价差阶跃 {check['hfq_offset_step_yuan']:.3f} 元"
            else:
                reference = "复权行情待核对"
            links = "、".join(f"[公告 {index}]({item['url']})"
                             for index, item in enumerate(event["cached_announcements"], start=1))
            lines.append(f"| {code} | {event['date']} | {terms} | {event.get('payment_date', '—')} | {reference}。{links} |")
    raw_jumps = sum(asset["corporate_actions"]["raw_pre_close_nonzero_count"] for asset in audit["assets"].values())
    lines += [
        "", f"东财原始昨收为 close 减 f60，两标的共有 {raw_jumps} 个原始非零跳变日。"
        "本次核实的公司行动在东财原始昨收中未显示对应调整，可比昨收按公告条款推导。"
        "分红发放日采用公告日期，券商账户实到时间未核验。", "",
        "quotes.csv 保留原价和原始昨收。可比昨收在事件日将上一原收盘扣除每旧份现金红利，"
        "再除以每旧份换得的新份数，四舍五入至 0.001 元。"
        "因果总收益复权收盘等于原收盘乘 adj_factor，首日因子为 1。"
        "在有报价的事件日，因子乘以「每旧份换得的新份数 + 每旧份现金红利 ÷ 当日原收盘价」。"
        "信号按除息日收盘再投入红利，现金发放日期独立保留。", "",
        "## 回放数据门槛", "",
        "**暂未通过。**" if audit["replay_gate"]["blockers"] else "**通过。**",
    ]
    if audit["replay_gate"]["blockers"]:
        lines.append("")
        lines.extend(f"- {blocker}。" for blocker in audit["replay_gate"]["blockers"])
    lines += ["", "逐日差异见各代码目录的 CSV。原始响应的 URL、HTTP 状态和 SHA-256 见 raw/manifest.json。", ""]
    return "\n".join(lines)


def main():
    calendar = freeze()
    bodies, sources = load_archives()
    assets, by_asset = {}, {}
    with localcontext() as context:
        context.prec = 40
        for code in ASSETS:
            assets[code], by_asset[code] = audit_asset(code, calendar, bodies, sources)
    ledger = {
        "window": WINDOW,
        "raw_pre_close": "Eastmoney fqt=0 close minus f60",
        "comparable_pre_close": "(prior raw close - cash per old share) / new shares per old share; round half up to 0.001",
        "signal_total_return": {
            "start_factor": 1,
            "event_multiplier": "new shares per old share + cash per old share / current raw close",
            "adjusted_close": "raw close multiplied by adj_factor",
            "cash_timing": "ex-date close reinvestment for signal; published payment date recorded separately",
        },
        "assets": by_asset,
    }
    blockers = replay_blockers(assets)
    audit = {
        "round": "R87", "stage": 1, "audit_complete": True, "audited_at_utc": utc_now(),
        "window": WINDOW, "calendar_days": len(calendar), "calendar_days_2016_2025": 2430,
        "frozen_sha256": sha256(OUT / "frozen.json"),
        "source_count": len(bodies), "source_manifest": "raw/manifest.json",
        "source_manifest_sha256": sha256(RAW / "manifest.json"),
        "mode": "offline archived responses", "portfolio_backtest_computed": False,
        "price_tick_yuan": TICK, "corporate_actions_file": "corporate-actions.json", "assets": assets,
        "replay_gate": {"pass": not blockers, "blockers": blockers},
    }
    write_json(DATA / "corporate-actions.json", ledger)
    write_json(DATA / "audit.json", audit)
    report = markdown_report(audit, ledger)
    (DATA / "数据审计.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    print(f"R87 audit complete: {len(bodies)} verified archives; replay gate pass={not blockers}", flush=True)


if __name__ == "__main__":
    main()
