import json
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

import pytest

from quant_platform import champion
from quant_platform.data_sources import SampleSource
from quant_platform.storage import DataPortal, MarketDatabase
from quant_platform.strategy import strategy_catalog


CHAMPION = "three_asset_champion"
SUBRANGE = {"start_date": "2023-01-01", "end_date": "2025-12-31"}
CUSTOM_WEIGHTS = {
    "allocation_mode": "custom",
    "stock_weight": 0.40,
    "gold_weight": 0.25,
    "nasdaq_weight": 0.30,
    "cash_reserve": 0.05,
}


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    directory = tmp_path_factory.mktemp("champion_api")
    test_db = MarketDatabase(directory / "market.sqlite")
    test_db.upsert_daily(SampleSource().fetch_daily("000001.SZ", "2024-01-02", "2024-01-05"))

    # ApiHandler initializes its default database when the module is first imported.
    with patch.object(MarketDatabase, "_init_schema"):
        from quant_platform import server

    class TestHandler(server.ApiHandler):
        db = test_db
        portal = DataPortal(test_db)

    with pytest.MonkeyPatch.context() as isolated:
        isolated.setattr(server, "RESULTS", {})
        isolated.setattr(server, "POSITION_FILE", directory / "positions.json")
        with ThreadingHTTPServer(("127.0.0.1", 0), TestHandler) as httpd:
            thread = Thread(target=httpd.serve_forever, daemon=True)
            thread.start()

            def request(path, body=None):
                with closing(HTTPConnection("127.0.0.1", httpd.server_port, timeout=120)) as connection:
                    if body is None:
                        connection.request("GET", path)
                    else:
                        connection.request(
                            "POST", path, json.dumps(body), {"Content-Type": "application/json"}
                        )
                    with connection.getresponse() as response:
                        return response.status, json.load(response)

            try:
                yield request
            finally:
                httpd.shutdown()
                thread.join()


def test_strategy_catalog_lists_champion_first():
    catalog = strategy_catalog()
    assert catalog[0]["name"] == CHAMPION
    assert {"moving_average", "momentum", "gap_t_tactic", "divergence_flow", "divergence_tactic"} <= {
        item["name"] for item in catalog
    }


def test_strategies_endpoint_reports_default(api):
    status, result = api("/api/strategies")
    assert status == HTTPStatus.OK
    assert result["default_strategy"] == CHAMPION
    assert result["strategies"] == strategy_catalog()


def test_champion_endpoint_returns_complete_snapshot(api):
    status, result = api("/api/champion")
    assert status == HTTPStatus.OK
    assert result["disclosure"]["verified"] is True
    snapshot = champion.read_snapshot()
    for section in ("summary", "yearly", "phases", "curves"):
        assert result[section] == snapshot[section]
    assert result["live_engine_available"] is champion.live_engine_available()


@pytest.mark.parametrize(
    "overrides",
    [{"cost_multiplier": 1}, {"cost_multiplier": 2}, {"phase_offset": 3}, CUSTOM_WEIGHTS],
    ids=["standard-1x", "standard-2x", "phase-3", "custom"],
)
def test_champion_backtest_replays_local_engine(api, overrides):
    status, result = api("/api/backtests", {"universe": "all", "params": overrides})
    assert status == HTTPStatus.OK, result
    assert result["strategy_name"] == CHAMPION
    assert result["source_mode"] == "live_engine"
    assert result["trades"]
    for key, value in overrides.items():
        assert result["config"][key] == value
    phase = overrides.get("phase_offset", 0)
    assert result["first_trade_session"] == result["equity_curve"][phase]["trade_date"]


@pytest.fixture(params=["forced", "engine-unavailable"])
def offline_request(request, monkeypatch):
    if request.param == "forced":
        return {"strategy_name": CHAMPION, "force_snapshot": True}
    monkeypatch.setattr(champion, "live_engine_available", lambda: False)
    return {"strategy_name": CHAMPION}


@pytest.mark.parametrize("cost", [1, 2], ids=["1x", "2x"])
@pytest.mark.parametrize("date_range", [{}, SUBRANGE], ids=["full", "subrange"])
def test_champion_backtest_uses_offline_snapshot(api, offline_request, cost, date_range):
    status, result = api("/api/backtests", {**offline_request, "cost_multiplier": cost, **date_range})
    assert status == HTTPStatus.OK, result
    assert result["source_mode"] == "offline_snapshot"
    assert "原账户区间表现" in result["source_label"]
    assert result["config"]["cost_multiplier"] == cost
    dates = [row["trade_date"] for row in result["equity_curve"]]
    assert dates[0] == ("2023-01-03" if date_range else "2018-01-02")
    assert dates[-1] == "2025-12-31"


@pytest.mark.parametrize(
    "overrides",
    [
        {"initial_cash": 200000},
        CUSTOM_WEIGHTS,
        {"phase_offset": 1},
        {"cost_multiplier": 1.5},
        {"rebalance_band": 0.05},
    ],
    ids=["principal", "custom", "phase", "cost", "band"],
)
def test_champion_offline_backtest_rejects_unsupported_parameters(api, offline_request, overrides):
    status, result = api("/api/backtests", {**offline_request, "params": overrides})
    assert status == HTTPStatus.BAD_REQUEST, result
    assert "离线" in result["error"]


def test_champion_result_is_available_by_id(api):
    status, result = api("/api/backtests", {"force_snapshot": True})
    assert status == HTTPStatus.OK
    assert result["strategy_name"] == CHAMPION
    assert api(f"/api/backtests/{result['id']}") == (HTTPStatus.OK, result)


def test_explicit_legacy_strategy_runs_daily_backtest(api):
    status, result = api("/api/backtests", {
        "strategy_name": "moving_average",
        "symbols": ["000001.SZ"],
        "start_date": "2024-01-02",
        "end_date": "2024-01-05",
    })
    assert status == HTTPStatus.OK, result
    assert result["config"]["strategy_name"] == "moving_average"
    assert len(result["equity_curve"]) == 4
    assert "monthly_returns" in result
