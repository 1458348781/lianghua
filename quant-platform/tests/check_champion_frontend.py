"""Run the champion frontend acceptance checks in headless Edge."""

import json
import sys
from contextlib import closing, contextmanager, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "frontend"
sys.path.insert(0, str(ROOT))

from quant_platform import champion
from quant_platform.server import ApiHandler as QuantPlatformHandler

BACKTEST = "**/api/backtests"
EMPTY_SIGNALS = {
    "items": [], "counts": {"candidate": 0, "triggered": 0, "tail_ready": 0, "invalid": 0},
    "quote_datetime": "测试", "scanned_symbols": 0, "universe": "all",
}


@contextmanager
def local_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), QuantPlatformHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def scenario(browser, browser_errors):
    with local_server() as url, closing(browser.new_page(viewport={"width": 1440, "height": 1000})) as page:
        page.on("pageerror", lambda error: browser_errors.append(str(error)))
        page.route("**/api/realtime/signal-engine", lambda route: route.fulfill(json=EMPTY_SIGNALS))
        page.route("**/api/positions", lambda route: route.fulfill(json={"positions": [], "closed_positions": []}))
        page.goto(f"{url}/?dev", wait_until="domcontentloaded")
        expect(page.locator("#championOverview")).to_be_visible()
        yield page
        assert not browser_errors, browser_errors


def check_metrics(page, kpis, annual_return):
    for value in kpis:
        expect(page.locator("#championKpis")).to_contain_text(value)
    years = page.locator("#championYearlyRows tr")
    expect(years).to_have_count(8)
    row_2025 = years.filter(has=page.get_by_role("rowheader", name="2025", exact=True))
    expect(row_2025.locator("td").first).to_have_text(annual_return)


def open_report(page, source_mode):
    with page.expect_response(BACKTEST, timeout=120_000) as pending:
        page.locator("#championOpenReport").click()
    response = pending.value
    assert response.ok, response.text()
    assert response.json()["source_mode"] == source_mode
    page.wait_for_function("location.hash === '#result'")


def open_params(page):
    page.locator('nav a[href="#overview"]').click()
    page.locator("#championOpenParams").click()
    expect(page.locator("#paramsDrawer")).to_be_visible()


def screenshot(page, screenshots, name, *, full_page=True):
    path = OUT / f"champion-{name}.png"
    page.screenshot(path=path, full_page=full_page, animations="disabled")
    screenshots.append(path.relative_to(ROOT).as_posix())


def check_live(page, screenshots):
    expect(page.locator("#championEquityChart canvas").first).to_be_visible()
    expect(page.locator("#strategyName")).to_have_value("three_asset_champion")
    check_metrics(page, ("+20.58%", "−12.70%", "20 / 20 起点 ≤ 15% 达标", "+40.24%", "1.60"), "+48.92%")
    for text in ("用户指定默认", "研究双参考硬门槛：未晋级", "已通过审计"):
        expect(page.locator("#championOverview")).to_contain_text(text)
    screenshot(page, screenshots, "overview-1440")

    page.locator('[data-champion-cost="2"]').click()
    check_metrics(page, ("+19.28%", "−13.05%", "+38.05%", "1.51"), "+46.90%")
    for comparison in ("pure_stock_champion", "", "three_asset_baseline"):
        page.locator("#championComparison").select_option(comparison)
        expect(page.locator("#championYearlyTable")).to_have_attribute("data-comparison", comparison or "none")
    with page.expect_download() as pending:
        page.locator("#championExport").click()
    exported = json.loads(pending.value.path().read_text(encoding="utf-8"))
    assert exported["source_hashes"] and exported["cost_multiplier"] == 2
    assert len(exported["yearly_returns"]) == 8 and len(exported["phase_summary"]) == 20

    page.locator('[data-champion-cost="1"]').click()
    open_report(page, "live_engine")
    for chart in ("championPhaseChart", "equityChart", "drawdownChart", "monthlyChart"):
        expect(page.locator(f"#{chart} canvas").first).to_be_visible()
    expect(page.locator("#championResultAudit")).to_be_visible()
    expect(page.locator("#championResultYearlyRows tr")).to_have_count(8)
    screenshot(page, screenshots, "result-1440")

    open_params(page)
    expect(page.locator(".champion-legacy:visible")).to_have_count(0)
    for selector in ("#runAllBtn", "#scanBtn"):
        expect(page.locator(selector)).to_be_hidden()
    expect(page.locator("#initialCash")).to_have_value("100000")
    page.locator("#championAllocationMode").select_option("custom")
    page.locator("#championStockWeight").fill("50")
    page.locator("#runBtn").click()
    expect(page.locator("#runError")).to_be_visible()
    expect(page.locator("#runError")).to_contain_text("100%")
    screenshot(page, screenshots, "params-1440", full_page=False)
    page.keyboard.press("Escape")
    expect(page.locator("#paramsDrawer")).to_be_hidden()
    for width, height in ((1180, 900), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
        screenshot(page, screenshots, f"overview-{width}")


def check_offline(page):
    open_params(page)
    expect(page.locator("#championReplayMode")).to_contain_text("离线快照模式")
    page.keyboard.press("Escape")
    open_report(page, "offline_snapshot")
    expect(page.locator("#tradeRows")).to_contain_text("离线快照模式仅包含成交笔数汇总")
    open_params(page)
    page.locator("#initialCash").fill("200000")
    with page.expect_response(BACKTEST) as pending:
        page.locator("#runBtn").click()
    response = pending.value
    assert response.status == 400, response.text()
    message = response.json()["error"]
    assert "离线快照仅支持 100,000 元标准账户" in message, message
    expect(page.locator("#runError")).to_be_visible()
    expect(page.locator("#runErrorText")).to_have_text(message)
    return message


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    summary = {"passed": False, "browser_errors": [], "screenshots": [], "offline_400_message": None}
    try:
        with (
            redirect_stdout(sys.stderr),
            sync_playwright() as playwright,
            closing(playwright.chromium.launch(channel="msedge", headless=True)) as browser,
        ):
            with scenario(browser, summary["browser_errors"]) as page:
                check_live(page, summary["screenshots"])
            with patch.object(champion, "live_engine_available", lambda: False):
                with scenario(browser, summary["browser_errors"]) as page:
                    summary["offline_400_message"] = check_offline(page)
        summary["passed"] = True
    finally:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
