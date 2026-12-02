const state = {
  strategies: [],
  localSymbols: [],
  selected: [],
  result: null,
  signals: [],
  candidatePool: null,
  watchlist: [],
  positions: [],
  closedPositions: [],
  watchTimer: null,
  klineTimer: null,
  positionTimer: null,
};

const $ = (id) => document.getElementById(id);
let useLocalSymbolSnapshot = false;
let activeStrategy;
let localBacktestBounds;
let legacyBacktestInputs;
const legacyInitialCash = $("initialCash").value;

const DIVERGENCE_PRESETS = {};

const MARKET_UNIVERSE_LABELS = {
  all: "全部本地股票",
  chinext: "创业板",
  star: "科创板",
  main: "主板及其他",
  selected: "已选股票",
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

const debounce = (fn, wait = 260) => {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
};

function formatPercent(value) {
  if (value === undefined || value === null || value === "") return "—";
  return `${(Number(value || 0) * 100).toFixed(2)}%`;
}

function formatPercentNumber(value) {
  if (value === undefined || value === null || value === "") return "";
  return `${Number(value || 0).toFixed(2)}%`;
}

function formatProbability(value) {
  if (value === undefined || value === null || value === "") return "";
  return `${Math.round(Number(value || 0) * 100)}%`;
}

function formatPriceRange(minValue, maxValue) {
  if (!minValue && !maxValue) return "";
  const left = minValue ? Number(minValue).toFixed(3) : "-";
  const right = maxValue ? Number(maxValue).toFixed(3) : "-";
  return `${left} ~ ${right}`;
}

function formatMoney(value) {
  return Number(value || 0).toLocaleString("zh-CN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

async function init() {
  applyDefaultDates();
  setupWorkspace();
  bindEvents();
  try {
    $("klinePeriod").value = "daily";
    $("watchSummary").textContent = "使用当前分歧战法参数，支持按全部、创业板、科创板、主板及其他分别盯盘。";
    await Promise.all([loadHealth(), loadStrategies()]);
    if (state.strategies.some((item) => item.name === champion.strategyName)) {
      void champion.load({
        onReport: runChampionRequest,
        onParams: (cost) => {
          $("strategyName").value = champion.strategyName;
          $("championCostMultiplier").value = String(cost);
          renderParams();
          updateConfigSummary();
          openDrawer("paramsDrawer");
        },
      });
    }
    await loadCandidatePool();
    await loadSymbols();
    await searchStocks("");
    refreshPositions();
    startKlineAutoRefresh();
    startPositionAutoRefresh();
    toggleWatchAutoRefresh();
  } catch (error) {
    if (!state.localSymbols.length) $("localCount").textContent = "加载失败";
    showError('workspace', error.message);
  }
}

function applyDefaultDates() {
  const end = new Date();
  const start = new Date(end);
  start.setMonth(start.getMonth() - 1);
  $("startDate").value = formatDateInput(start);
  $("endDate").value = formatDateInput(end);
}

function formatDateInput(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function bindEvents() {
  $("refreshSymbols").addEventListener("click", async () => {
    await loadSymbols();
    await searchStocks($("stockSearch").value);
  });
  $("stockSearch").addEventListener("input", debounce((event) => searchStocks(event.target.value)));
  $("searchResults").addEventListener("click", (event) => {
    const button = event.target.closest('[data-select-stock], [data-chart-stock]');
    if (!button) return;
    const stock = { symbol: button.dataset.symbol, name: button.dataset.name || button.dataset.symbol };
    if (button.hasAttribute('data-chart-stock')) openKline(stock.symbol, stock.name);
    else addStock(stock);
  });
  $("selectedStocks").addEventListener("click", (event) => {
    const button = event.target.closest('[data-chart-stock]');
    if (button) openKline(button.dataset.symbol, button.dataset.name);
  });
  $("clearSelected").addEventListener("click", () => {
    state.selected = [];
    renderSelected();
  });
  $("strategyName").addEventListener("change", renderParams);
  $("divergencePreset").addEventListener("change", applyDivergencePreset);
  $("runBtn").addEventListener("click", () => runBacktest(false));
  $("runAllBtn").addEventListener("click", () => runBacktest(true));
  $("scanBtn").addEventListener("click", scanSignals);
  $("scanScope").addEventListener("change", updateScanScope);
  $("watchRefresh").addEventListener("click", refreshWatchlist);
  $("watchAutoRefresh").addEventListener("change", toggleWatchAutoRefresh);
  $("watchInterval").addEventListener("change", () => {
    if ($("watchAutoRefresh").checked) {
      toggleWatchAutoRefresh();
    }
  });
  $("positionRefresh").addEventListener("click", refreshPositions);
  $("positionAdd").addEventListener("click", addPosition);
  $("klineSymbol").addEventListener("change", renderSelectedKline);
  $("klinePeriod").addEventListener("change", () => {
    updateKlineDateControls();
    renderSelectedKline();
  });
  for (const id of ["klineStartDate", "klineEndDate", "klineMinuteDate"]) {
    $(id).addEventListener("change", renderSelectedKline);
  }
  document.querySelectorAll("nav a").forEach((link) => {
    link.addEventListener("click", () => {
      document.querySelectorAll("nav a").forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
    });
  });
}

function startKlineAutoRefresh() {
  if (state.klineTimer) clearInterval(state.klineTimer);
  state.klineTimer = setInterval(() => {
    if ($("kline").hidden || document.hidden) return;
    if (($("klinePeriod").value || "minute") !== "minute") return;
    if (!$("klineSymbol").value && !state.selected[0]?.symbol) return;
    renderSelectedKline();
  }, 5000);
}

function startPositionAutoRefresh() {
  if (state.positionTimer) clearInterval(state.positionTimer);
  state.positionTimer = setInterval(() => refreshPositions({ silent: true }), 5000);
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    $("health").textContent = health.ok ? "服务正常" : "服务异常";
    document.querySelector('.status-dot')?.classList.toggle('connected', Boolean(health.ok));
  } catch {
    $("health").textContent = "服务异常";
  }
}

async function loadStrategies() {
  const data = await api("/api/strategies");
  state.strategies = data.strategies;
  const divergence = data.strategies.find((item) => item.name === "divergence_tactic");
  if (divergence) DIVERGENCE_PRESETS.stable = { label: "当前统一参数", params: { ...divergence.params } };
  $("strategyName").innerHTML = data.strategies
    .map((strategy) => `<option value="${strategy.name}">${strategy.label}</option>`)
    .join("");
  const preferred = [data.default_strategy, champion.strategyName, "divergence_tactic", "divergence_flow"];
  $("strategyName").value = preferred.find((name) => data.strategies.some((item) => item.name === name))
    ?? data.strategies[0]?.name ?? "";
  renderDivergencePresets();
  renderParams();
  updateConfigSummary();
}

async function loadCandidatePool() {
  try {
    const data = await api("/api/candidate-pool");
    state.candidatePool = data.pool || null;
    const candidates = data.candidates || [];
    if (!state.selected.length && candidates.length) {
      const first = candidates[0];
      addStock({ symbol: first.symbol, name: first.name || first.symbol });
      $("klineSymbol").value = first.symbol;
      $("klinePeriod").value = "daily";
      renderSelectedKline();
    }
  } catch (error) {
    state.candidatePool = null;
    console.warn("candidate pool load failed", error);
  }
}

async function loadSymbols() {
  if (!state.localSymbols.length) $("localCount").textContent = "加载中";
  let data;
  try {
    const response = await fetch('/local-symbols.json', { cache: 'no-store' });
    if (!response.ok || !response.headers.get('content-type')?.includes('json')) throw new Error('股票目录不可用');
    data = await response.json();
    if (!Array.isArray(data.symbols)) throw new Error('股票目录格式不正确');
    useLocalSymbolSnapshot = true;
  } catch {
    useLocalSymbolSnapshot = false;
    data = await api("/api/symbols");
  }
  state.localSymbols = data.symbols;
  state.latestMinuteDate = data.minute_end_date || null;
  try {
    const availability = await api('/api/market-data/minute-availability');
    state.latestMinuteDate = availability.dates.at(-1) || state.latestMinuteDate;
  } catch (error) {
    console.warn('分钟数据日期加载失败', error);
  }
  localBacktestBounds = useLocalSymbolSnapshot && data.start_date && data.end_date ? data : null;
  const latest = data.symbols.reduce((end, item) => item.end_date > end ? item.end_date : end, "");
  state.latestLocalDate = latest;
  if ($("strategyName").value !== champion.strategyName) {
    applyBacktestDateBounds(false);
    alignLegacyDatesToLocalData();
  }
  if (!$('klineEndDate').value) {
    const end = latest || formatDateInput(new Date());
    const start = new Date(`${end}T12:00:00`);
    start.setMonth(start.getMonth() - 1);
    $('klineStartDate').value = formatDateInput(start);
    $('klineEndDate').value = end;
    $('klineMinuteDate').value = state.latestMinuteDate || end;
  }
  $("localCount").textContent = `${data.symbols.length} 只`;
  const symbolRows = $("symbolRows");
  if (symbolRows) {
    symbolRows.innerHTML =
      data.symbols
        .slice(0, 300)
        .map(
          (item) => `
            <tr class="symbol-row" data-symbol="${item.symbol}" data-name="${item.name || ""}">
              <td>${item.symbol}</td>
              <td>${item.name || ""}</td>
              <td>${item.start_date || ""}</td>
              <td>${item.end_date || ""}</td>
              <td>${item.rows || 0}</td>
              <td>${item.sources || ""}</td>
            </tr>
          `,
        )
        .join("") || `<tr><td colspan="6">暂无本地行情。</td></tr>`;
    document.querySelectorAll(".symbol-row").forEach((row) => {
      row.addEventListener("click", () => {
        addStock({ symbol: row.dataset.symbol, name: row.dataset.name || row.dataset.symbol });
        openKline(row.dataset.symbol, row.dataset.name);
      });
    });
  }
  if (!state.selected.length) {
    const firstReady = data.symbols.find((item) => Number(item.rows || 0) > 0);
    if (firstReady) addStock({ symbol: firstReady.symbol, name: firstReady.name || firstReady.symbol });
  }
}

async function searchStocks(query) {
  const term = query.trim().toUpperCase();
  const data = useLocalSymbolSnapshot
    ? { stocks: state.localSymbols.filter(item => item.symbol.toUpperCase().includes(term) || (item.name || '').toUpperCase().includes(term)).slice().sort((a, b) => b.rows - a.rows || a.symbol.localeCompare(b.symbol)).slice(0, 40) }
    : await api(`/api/stocks/search?q=${encodeURIComponent(query)}&limit=40`);
  $("searchResults").innerHTML =
    data.stocks
      .map(
        (stock) => `
          <div class="stock-row">
            <button class="stock-select" data-select-stock data-symbol="${escapeHtml(stock.symbol)}" data-name="${escapeHtml(stock.name || "")}">
              <span><b>${escapeHtml(stock.name || stock.symbol)}</b><em>${escapeHtml(stock.symbol)}</em></span>
              <small>${escapeHtml(stock.start_date || "未下载")} · ${Number(stock.rows || 0)}行</small>
            </button>
            <button class="stock-chart" data-chart-stock data-symbol="${escapeHtml(stock.symbol)}" data-name="${escapeHtml(stock.name || "")}" aria-label="查看 ${escapeHtml(stock.name || stock.symbol)} K 线">K线</button>
          </div>
        `,
      )
      .join("") || `<div class="empty">没搜到，本地库可能还没有下载这只股票。</div>`;
}

function addStock(stock) {
  if (!state.selected.some((item) => item.symbol === stock.symbol)) {
    state.selected.push(stock);
    renderSelected();
  }
}

function removeStock(symbol) {
  state.selected = state.selected.filter((item) => item.symbol !== symbol);
  renderSelected();
}

function renderSelected() {
  $("selectedStocks").innerHTML =
    state.selected
      .map(
        (stock) => `
          <span class="chip">
            ${escapeHtml(stock.name || stock.symbol)}<em>${escapeHtml(stock.symbol)}</em>
            <button class="chip-chart" data-chart-stock data-symbol="${escapeHtml(stock.symbol)}" data-name="${escapeHtml(stock.name || "")}" aria-label="查看 ${escapeHtml(stock.name || stock.symbol)} K 线">K线</button>
            <button title="移除" data-remove="${escapeHtml(stock.symbol)}">×</button>
          </span>
        `,
      )
      .join("") || `<span class="hint">从上方搜索结果点选股票。</span>`;
  document.querySelectorAll("[data-remove]").forEach((button) => {
    button.addEventListener("click", () => removeStock(button.dataset.remove));
  });
  $("klineSymbol").innerHTML = state.selected
    .map((stock) => `<option value="${stock.symbol}">${stock.name || stock.symbol} · ${stock.symbol}</option>`)
    .join("");
  if (state.selected.length) renderSelectedKline();
  updateScanScope();
}

function updateScanScope(preserveResult = false) {
  const selector = $('scanScope');
  if (!selector) return;
  if (preserveResult && (state.signals.length || $('scanBtn').disabled)) return;
  if (selector.value === 'selected') $('signalSummary').textContent = `当前仅扫描已选 ${state.selected.length} 只股票；可以在上方切换扫描范围。`;
  else $('signalSummary').textContent = '当前扫描全部本地股票，耗时较长。';
}

function renderParams() {
  const name = $("strategyName").value;
  const isChampion = name === champion.strategyName;
  syncStrategyInputs(name);
  const isShortStrategy = ["divergence_tactic", "divergence_flow", "gap_t_tactic"].includes(name);
  document.querySelectorAll(".ma-param").forEach((node) => node.classList.toggle("hidden", name !== "moving_average"));
  document.querySelectorAll(".momentum-param").forEach((node) => node.classList.toggle("hidden", name !== "momentum"));
  document.querySelectorAll(".short-param").forEach((node) => node.classList.toggle("hidden", !isShortStrategy));
  document
    .querySelectorAll(".divergence-param")
    .forEach((node) => node.classList.toggle("hidden", name !== "divergence_tactic"));
  document.querySelectorAll(".flow-param").forEach((node) => node.classList.toggle("hidden", name !== "divergence_flow"));
  document.querySelectorAll(".gap-t-param").forEach((node) => node.classList.toggle("hidden", name !== "gap_t_tactic"));
  if (name === "divergence_tactic") {
    applyDivergencePreset();
  } else if (name === "divergence_flow") {
    applyFlowDefaults();
  } else if (name === "gap_t_tactic") {
    applyGapTDefaults();
  }
  champion.renderParams(isChampion);
  document.querySelectorAll(".champion-legacy").forEach((node) => node.classList.toggle("hidden", isChampion));
  $("runAllBtn").hidden = isChampion;
  $("scanBtn").hidden = isChampion;
}

function syncStrategyInputs(name) {
  if (name === activeStrategy) return;
  const isChampion = name === champion.strategyName;
  const wasChampion = activeStrategy === champion.strategyName;
  activeStrategy = name;
  if (!isChampion && !wasChampion) return;

  const { start_date, end_date, initial_cash } = champion.defaultRequest();
  const defaults = { startDate: start_date, endDate: end_date, initialCash: String(initial_cash) };
  if (isChampion) {
    legacyBacktestInputs = Object.fromEntries(Object.keys(defaults).map((id) => [id, $(id).value]));
    for (const [id, value] of Object.entries(defaults)) $(id).value = value;
  } else {
    for (const id of ["startDate", "endDate"]) {
      if ($(id).value === defaults[id]) $(id).value = legacyBacktestInputs[id];
    }
    if ($("initialCash").value === defaults.initialCash) {
      const previous = legacyBacktestInputs.initialCash;
      $("initialCash").value = previous === legacyInitialCash || previous === defaults.initialCash ? "2000000" : previous;
    }
    alignLegacyDatesToLocalData();
  }
  applyBacktestDateBounds(isChampion);
}

function applyBacktestDateBounds(isChampion) {
  for (const id of ["startDate", "endDate"]) {
    $(id).min = isChampion ? "" : localBacktestBounds?.start_date || "";
    $(id).max = isChampion ? "" : localBacktestBounds?.end_date || "";
  }
}

function alignLegacyDatesToLocalData() {
  const latest = state.latestLocalDate;
  const end = new Date();
  const start = new Date(end);
  start.setMonth(start.getMonth() - 1);
  if (!latest || latest >= $("endDate").value || $("endDate").value !== formatDateInput(end)
      || $("startDate").value !== formatDateInput(start)) return;
  const localStart = new Date(`${latest}T12:00:00`);
  localStart.setMonth(localStart.getMonth() - 1);
  $("startDate").value = formatDateInput(localStart);
  $("endDate").value = latest;
  updateConfigSummary();
}

function renderDivergencePresets() {
  $("divergencePreset").innerHTML = Object.entries(DIVERGENCE_PRESETS)
    .map(([key, preset]) => `<option value="${key}">${preset.label}</option>`)
    .join("");
  $("divergencePreset").value = "stable";
}

function applyDivergencePreset() {
  const preset = DIVERGENCE_PRESETS[$("divergencePreset").value] || DIVERGENCE_PRESETS.stable;
  const params = preset.params;
  $("maxPositions").value = params.max_positions;
  $("holdDays").value = params.hold_days || 3;
  $("stopLoss").value = params.stop_loss;
  $("entryMinOpenGapPctChg").value = params.entry_min_open_gap_pct_chg;
  $("entryMaxOpenGapPctChg").value = params.entry_max_open_gap_pct_chg;
  $("entryMinHighFromOpenPctChg").value = params.entry_min_high_from_open_pct_chg;
  $("day2MaxVolumeRatio").value = params.day2_max_volume_ratio;
  $("day2MinClosePosition").value = params.day2_min_close_position;
  $("day2MaxUpperShadow").value = params.day2_max_upper_shadow;
  $("day2MinCloseVsDay1Close").value = params.day2_min_close_vs_day1_close;
}

function applyFlowDefaults() {
  $("maxPositions").value = 3;
  $("holdDays").value = 3;
  $("stopLoss").value = -0.03;
  $("flowDay2HighLimit").value = 8;
  $("flowDay2LowLimit").value = -3;
  $("flowDay2VolumeRatio").value = 2;
  $("flowSidewaysDays").value = 22;
  $("flowPullbackMa").value = 5;
  $("flowPullbackNear").value = 1;
  $("flowMaxWaitDays").value = 8;
}

function applyGapTDefaults() {
  $("maxPositions").value = 3;
  $("holdDays").value = 5;
  $("stopLoss").value = -0.03;
  $("gapSupportWindow").value = 5;
  $("gapSupportNear").value = 1;
  $("gapSupportConfirm").value = 1;
  $("gapLongLowerRatio").value = 3;
  $("gapHighLookback").value = 20;
  $("gapUpperShadowSell").value = 0.08;
  $("gapVolumeSellRatio").value = 1.8;
}

function collectBacktestPayload(useAll = false) {
  const strategyName = $("strategyName").value;
  if (strategyName === champion.strategyName) {
    return {
      strategy_name: strategyName,
      initial_cash: Number($("initialCash").value),
      start_date: $("startDate").value,
      end_date: $("endDate").value,
      params: champion.readParams(),
    };
  }
  let params;
  if (strategyName === "momentum") {
    params = { lookback: Number($("lookback").value), top_k: Number($("topK").value) };
  } else if (strategyName === "divergence_tactic") {
    params = collectDivergence2Params();
  } else if (strategyName === "divergence_flow") {
    params = collectFlowParams();
  } else if (strategyName === "gap_t_tactic") {
    params = collectGapTParams();
  } else {
    params = {
      short_window: Number($("shortWindow").value),
      long_window: Number($("longWindow").value),
      position_ratio: 1,
    };
  }
  return {
    strategy_name: strategyName,
    universe: useAll ? $("marketUniverse").value : "selected",
    symbols: useAll ? [] : state.selected.map((item) => item.symbol),
    start_date: $("startDate").value,
    end_date: $("endDate").value,
    initial_cash: Number($("initialCash").value),
    commission_rate: Number($("commissionRate").value),
    slippage_rate: Number($("slippageRate").value),
    stamp_tax_rate: Number($("stampTaxRate").value),
    min_rows: 30,
    params,
  };
}

function collectDivergence2Params() {
  const preset = DIVERGENCE_PRESETS[$("divergencePreset").value] || DIVERGENCE_PRESETS.stable;
  return {
    ...preset.params,
    max_positions: Number($("maxPositions").value),
    hold_days: Number($("holdDays").value),
    stop_loss: Number($("stopLoss").value),
    entry_min_open_gap_pct_chg: Number($("entryMinOpenGapPctChg").value),
    entry_max_open_gap_pct_chg: Number($("entryMaxOpenGapPctChg").value),
    entry_min_high_from_open_pct_chg: Number($("entryMinHighFromOpenPctChg").value),
    day2_max_volume_ratio: Number($("day2MaxVolumeRatio").value),
    day2_min_close_position: Number($("day2MinClosePosition").value),
    day2_max_upper_shadow: Number($("day2MaxUpperShadow").value),
    day2_min_close_vs_day1_close: Number($("day2MinCloseVsDay1Close").value),
  };
}

function collectFlowParams() {
  return {
    max_positions: Number($("maxPositions").value),
    hold_days: Number($("holdDays").value),
    stop_loss: Number($("stopLoss").value),
    min_price: 3,
    max_price: 500,
    day2_high_limit_pct_chg: Number($("flowDay2HighLimit").value),
    day2_low_limit_pct_chg: Number($("flowDay2LowLimit").value),
    day2_volume_limit_ratio: Number($("flowDay2VolumeRatio").value),
    pre_sideways_days: Number($("flowSidewaysDays").value),
    pullback_ma_window: Number($("flowPullbackMa").value),
    pullback_near_pct_chg: Number($("flowPullbackNear").value),
    max_wait_days: Number($("flowMaxWaitDays").value),
  };
}

function collectGapTParams() {
  return {
    max_positions: Number($("maxPositions").value),
    hold_days: Number($("holdDays").value),
    stop_loss: Number($("stopLoss").value),
    min_price: 3,
    max_price: 500,
    support_window: Number($("gapSupportWindow").value),
    support_near_pct_chg: Number($("gapSupportNear").value),
    support_confirm_pct_chg: Number($("gapSupportConfirm").value),
    long_lower_shadow_ratio: Number($("gapLongLowerRatio").value),
    high_position_lookback: Number($("gapHighLookback").value),
    upper_shadow_sell: Number($("gapUpperShadowSell").value),
    volume_sell_ratio: Number($("gapVolumeSellRatio").value),
  };
}

function collectDivergenceParams() {
  return collectDivergence2Params();
}

async function runBacktest(forceAll = false) {
  if ($("strategyName").value === champion.strategyName) {
    const error = champion.validateParams();
    if (error) {
      $("runStatus").textContent = "";
      showError("run", error);
      openDrawer("paramsDrawer");
      return;
    }
    return runChampionRequest(collectBacktestPayload(), true);
  }
  const useAll = forceAll || $("allLocalStocks").checked;
  if (!useAll && !state.selected.length) {
    $("runStatus").textContent = "请先选择股票。";
    showError("run", "请先在研究页选择股票，或在高级风控中选择全部本地股票。");
    return;
  }
  const universeLabel = MARKET_UNIVERSE_LABELS[$("marketUniverse").value] || "全部本地股票";
  return submitBacktest(collectBacktestPayload(useAll), {
    status: useAll ? `${universeLabel}回算中，数据多时需要等一会...` : "回测中...",
    currentPayload: () => collectBacktestPayload(useAll),
  });
}

function runChampionRequest(request, fromDrawer = false) {
  return submitBacktest(request, {
    status: "冠军组合回放中…",
    currentPayload: fromDrawer ? () => collectBacktestPayload() : null,
    errorPanel: fromDrawer ? "run" : "workspace",
  });
}

async function submitBacktest(submittedPayload, { status, currentPayload, errorPanel = "run" }) {
  if ($("runBtn").disabled) return;
  $("runStatus").textContent = status;
  showError(errorPanel, "");
  $("runBtn").disabled = true;
  $("runBtn").textContent = "回测运行中…";
  $("runAllBtn").disabled = true;
  $("scanBtn").disabled = true;
  try {
    const result = await api("/api/backtests", {
      method: "POST",
      body: JSON.stringify(submittedPayload),
    });
    state.result = result;
    renderResult(result);
    $("runStatus").textContent = "回测完成";
    if (currentPayload) {
      backtestDirty = JSON.stringify(submittedPayload) !== JSON.stringify(currentPayload());
      $("configDirty").hidden = !backtestDirty;
    }
    while (drawerStack.length) closeDrawer();
    location.hash = "result";
  } catch (error) {
    $("runStatus").textContent = "";
    showError(errorPanel, error.message);
    if (errorPanel === "run") openDrawer("paramsDrawer");
  } finally {
    $("runBtn").disabled = false;
    $("runBtn").textContent = backtestDirty ? "用新参数运行" : "运行回测";
    $("runAllBtn").disabled = false;
    $("scanBtn").disabled = $("scanBtn").textContent === "扫描中…";
  }
}

async function scanSignals() {
  if ($("strategyName").value === champion.strategyName) return;
  const scope = $("scanScope").value;
  const useAll = scope === 'all';
  const symbols = state.selected.map(item => item.symbol);
  if (!useAll && !symbols.length) {
    $("signalSummary").textContent = '请先选择股票，或切换扫描范围。';
    return;
  }
  const universeLabel = MARKET_UNIVERSE_LABELS[$("marketUniverse").value] || "全部本地股票";
  $("signalSummary").textContent = useAll ? `正在扫描${universeLabel}，可能需要一些时间……` : `正在扫描 ${symbols.length} 只股票……`;
  $("runStatus").textContent = $("signalSummary").textContent;
  $("scanBtn").disabled = true;
  $("scanBtn").textContent = "扫描中…";
  try {
    const payload = collectBacktestPayload(useAll);
    if (!useAll) payload.symbols = symbols;
    const data = await api("/api/strategy-signals", {
      method: "POST",
      body: JSON.stringify({ ...payload, limit: 1000 }),
    });
    state.signals = data.signals || [];
    renderSignals(data);
    $("runStatus").textContent = `扫描完成，找到 ${state.signals.length} 条`;
  } catch (error) {
    $("runStatus").textContent = error.message;
    showError("run", error.message);
    openDrawer("paramsDrawer");
  } finally {
    $("scanBtn").disabled = $("runBtn").disabled;
    $("scanBtn").textContent = "查找符合策略股票";
  }
}

function renderSignals(data) {
  paintSignals(data);
}

async function refreshWatchlist() {
  if (state.watchLoading) return;
  state.watchLoading = true;
  $("watchRefresh").disabled = true;
  $("watchMeta").textContent = "刷新中";
  if (!state.watchlist.length) $("watchSummary").textContent = "正在获取实时信号…";
  try {
    const data = await api("/api/realtime/signal-engine", {
      method: "POST",
      body: JSON.stringify({ params: collectDivergenceParams(), limit: 500, universe: $("marketUniverse").value }),
    });
    state.watchlist = data.items || [];
    renderWatchlist(data);
  } catch (error) {
    $("watchMeta").textContent = "刷新失败";
    showError("watch", error.message);
    if (!state.watchlist.length) emptyRow($("watchRows"),8,"加载失败，可点击上方重试。 ");
  } finally {
    $("watchRefresh").disabled = false;
    state.watchLoading = false;
  }
}

function toggleWatchAutoRefresh() {
  if (state.watchTimer) {
    clearInterval(state.watchTimer);
    state.watchTimer = null;
  }
  if (!$("watchAutoRefresh").checked) return;
  refreshWatchlist();
  const intervalMs = Math.max(1, Number($("watchInterval").value || 1)) * 1000;
  state.watchTimer = setInterval(refreshWatchlist, intervalMs);
}

function renderWatchlist(data) {
  paintWatchlist(data);
}

async function refreshPositions(options = {}) {
  if (state.positionLoading) return;
  state.positionLoading = true;
  const silent = Boolean(options.silent);
  if (!silent) {
    $("positionRefresh").disabled = true;
    $("positionMeta").textContent = "刷新中";
  }
  try {
    const data = await api("/api/positions");
    state.positions = data.positions || [];
    state.closedPositions = data.closed_positions || [];
    renderPositions(data, !silent);
  } catch (error) {
    if (!silent) $("positionMeta").textContent = "刷新失败";
    showError("position", error.message);
  } finally {
    state.positionLoading = false;
    if (!silent) $("positionRefresh").disabled = false;
  }
}

async function addPosition() {
  if (!validatePositionForm()) return;
  const payload = {
    symbol: $("positionSymbol").value.trim(),
    name: $("positionName").value.trim(),
    entry_price: $("positionEntryPrice").value,
    quantity: $("positionQuantity").value,
    amount: $("positionAmount").value,
    source: "manual",
  };
  $("positionAdd").disabled = true;
  try {
    const data = await api("/api/positions", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    $("positionSymbol").value = "";
    $("positionName").value = "";
    $("positionEntryPrice").value = "";
    $("positionQuantity").value = "";
    $("positionAmount").value = "";
    showError("positionForm", "");
    state.positions = data.positions || [];
    state.closedPositions = data.closed_positions || [];
    renderPositions(data);
  } catch (error) {
    showError("positionForm", error.message);
  } finally {
    $("positionAdd").disabled = false;
  }
}

async function closePosition(symbol) {
  if (!window.confirm(`确认清仓 ${symbol}？将优先使用实时现价作为清仓价。`)) return;
  try {
    const data = await api("/api/positions/close", {
      method: "POST",
      body: JSON.stringify({ symbol }),
    });
    state.positions = data.positions || [];
    state.closedPositions = data.closed_positions || [];
    renderPositions(data);
  } catch (error) {
    showError("position", error.message);
  }
}

function renderPositions(data, animate = false) {
  paintPositions(data, animate);
}

function formatQuantity(value) {
  const number = Number(value || 0);
  if (!number) return "";
  return Number.isInteger(number) ? String(number) : number.toFixed(2);
}

function renderResult(result) {
  $("backtestId").textContent = `#${result.id}`;
  const config = result.config || {};
  const name = result.strategy_name ?? config.strategy_name;
  const strategy = state.strategies.find((item) => item.name === name);
  const isChampion = name === champion.strategyName;
  const dates = `${config.start_date} 至 ${config.end_date}`;
  if (isChampion) {
    const firstSession = result.first_trade_session ? `（${result.first_trade_session}）` : "";
    $("resultSubtitle").textContent = [
      strategy?.label || "三等分冠军组合", result.source_label,
      `起点 ${config.phase_offset}${firstSession}`, `${config.cost_multiplier}× 成本`, dates,
    ].filter(Boolean).join(" · ");
  } else {
    const count = config.symbols?.length ?? 0;
    const universe = config.universe === "selected"
      ? `${count} 只股票`
      : `${config.universe_label || MARKET_UNIVERSE_LABELS[config.universe] || "全部本地股票"}（${config.universe_symbol_count || count} 只）`;
    const executionMode = config.execution_mode === "minute" ? "分钟级回算" : "日线回算";
    $("resultSubtitle").textContent = `${strategy?.label || name} · ${executionMode} · ${universe} · ${dates}`;
  }
  renderMetrics(result.metrics, isChampion);
  renderTrades(result.trades, !isChampion || result.trades_complete !== false);
  renderEquity(result.equity_curve);
  renderDrawdown(result.equity_curve);
  renderMonthly(result.monthly_returns);
  champion.renderResultExtras(result);
}

function renderMetrics(metrics, isChampion) {
  paintMetrics(metrics, isChampion);
}

function renderTrades(trades, tradesComplete = true) {
  const emptyText = tradesComplete ? "暂无交易。" : "离线快照模式仅包含成交笔数汇总，完整逐笔成交需本地实时引擎回放。";
  $("tradeRows").innerHTML =
    trades
      .slice()
      .reverse()
      .map((trade) => {
        const pnl = trade.pnl;
        return `
          <tr>
            <td>${trade.trade_date}</td>
            <td>${trade.symbol}</td>
            <td>${trade.name || ""}</td>
            <td>${trade.side === "buy" ? "买入" : "卖出"}</td>
            <td>${formatQuantity(trade.quantity)}</td>
            <td>${Number(trade.price).toFixed(3)}</td>
            <td>${trade.reason || ""}</td>
            <td class="${direction(pnl)}">${trade.side === "sell" ? formatSigned(pnl, false) : ""}</td>
            <td class="${direction(trade.price_return)}">${trade.side === "sell" ? formatSigned(trade.price_return == null ? null : trade.price_return * 100) : ""}</td>
            <td class="${direction(pnl)}">${trade.side === "sell" ? formatSigned(trade.pnl_pct == null ? null : trade.pnl_pct * 100) : ""}</td>
          </tr>
        `;
      })
      .join("") || `<tr><td colspan="10">${emptyText}</td></tr>`;
}

function renderEquity(rows) {
  const chart = ensureChart("equityChart");
  if (!chart) return;
  setChart("equityChart", {
    title: { text: "资金曲线", left: 16, top: 12, textStyle: { fontSize: 15 } },
    tooltip: { trigger: "axis" },
    grid: { left: 58, right: 22, top: 54, bottom: 40 },
    xAxis: { type: "category", data: rows.map((row) => row.trade_date), boundaryGap: false },
    yAxis: { type: "value", scale: true },
    series: [
      {
        type: "line",
        name: "净值",
        data: rows.map((row) => row.net_value),
        smooth: false,
        showSymbol: false,
        lineStyle: { color: tok("--ac"), width: 3 },
        areaStyle: { color: new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:"rgba(47,199,222,.22)"},{offset:1,color:"rgba(47,199,222,0)"}]) },
        markLine: { silent: true, symbol:"none", data:[{yAxis:1}], label:{show:false}, lineStyle:{color:tok("--flat"),type:"dashed",opacity:.6,width:1} },
      },
    ],
  });
}

function renderDrawdown(rows) {
  const chart = ensureChart("drawdownChart");
  if (!chart) return;
  setChart("drawdownChart", {
    title: { text: "回撤", left: 16, top: 12, textStyle: { fontSize: 15 } },
    tooltip: { trigger: "axis", valueFormatter: formatPercent },
    grid: { left: 58, right: 22, top: 54, bottom: 40 },
    xAxis: { type: "category", data: rows.map((row) => row.trade_date), boundaryGap: false },
    yAxis: { type: "value", axisLabel: { formatter: (value) => `${Math.round(value * 100)}%` } },
    series: [
      {
        type: "line",
        name: "回撤",
        data: rows.map((row) => row.drawdown),
        smooth: false,
        showSymbol: false,
        lineStyle: { color: tok("--risk"), width: 2 },
        areaStyle: { color: new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:"rgba(232,181,74,.02)"},{offset:1,color:"rgba(232,181,74,.30)"}]) },
      },
    ],
  });
}

function renderMonthly(rows) {
  const chart = ensureChart("monthlyChart");
  if (!chart) return;
  setChart("monthlyChart", {
    tooltip: { trigger: "axis", valueFormatter: formatPercent },
    grid: { left: 48, right: 16, top: 18, bottom: 32 },
    xAxis: { type: "category", data: rows.map((row) => row.month) },
    yAxis: { type: "value", axisLabel: { formatter: (value) => `${Math.round(value * 100)}%` } },
    series: [
      {
        type: "bar",
        data: rows.map((row) => row.return),
        barWidth: "60%",
        itemStyle: { borderRadius: [2,2,0,0], color: (params) => (params.value >= 0 ? tok("--up") : tok("--dn")) },
      },
    ],
  });
}

const klineCache = new Map();
let klineRequest = 0;
let klineIdentity = "";
function updateKlineDateControls() {
  const minute = $("klinePeriod").value === "minute";
  $("klineStartLabel").hidden = minute;
  $("klineEndLabel").hidden = minute;
  $("klineMinuteLabel").hidden = !minute;
  $("klineDateHint").textContent = minute && state.latestMinuteDate
    ? `图表日期独立于策略扫描；分时文件最新至 ${state.latestMinuteDate}，日期和股票可能存在缺失`
    : "图表日期独立于策略扫描";
}

async function renderSelectedKline(force = false) {
  if ($("kline").hidden) return;
  force = force === true;
  const symbol = $("klineSymbol").value || state.selected[0]?.symbol;
  if (!symbol) return;
  const period = $("klinePeriod").value || "minute";
  const endpoint = period === "minute" ? "minute" : "daily";
  const startDate = period === "minute" ? $("klineMinuteDate").value : $("klineStartDate").value;
  const endDate = period === "minute" ? startDate : $("klineEndDate").value;
  if (!startDate || !endDate || startDate > endDate) {
    ++klineRequest;
    $("klineSubtitle").textContent = "请选择有效日期，开始日期不能晚于结束日期。";
    renderKline([], period, true);
    return;
  }
  const key = `${symbol}-${period}-${startDate}-${endDate}`;
  const requestId = ++klineRequest;
  const replace = key !== klineIdentity;
  if (replace) $("klineSubtitle").textContent = `${symbol} · 行情加载中…`;
  try {
    let entry = klineCache.get(key);
    if (!entry || (!entry.pending && (force || (period === "minute" && startDate === formatDateInput(new Date()) && Date.now() - entry.time > 5000)))) {
      entry = { time: Date.now(), pending: true };
      entry.promise = api(`/api/market-data/${endpoint}?symbol=${encodeURIComponent(symbol)}&start_date=${startDate}&end_date=${endDate}`).finally(() => { entry.pending = false; });
      klineCache.set(key, entry);
    }
    const data = await entry.promise;
    if (requestId !== klineRequest) return;
    klineIdentity = key;
    updatedAt.kline = Date.now();
    showError("kline", "");
    const rows = data.data || [];
    if (!rows.length) {
      $("klineSubtitle").textContent = `${symbol} 在当前日期范围内没有本地${period === "minute" ? "分时" : "日线"}行情`;
      renderKline([], period, true);
      return;
    }
    const first = period === "minute" ? rows[0].trade_time : rows[0].trade_date;
    const last = period === "minute" ? rows[rows.length - 1].trade_time : rows[rows.length - 1].trade_date;
    const latest = rows[rows.length - 1];
    $("klineSubtitle").textContent = `${symbol} · ${period === "minute" ? "分时" : "日线"} · ${first} 至 ${last} · 涨跌幅 ${formatSigned(latest.pct_chg)}`;
    renderKline(rows, period, replace);
  } catch (error) {
    if (requestId !== klineRequest) return;
    klineCache.delete(key);
    showError("kline", error.message);
  }
}

function renderKline(rows, period = "daily", replace = false) {
  if (!window.echarts) {
    $("klineChart").innerHTML = `<div class="chart-empty">图表库没有加载成功，请刷新页面。</div>`;
    return;
  }
  const chart = ensureChart("klineChart");
  if (!chart) return;
  if (!rows.length) {
    chart.clear();
    setChart("klineChart", {
      title: { text: "暂无行情数据", left: "center", top: "center", textStyle: { color: tok("--t3b"), fontSize: 16 } },
    });
    return;
  }
  const labels = rows.map((row) => (period === "minute" ? row.trade_time.slice(5, 16) : row.trade_date));
  const volumeLabel = (value) => {
    const amount = Number(value);
    if (Math.abs(amount) >= 100000000) return `${(amount / 100000000).toFixed(1)}亿`;
    if (Math.abs(amount) >= 10000) return `${(amount / 10000).toFixed(0)}万`;
    return String(amount);
  };
  setChart("klineChart", {
    title: { show: false },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "cross" },
      formatter: (params) => {
        const row = rows[params[0]?.dataIndex ?? 0];
        if (!row) return "";
        return [
          `<b>${escapeHtml(period === "minute" ? row.trade_time : row.trade_date)}</b> 涨跌幅 ${formatSigned(row.pct_chg)}`,
          `开：${Number(row.open).toFixed(2)} 高：${Number(row.high).toFixed(2)}`,
          `低：${Number(row.low).toFixed(2)} 收：${Number(row.close).toFixed(2)}`,
          `成交量：${Number(row.volume || 0).toLocaleString("zh-CN")}`,
        ].join("<br/>");
      },
    },
    grid: [
      { left: 56, right: 24, top: 28, height: "62%" },
      { left: 56, right: 24, top: "76%", height: "12%" },
    ],
    xAxis: [
      { type: "category", data: labels, boundaryGap: false },
      { type: "category", data: labels, gridIndex: 1, boundaryGap: false, axisLabel: { show: false } },
    ],
    yAxis: [{ scale: true }, { gridIndex: 1, axisLabel: { formatter: volumeLabel } }],
    dataZoom: [{ type: "inside", xAxisIndex: [0, 1] }, { type: "slider", xAxisIndex: [0, 1], bottom: 0, height: 18 }],
    series: [
      {
        name: period === "minute" ? "分时" : "K线",
        type: "candlestick",
        data: rows.map((row) => [row.open, row.close, row.low, row.high]),
        itemStyle: { color: "transparent", color0: tok("--dn"), borderColor: tok("--up"), borderColor0: tok("--dn"), borderWidth: 1 },
      },
      {
        name: "成交量",
        type: "bar",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: rows.map((row) => row.volume),
        itemStyle: { opacity: .55, color: (p) => rows[p.dataIndex].pct_chg == null ? tok("--flat") : Number(rows[p.dataIndex].pct_chg) >= 0 ? tok("--up") : tok("--dn") },
      },
    ],
  }, replace);
}

window.addEventListener("resize", () => {
  ["equityChart", "drawdownChart", "monthlyChart", "klineChart"].forEach((id) => {
    const instance = echarts.getInstanceByDom($(id));
    if (instance) instance.resize();
  });
});

init();
