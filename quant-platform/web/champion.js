const champion = (() => {
  const strategyName = 'three_asset_champion';
  const baseline = 'three_asset_baseline';
  const stockOnly = 'pure_stock_champion';
  const labels = {
    [strategyName]: '三等分冠军',
    [baseline]: '原默认三等分',
    [stockOnly]: '新版纯 A 股',
  };
  const weightInputs = {
    stock_weight: 'championStockWeight',
    gold_weight: 'championGoldWeight',
    nasdaq_weight: 'championNasdaqWeight',
    cash_reserve: 'championCashWeight',
  };
  let snapshot;
  let cost = 1;
  const pendingCharts = new Map();
  const observedCharts = new Set();
  const observer = new ResizeObserver((entries) => {
    for (const { target } of entries) {
      if (!target.clientWidth || !target.clientHeight || !window.echarts) continue;
      echarts.getInstanceByDom(target)?.resize();
      paintPendingChart(target.id);
    }
  });

  const feeKey = () => cost.toFixed(1);
  const feeLabel = () => `${cost}× ${cost === 1 ? '真实成本' : '双倍压力'}`;
  const comparison = () => $('championComparison').value;
  const loss = (value) => value == null ? null : -Math.abs(value);
  const percent = (value, digits = 2) => formatSigned(value == null ? null : value * 100, true, digits);
  const signed = (value) => `<span class="mono ${direction(value)}">${percent(value)}</span>`;

  function defaultRequest(costMultiplier = 1) {
    return {
      strategy_name: strategyName, initial_cash: 100000, start_date: '2018-01-01', end_date: '2025-12-31',
      params: { allocation_mode: 'equal_95', cost_multiplier: costMultiplier, phase_offset: 0, rebalance_band: 0.02 },
    };
  }

  async function load({ onReport, onParams }) {
    $('championAllocationMode').addEventListener('change', syncWeights);
    for (const id of Object.values(weightInputs)) $(id).addEventListener('input', syncWeights);
    $('championCosts').addEventListener('click', (event) => {
      const button = event.target.closest('[data-champion-cost]');
      if (!button) return;
      cost = Number(button.dataset.championCost);
      renderOverview();
    });
    $('championComparison').addEventListener('change', renderOverview);
    $('championExport').addEventListener('click', exportSnapshot);
    $('championOpenParams').addEventListener('click', () => onParams(cost));
    $('championOpenReport').addEventListener('click', async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      try {
        await onReport(defaultRequest(cost));
      } finally {
        button.disabled = false;
      }
    });

    try {
      const response = await fetch('/api/champion');
      if (response.ok) snapshot = await response.json();
    } catch {
      // The strategy can still run when the optional overview is unavailable.
    }
    const live = snapshot?.live_engine_available;
    $('championReplayMode').textContent = live === true
      ? '实时整手引擎 · 本地行情与冻结预测回放，初始资金为 10 万元。'
      : live === false
        ? '离线快照模式 · 仅支持 10 万元、95% 三等分、±2 个百分点、1×/2×、起点 0。'
        : '回放模式 · 等待服务提供引擎状态。';
    if (!snapshot?.summary?.[feeKey()]?.[strategyName]) return;

    const audit = snapshot.disclosure;
    if (audit?.verified === true) {
      $('championAudit').textContent = `已通过审计：${audit.audit_violations} 违规 · ${audit.accounts} 截断账户 ${audit.maximum_absolute_error.toFixed(1)} 误差`;
      $('championAudit').hidden = false;
    }
    $('championOverview').hidden = false;
    renderOverview();
  }

  function renderParams(active) {
    document.querySelectorAll('.champion-param').forEach((node) => node.classList.toggle('hidden', !active));
    syncWeights();
  }

  function syncWeights() {
    const custom = !$('championAllocationField').classList.contains('hidden') && $('championAllocationMode').value === 'custom';
    const inputs = Object.values(weightInputs).map($);
    const total = inputs.reduce((sum, input) => sum + Number(input.value), 0);
    const valid = inputs.every((input) => input.value !== '' && input.validity.valid)
      && Number($('championCashWeight').value) < 100 && Math.abs(total - 100) < 1e-8;
    for (const input of inputs) {
      input.disabled = !custom;
      input.closest('label').classList.toggle('hidden', !custom);
      input.setAttribute('aria-invalid', String(custom && !valid));
    }
    const totalNote = $('championWeightTotal');
    totalNote.classList.toggle('hidden', !custom);
    totalNote.classList.toggle('champion-warning', custom && !valid);
    totalNote.textContent = `合计 ${total.toFixed(2)}% · ${valid ? '已达 100%' : '请填齐权重，使合计为 100%，且现金低于 100%'}`;
    return valid;
  }

  function validateParams() {
    if ($('championAllocationMode').value === 'custom' && !syncWeights()) {
      return '自定义权重须合计为 100%，每项须在 0% 至 100% 之间，且现金低于 100%。';
    }
    if (!$('championRebalanceBand').validity.valid) return '再平衡偏离阈值须在 0% 至 50% 之间。';
    if (!$('championPhaseOffset').validity.valid) return '入场起点偏移须为 0 到 19 的整数。';
    return '';
  }

  function readParams() {
    const allocationMode = $('championAllocationMode').value;
    const params = {
      allocation_mode: allocationMode,
      rebalance_band: Number($('championRebalanceBand').value) / 100,
      cost_multiplier: Number($('championCostMultiplier').value),
      phase_offset: Number($('championPhaseOffset').value),
    };
    if (allocationMode === 'custom') {
      for (const [key, id] of Object.entries(weightInputs)) params[key] = Number($(id).value) / 100;
    }
    return params;
  }

  function renderOverview() {
    if (!snapshot) return;
    const key = feeKey();
    const { full, development, continuation } = snapshot.summary[key][strategyName];
    const selected = comparison();
    const dates = snapshot.curves.dates;
    for (const button of $('championCosts').querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.championCost) === cost));
    }
    $('championKpis').innerHTML = [
      ['8 年年化（20 起点中位数）', signed(full.median_cagr),
        `均值 ${signed(full.mean_cagr)} · 范围 ${signed(full.min_cagr)} 至 ${signed(full.max_cagr)}`],
      ['20 起点最差最大回撤', signed(loss(full.worst_drawdown)),
        `${full.phases_le_15_mdd} / ${full.phases} 起点 ≤ 15% 达标`],
      ['近三年年化（2023–2025）', signed(continuation.median_cagr),
        `前五年（2018–2022）${signed(development.median_cagr)}`],
      ['中位夏普比率', full.median_sharpe.toFixed(2),
        `${feeLabel()} · 截止 ${escapeHtml(snapshot.data_cutoff)}`],
    ].map(([label, value, note]) =>
      `<div class="metric"><span>${label}</span><strong>${value}</strong><small>${note}</small></div>`,
    ).join('');

    const caption = `起点 0（${dates[0]} 至 ${dates.at(-1)}）· ${feeLabel()} · 审计快照`;
    $('championEquityCaption').textContent = caption;
    $('championDrawdownCaption').textContent = caption;
    $('championComparisonLegend').textContent = labels[selected] || '';
    $('championComparisonLegend').hidden = !selected;
    const curves = snapshot.curves[key];
    const auditOptions = { tooltip: { trigger: 'axis', confine: true }, grid: { left: 56, right: 32, top: 16, bottom: 34 } };
    for (const [id, field] of [['championEquityChart', 'nav'], ['championDrawdownChart', 'drawdown']]) {
      const drawdown = field === 'drawdown';
      queueChart(id, {
        ...auditOptions,
        tooltip: drawdown ? { ...auditOptions.tooltip, formatter: (points) => signedTooltip(points) } : auditOptions.tooltip,
        xAxis: { type: 'category', data: dates, boundaryGap: false,
          axisLabel: { hideOverlap: true, formatter: (value) => value.slice(0, 7) } },
        yAxis: { type: 'value', scale: !drawdown, max: drawdown ? 0 : undefined,
          axisLabel: drawdown ? { formatter: (value) => percent(value, 0) } : {} },
        series: [
          line('champion', labels[strategyName], curves[strategyName][field], drawdown ? '--dn' : '--ac'),
          line('comparison', labels[selected] || '', curves[selected]?.[field] || [], '--flat', true),
        ],
      });
    }
    $('championYearlyTable').dataset.comparison = selected || 'none';
    $('championYearlyRows').innerHTML = yearlyRows().map((row) => `
      <tr><th scope="row">${escapeHtml(row.year)}</th>
        <td>${signed(row.annual_return)}</td><td>${signed(row.max_drawdown)}</td>
        <td class="champion-baseline">${signed(row.baseline_return)}</td>
        <td class="champion-stock">${signed(row.stock_return)}</td>
        <td class="champion-baseline">${signed(row.excess_vs_baseline)}</td></tr>
    `).join('');
  }

  function yearlyRows() {
    const yearly = snapshot.yearly[feeKey()];
    const baselineByYear = new Map(yearly[baseline].map((row) => [row.year, row.annual_return]));
    const stockByYear = new Map(yearly[stockOnly].map((row) => [row.year, row.annual_return]));
    return yearly[strategyName].map((row) => ({
      year: row.year, annual_return: row.annual_return, max_drawdown: loss(row.max_drawdown),
      ...(comparison() && {
        baseline_return: baselineByYear.get(row.year), stock_return: stockByYear.get(row.year),
        excess_vs_baseline: row.annual_return - baselineByYear.get(row.year),
      }),
    }));
  }

  function line(id, name, data, token, dashed = false) {
    return {
      id, name, data, type: 'line', showSymbol: false, itemStyle: { color: tok(token) },
      lineStyle: { type: dashed ? 'dashed' : 'solid', width: dashed ? 1.5 : 2 },
    };
  }

  function signedTooltip(points, date) {
    return [
      `<span class="mono">${escapeHtml(date || points[0]?.axisValueLabel)}</span>`,
      ...points.map((point) => `${point.marker} ${escapeHtml(point.seriesName)} ${signed(point.value)}`),
    ].join('<br>');
  }

  function queueChart(id, options) {
    pendingCharts.set(id, options);
    if (!observedCharts.has(id)) {
      observedCharts.add(id);
      observer.observe($(id));
    }
    paintPendingChart(id);
  }

  function paintPendingChart(id) {
    if (!pendingCharts.has(id) || !ensureChart(id)) return;
    setChart(id, pendingCharts.get(id));
    pendingCharts.delete(id);
  }

  function exportSnapshot() {
    const key = feeKey();
    const selected = comparison();
    const names = [strategyName, selected].filter(Boolean);
    const report = {
      schema_version: snapshot.schema_version,
      data_cutoff: snapshot.data_cutoff,
      source_round: snapshot.source_round,
      source_arm: snapshot.source_arm,
      source_hashes: snapshot.source_hashes,
      disclosure: snapshot.disclosure,
      params: { ...snapshot.default_params, cost_multiplier: cost },
      cost_multiplier: cost,
      comparison: selected || null,
      summary: snapshot.summary[key][strategyName],
      yearly_returns: yearlyRows(),
      curves: {
        dates: snapshot.curves.dates,
        ...Object.fromEntries(names.map((name) => {
          const { nav, drawdown } = snapshot.curves[key][name];
          return [name, { nav, drawdown }];
        })),
      },
      phase_summary: snapshot.phases[key][strategyName],
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `冠军快照-${cost}x-${selected || 'champion'}-${snapshot.data_cutoff}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function renderResultExtras(result) {
    const isChampion = (result.strategy_name ?? result.config?.strategy_name) === strategyName;
    $('championResultExtras').hidden = !isChampion;
    $('championResultAudit').hidden = !isChampion || result.is_verified_default !== true;
    if (!isChampion) return;

    $('championResultYearlyRows').innerHTML = (result.yearly_returns || []).map((row) => `
      <tr><th scope="row">${escapeHtml(row.year)}</th>
        <td>${signed(row.annual_return)}</td><td>${signed(loss(row.max_drawdown))}</td></tr>
    `).join('');
    const phases = result.phase_summary;
    $('championPhasePanel').hidden = !phases?.length;
    if (!phases?.length) {
      pendingCharts.delete('championPhaseChart');
      return;
    }
    $('championPhaseCaption').textContent = `${result.config.cost_multiplier}× · 历史快照 · 15% 回撤警示线`;
    const bars = (name, data) => ({
      name, data, type: 'bar', barMaxWidth: 14,
      itemStyle: { color: ({ value }) => tok(value > 0 ? '--up' : value < 0 ? '--dn' : '--flat') },
    });
    queueChart('championPhaseChart', {
      tooltip: { trigger: 'axis', confine: true, formatter: (points) => {
        const phase = phases[points[0]?.dataIndex];
        return phase ? signedTooltip(points, `起点 ${phase.phase} · ${phase.first_trade_session}`) : '';
      } },
      grid: { left: 56, right: 16, top: 14, bottom: 34 },
      xAxis: { type: 'category', data: phases.map((phase) => phase.phase),
        axisLabel: { hideOverlap: true }, axisLine: { onZero: false, lineStyle: { color: tok('--line') } } },
      yAxis: { type: 'value', min: ({ min }) => Math.min(min, -0.17),
        axisLabel: { formatter: (value) => percent(value, 0) } },
      series: [
        bars('年化收益', phases.map((phase) => phase.cagr)),
        {
          ...bars('最大回撤', phases.map((phase) => loss(phase.drawdown))),
          markLine: { silent: true, symbol: 'none', data: [{ yAxis: -0.15 }],
            label: { show: false }, lineStyle: { color: tok('--risk'), type: 'dashed' } },
        },
      ],
    });
  }

  return { strategyName, defaultRequest, load, renderParams, readParams, validateParams, renderResultExtras };
})();
