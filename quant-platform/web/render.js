const drawerStack = [];
const updatedAt = {};
let detailItem = null;
let backtestDirty = false;
const viewMeta = {
  overview: ['01 — OVERVIEW', '市场总览', '汇集实时信号与持仓变化，关注下一步行动。'],
  lab: ['02 — RESEARCH', '策略研究', '从股票池出发，检验每一个策略假设。'],
  watch: ['03 — LIVE MONITOR', '实时盯盘', '聚焦触发条件，及时查看信号与行动依据。'],
  portfolio: ['04 — PORTFOLIO', '持仓管理', '追踪持仓变化、资金占用与已实现收益。'],
  result: ['05 — REPORT', '回测报告', '从净值、风险与成交明细审视策略表现。'],
};
const statusNames = { candidate: '候选', triggered: '盘中突破', tail_ready: '尾盘可买', invalid: '已失效' };
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' }[c]));
}
function formatSigned(value, percent = true, digits = 2) {
  if (value === null || value === undefined || value === '' || !Number.isFinite(Number(value))) return '—';
  const n = Number(value);
  return `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(digits)}${percent ? '%' : ''}`;
}
function direction(value) { return value == null ? 'flat' : Number(value) > 0 ? 'gain' : Number(value) < 0 ? 'loss' : 'flat'; }
function signedMarkup(value, multiplier = 1) {
  const n = value == null ? null : Number(value) * multiplier;
  const path = n < 0 ? 'M0 0h7L3.5 7z' : 'M0 7h7L3.5 0z';
  return `<span class="signed ${direction(n)}"><svg width="7" height="7" viewBox="0 0 7 7" aria-hidden="true" style="visibility:${!n ? 'hidden' : 'visible'}"><path d="${path}" fill="currentColor"/></svg><span class="number">${formatSigned(n)}</span></span>`;
}
function badge(item) {
  const status = Object.hasOwn(statusNames, item.status) ? item.status : 'candidate';
  return `<span class="status-badge status-${status}">${statusNames[status]}</span>`;
}
function identity(item) { return `<span class="stock-identity">${escapeHtml(item.name || item.symbol)}<small>${escapeHtml(item.symbol)}</small></span>`; }
function price(value) { return value == null || value === '' ? '—' : Number(value).toFixed(2); }
function probability(value) {
  return `<span class="probability ${Number(value) >= .55 ? 'high' : ''}">${Number(value) >= .55 ? '<i class="probability-ring" aria-hidden="true"></i>' : ''}${value == null ? '—' : `${(Number(value) * 100).toFixed(1)}%`}</span>`;
}
function emptyRow(tbody, columns, text) {
  if (!tbody.children.length || !tbody.querySelector('.empty')) tbody.innerHTML = `<tr><td colspan="${columns}"><div class="empty"><span class="empty-icon" aria-hidden="true">◫</span>${escapeHtml(text)}</div></td></tr>`;
}
// Preserve keyed rows, their event focus and scroll position. Only changed cells are patched.
function patchRows(id, items, keyOf, cellsOf, emptyText, columns) {
  const body = $(id);
  if (!items.length) { emptyRow(body, columns, emptyText); return; }
  body.querySelectorAll('tr:not([data-key])').forEach(row => row.remove());
  const previous = new Map([...body.children].map(row => [row.dataset.key, row]));
  const keys = new Set();
  const changedStatuses = items.filter(item => previous.get(keyOf(item))?.dataset.status === 'candidate' && item.status === 'triggered').length;
  items.forEach((item, index) => {
    const key = keyOf(item); keys.add(key);
    let row = previous.get(key);
    const existed = Boolean(row);
    const oldStatus = row?.dataset.status;
    if (!row) { row = document.createElement('tr'); row.dataset.key = key; row.tabIndex = 0; }
    row.dataset.symbol = item.symbol || '';
    row.dataset.status = item.status || '';
    row.setAttribute('aria-label', `${item.name || item.symbol}，查看详情`);
    const cells = cellsOf(item);
    cells.forEach((html, i) => {
      const cell = row.cells[i] || row.insertCell();
      if (cell.dataset.html !== html) {
        const before = Number(cell.dataset.value);
        cell.innerHTML = html; cell.dataset.html = html;
        if (existed && id === 'watchRows' && i === 2) {
          if (!matchMedia('(prefers-reduced-motion:reduce)').matches) {
            cell.getAnimations().forEach(a => a.cancel());
            cell.animate([{ backgroundColor: Number(item.price) >= before ? 'rgba(242,103,92,.08)' : 'rgba(46,190,134,.08)' }, { backgroundColor:'transparent' }], {duration:360});
          }
        }
        if (id === 'watchRows' && i === 2) cell.dataset.value = item.price;
      }
    });
    if (oldStatus === 'candidate' && item.status === 'triggered') row.cells[0].firstElementChild?.classList.add(changedStatuses <= 3 ? 'badge-transition' : 'badge-flash');
    // Avoid moving unchanged nodes: doing so also preserves keyboard focus.
    if (body.children[index] !== row) body.insertBefore(row, body.children[index] || null);
  });
  previous.forEach((row, key) => { if (!keys.has(key)) row.remove(); });
}
function skeletonRows(id, columns) {
  if ($(id).children.length) return;
  $(id).innerHTML = Array.from({ length:6 }, () => `<tr class="skeleton-row">${'<td><span class="skeleton"></span></td>'.repeat(columns)}</tr>`).join('');
}
function paintWatchlist(data) {
  updatedAt.watch = Date.now();
  showError('watch', '');
  $('watchMeta').textContent = data.quote_datetime || '无行情时间';
  const universe = data.universe_label || MARKET_UNIVERSE_LABELS[data.universe] || '全部本地股票';
  $('watchSubtitle').textContent = `${universe} · 最近行情 ${data.quote_datetime || '未知'}`;
  const counts = data.counts || {};
  $('watchSummary').textContent = data.message || `扫描 ${data.scanned_symbols || 0} 只 · 候选 ${counts.candidate || 0} · 盘中突破 ${counts.triggered || 0} · 尾盘可买 ${counts.tail_ready || 0} · 已失效 ${counts.invalid || 0}`;
  patchRows('watchRows', state.watchlist, item => item.symbol, item => [badge(item), identity(item), `<span class="mono">${price(item.price)}</span>`, signedMarkup(item.pct_chg), `<span class="mono" title="${escapeHtml(item.open_required_text || '')}">${price(item.open_min_price)}–${price(item.open_max_price)}</span>`, `<span class="mono">${price(item.status === 'tail_ready' ? item.suggested_buy_price : item.intraday_break_price)}</span>`, probability(item.trade_worth_probability), `<span class="micro-num">${escapeHtml(item.quote_time || '—')}</span>`], '当前没有进入候选链路的股票。可调整参数后刷新盯盘。', 8);
  patchWatchCards();
  renderOverview(data);
}
function patchWatchCards() {
  if (innerWidth >= 1024) return;
  const container = $('watchCards');
  const old = new Map([...container.querySelectorAll('[data-symbol]')].map(n => [n.dataset.symbol, n]));
  if (!state.watchlist.length) { container.innerHTML = '<div class="empty">当前没有进入候选链路的股票。</div>'; return; }
  container.querySelectorAll('.empty').forEach(n => n.remove());
  const kept = new Set();
  state.watchlist.forEach((item, index) => {
    let card = old.get(item.symbol);
    if (!card) { card = document.createElement('button'); card.className = 'watch-card'; card.dataset.symbol = item.symbol; }
    const html = `<div>${identity(item)}<span>${badge(item)}</span></div><div><span class="mono">${price(item.price)}</span>${signedMarkup(item.pct_chg)}${probability(item.trade_worth_probability)}</div>`;
    if (card.dataset.html !== html) { card.innerHTML = html; card.dataset.html = html; }
    if (container.children[index] !== card) container.insertBefore(card, container.children[index] || null);
    kept.add(item.symbol);
  });
  old.forEach((node, key) => { if (!kept.has(key)) node.remove(); });
}
function paintSignals(data) {
  const strategy = state.strategies.find(s => s.name === data.strategy_name);
  const names = new Map(state.localSymbols.map(item => [item.symbol, item.name]));
  state.signals.forEach(item => { if (!item.name) item.name = names.get(item.symbol) || ''; });
  $('signalSummary').textContent = `${strategy?.label || data.strategy_name} · 扫描 ${data.scanned_symbols || 0} 只 · ${data.start_date} 至 ${data.end_date} · 命中 ${state.signals.length} 条`;
  patchRows('signalRows', state.signals, item => `${item.symbol}-${item.signal_date}`, item => [escapeHtml(item.signal_date), escapeHtml(item.symbol), escapeHtml(item.name), signedMarkup(item.day1_pct_chg), signedMarkup(item.day2_pct_chg), price(item.buy_price || item.entry_open), probability(item.trade_worth_probability), `<span title="${escapeHtml(item.reason)}">${escapeHtml(item.reason)}</span>`], '当前日期范围没有符合策略的股票，可调整日期或参数重新扫描。', 8);
}
function metricMarkup(label, value, className = '') { return `<div class="metric ${className}"><span>${escapeHtml(label)}</span><strong>${value}</strong></div>`; }
function animateMetric(node, from, to, formatter) {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || !Number.isFinite(to)) { node.textContent = formatter(to); return; }
  const start = performance.now();
  const step = now => { const t = Math.min(1, (now - start) / 420); node.textContent = formatter(from + (to - from) * (1 - (1 - t) ** 3)); if (t < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function paintPositions(data, animate = false) {
  updatedAt.positions = Date.now(); showError('position', '');
  const t = data.totals || {};
  const pnl = t.total_pnl ?? t.pnl ?? 0;
  const ret = t.total_return ?? pnl / (Number(t.initial_capital || 1000000) || 1000000);
  $('positionMeta').textContent = data.updated_at || '已刷新';
  const cards = [ ['总盈亏', formatSigned(pnl, false), `pnl-primary ${direction(pnl)}`], ['总收益率', formatSigned(ret * 100), direction(ret)], ['当前市值', formatMoney(t.market_value), ''], ['可用资金', formatMoney(t.cash_available), ''] ];
  const html = cards.map(c => metricMarkup(...c)).join('');
  if ($('positionSummary').dataset.html !== html) { $('positionSummary').innerHTML = html; $('positionSummary').dataset.html = html; if (animate) animateMetric($('positionSummary').querySelector('strong'), 0, pnl, v => formatSigned(v, false)); }
  const extra = [['持仓数量',t.count ?? state.positions.length],['总本金',formatMoney(t.initial_capital ?? 1000000)],['买入金额',formatMoney(t.entry_amount)],['浮动收益',formatSigned(t.pnl,false)]].map(c=>metricMarkup(...c)).join('');
  if ($('positionExtraMetrics').dataset.html !== extra) { $('positionExtraMetrics').innerHTML=extra; $('positionExtraMetrics').dataset.html=extra; }
  patchRows('positionRows', state.positions, item => item.symbol, item => [identity(item), `<span class="stacked mono">${price(item.entry_price)}<small>${price(item.current_price)}</small></span>`, `<span class="stacked mono">${formatQuantity(item.quantity)}<small>${formatMoney(item.market_value)}</small></span>`, `<span class="stacked ${direction(item.pnl)}">${formatSigned(item.pnl, false)}<small>${formatSigned(Number(item.pnl_pct || 0) * 100)}</small></span>`, `<span class="stacked">${escapeHtml(item.entry_date)}<small>${escapeHtml(item.source || '—')}</small></span>`, `<button class="mini danger" data-close-symbol="${escapeHtml(item.symbol)}">清仓</button>`], '暂无持仓。可手工登记，或等待盯盘自动登记。', 6);
  const closed = state.closedPositions.slice().reverse();
  patchRows('closedPositionRows', closed, item => `${item.symbol}-${item.entry_date}-${item.exit_date}-${item.entry_price}`, item => [escapeHtml(item.symbol), escapeHtml(item.name), escapeHtml(item.entry_date), price(item.entry_price), escapeHtml(item.exit_date), price(item.exit_price), formatQuantity(item.quantity), formatMoney(item.entry_amount), formatMoney(item.exit_amount), `<span class="${direction(item.realized_pnl)}">${formatSigned(item.realized_pnl, false)}</span>`, signedMarkup(item.realized_return, 100), escapeHtml(item.close_reason)], '暂无清仓记录。完成清仓后会显示在这里。', 12);
  renderOverview();
}
function paintMetrics(metrics, isChampion = false) {
  const drawdown = metrics.max_drawdown;
  const cards = [
    ['累计收益', formatSigned(metrics.cumulative_return == null ? null : metrics.cumulative_return * 100), direction(metrics.cumulative_return)],
    ['年化收益', isChampion && metrics.annual_return != null ? formatSigned(metrics.annual_return * 100) : formatPercent(metrics.annual_return), direction(metrics.annual_return)],
    ['最大回撤', isChampion && drawdown != null ? formatSigned(drawdown * 100) : formatPercent(drawdown), isChampion ? direction(drawdown) : ''],
    ['夏普比率', Number(metrics.sharpe || 0).toFixed(2), ''],
  ];
  $('metrics').innerHTML = cards.map(c => metricMarkup(...c)).join('');
  $('extraMetrics').innerHTML = [['最佳单笔价格涨跌',formatPercent(metrics.best_price_return)],['最佳单笔扣费收益',formatPercent(metrics.best_trade_return)],['平均单笔扣费收益',formatPercent(metrics.avg_trade_return)],['胜率',formatPercent(metrics.win_rate)],['完整持仓次数',metrics.trade_count || 0],['成交笔数',metrics.order_count || 0],['期末资产',formatMoney(metrics.final_value)]].map(c => metricMarkup(...c)).join('');
  $('exportReport').disabled = false;
}
function renderOverview(data) {
  if (data) {
    const counts = data.counts || {};
    const keys = ['candidate', 'triggered', 'tail_ready', 'invalid'];
    const colors = ['--badge-text-candidate', '--ac', '--risk', '--invalid'];
    const total = keys.reduce((sum,k) => sum + Number(counts[k] || 0), 0);
    $('radarTotal').textContent = `${total} EVENTS`;
    $('battleBar').innerHTML = total ? keys.filter(k => counts[k]).map(k => `<span style="flex:${Number(counts[k])};background:var(${colors[keys.indexOf(k)]})" title="${statusNames[k]} ${counts[k]}"></span>`).join('') : '<span class="bar-empty"></span>';
    $('battleLegend').innerHTML = keys.map((k,i) => `<span class="legend-item ${counts[k] ? '' : 'zero'}" style="--legend-color:var(${colors[i]})"><i aria-hidden="true"></i>${statusNames[k]}<span class="count">${Number(counts[k] || 0)}</span></span>`).join('');
    $('overviewAsOf').textContent = `最近行情 ${data.quote_datetime || '未知'} · ${data.universe_label || MARKET_UNIVERSE_LABELS[data.universe] || '全部本地股票'}`;
  }
  const signals = state.watchlist.slice(0,5);
  const feed = signals.map(item => `<button class="feed-row" data-symbol="${escapeHtml(item.symbol)}">${identity(item)}${badge(item)}${signedMarkup(item.pct_chg)}</button>`).join('') || '<div class="empty"><span class="empty-icon" aria-hidden="true">⌁</span>当前没有候选信号。<a href="#watch">前往盯盘查看</a></div>';
  if ($('overviewSignals').dataset.html !== feed) { $('overviewSignals').innerHTML = feed; $('overviewSignals').dataset.html = feed; }
  const positions = state.positions.slice(0,4).map(item => `<button class="feed-row" data-position-symbol="${escapeHtml(item.symbol)}">${identity(item)}<span class="${direction(item.pnl)} mono">${formatSigned(item.pnl,false)}</span></button>`).join('') || '<div class="empty"><span class="empty-icon" aria-hidden="true">▤</span>当前没有持仓。<a href="#portfolio">查看持仓管理</a></div>';
  if ($('overviewPositions').dataset.html !== positions) { $('overviewPositions').innerHTML = positions; $('overviewPositions').dataset.html = positions; }
}
function switchView() {
  const key = location.hash.slice(1) || 'overview';
  if (key === 'kline') { openKline(); return; }
  const view = Object.hasOwn(viewMeta,key) ? key : 'overview';
  document.querySelectorAll('main>.view').forEach(n => { n.hidden = n.id !== view; });
  document.querySelectorAll('nav a').forEach(n => { const active = n.dataset.view === view; n.classList.toggle('active',active); if (active) n.setAttribute('aria-current','page'); else n.removeAttribute('aria-current'); });
  ['viewIndex','viewTitle','viewDescription'].forEach((id,i) => { $(id).textContent = viewMeta[view][i]; });
  if (view === 'result' && state.result) renderResult(state.result);
}
function openDrawer(id) {
  if (drawerStack.some(d => d.id === id)) return;
  const node = $(id);
  drawerStack.push({ id, focus:document.activeElement });
  node.style.zIndex = 51 + drawerStack.length;
  node.hidden = false; node.inert = false;
  $('drawerBackdrop').hidden = false;
  document.body.classList.add('drawer-open');
  syncDrawerInert();
  requestAnimationFrame(() => { node.querySelector('button,input,select,[tabindex]')?.focus(); if (id === 'kline') renderSelectedKline(); });
}
function syncDrawerInert() {
  document.querySelector('main').inert = drawerStack.length > 0;
  document.querySelector('.rail').inert = drawerStack.length > 0;
  drawerStack.forEach((d,i) => { $(d.id).inert = i !== drawerStack.length-1; });
}
function closeDrawer() {
  const top = drawerStack.pop(); if (!top) return;
  const node = $(top.id); node.classList.add('leaving'); node.inert = true;
  setTimeout(() => { node.hidden = true; node.classList.remove('leaving'); syncDrawerInert(); $('drawerBackdrop').hidden = !drawerStack.length; document.body.classList.toggle('drawer-open',drawerStack.length>0); top.focus?.focus(); }, matchMedia('(prefers-reduced-motion:reduce)').matches ? 0 : 180);
}
function openDetail(item) {
  if (!item) return;
  detailItem = item;
  $('detailTitle').textContent = `${item.name || item.symbol} · ${item.symbol}`;
  const fields = [['现价',price(item.price ?? item.current_price)],['今日开盘',price(item.open)],['开盘要求',item.open_required_text || formatPriceRange(item.open_min_price,item.open_max_price)],['盘中触发价',price(item.intraday_break_price)],['建议买入价',price(item.suggested_buy_price || item.buy_price || item.entry_open)],['T 日',item.day1_date || item.signal_date],['T 日涨跌',formatSigned(item.day1_pct_chg)],['T+1 日期',item.day2_date],['T+1 涨跌',formatSigned(item.day2_pct_chg)],['T+1 最低 / 最高',`${formatSigned(item.day2_low_pct_chg)} / ${formatSigned(item.day2_high_pct_chg)}`],['交易价值',formatProbability(item.trade_worth_probability)],['行情时间',[item.quote_date,item.quote_time].filter(Boolean).join(' ')]];
  if (item.entry_date) {
    fields.splice(0, fields.length, ...[
      ['买入日期',item.entry_date],['买入价',price(item.entry_price)],['持仓数量',formatQuantity(item.quantity)],['买入金额',formatMoney(item.entry_amount)],
      ['现价',price(item.current_price)],['当前市值',formatMoney(item.market_value)],['浮动收益',formatSigned(item.pnl,false)],['收益率',formatSigned(item.pnl_pct == null ? null : item.pnl_pct*100)],
      ['来源',item.source],['行情时间',[item.quote_date,item.quote_time].filter(Boolean).join(' ')],
    ]);
    if (item.exit_date) fields.push(['清仓日期',item.exit_date],['清仓价',price(item.exit_price)],['清仓金额',formatMoney(item.exit_amount)],['已实现收益',formatSigned(item.realized_pnl,false)],['已实现收益率',formatSigned(item.realized_return == null ? null : item.realized_return*100)],['清仓原因',item.close_reason]);
  }
  const reasons = item.reasons?.length ? item.reasons : [item.action || item.reason || item.suggested_buy_text || '暂无补充说明'];
  $('detailContent').innerHTML = `${item.status ? badge(item) : ''}<dl class="detail-grid">${fields.map(([label,value]) => `<div><dt>${label}</dt><dd>${escapeHtml(value || '—')}</dd></div>`).join('')}</dl><h3>判断依据</h3><ul class="reason-list">${reasons.map(r => `<li>${escapeHtml(r)}</li>`).join('')}</ul><p>${escapeHtml(item.ml_score_source || '')}</p>`;
  $('detailAdd').textContent = state.selected.some(s => s.symbol === item.symbol) ? '已加入已选' : '加入已选';
  openDrawer('detailDrawer');
}
function openKline(symbol, name) {
  if (symbol) { addStock({symbol,name:name || symbol}); $('klineSymbol').value = symbol; }
  if (drawerStack.some(d => d.id === 'kline')) renderSelectedKline();
  else openDrawer('kline');
}
function showError(prefix, message) {
  $(`${prefix}Error`).hidden = !message;
  $(`${prefix}ErrorText`).textContent = message;
}
function markConfigDirty() {
  backtestDirty = true; $('configDirty').hidden = false; $('runBtn').textContent = '用新参数运行'; updateConfigSummary();
}
function validatePositionForm() {
  const controls = [['positionSymbol', '请填写股票代码。'], ['positionEntryPrice', '请填写大于 0 的买入价。']];
  let first = null;
  for (const [id, message] of controls) {
    const input = $(id);
    const valid = id === 'positionSymbol' ? Boolean(input.value.trim()) : Number(input.value) > 0;
    input.setAttribute('aria-invalid', String(!valid));
    input.setAttribute('aria-describedby', 'positionFormErrorText');
    if (!valid && !first) first = { input, message };
  }
  showError('positionForm', first?.message || '');
  first?.input.focus();
  return !first;
}
function updateConfigSummary() {
  let fieldCount = 0;
  $('paramsDrawer').querySelectorAll('.param-group').forEach(group => {
    const count = group.matches('.hidden,[hidden]') ? 0 : group.querySelectorAll('label:not(.hidden) :is(input,select):not(:disabled)').length;
    group.querySelector('.group-count').textContent = String(count).padStart(2,'0');
    fieldCount += count;
  });
  $('activeParamCount').textContent = `· ${fieldCount} 项`;
  $('researchConfigSummary').textContent = `${$('strategyName').selectedOptions[0]?.textContent || '策略'} · ${$('startDate').value} — ${$('endDate').value} · 初始资金 ${formatMoney($('initialCash').value)}`;
}
function setupWorkspace() {
  switchView();
  renderOverview();
  $('battleLegend').innerHTML = Object.values(statusNames).map(name => `<span class="legend-item zero"><i aria-hidden="true"></i>${name}<span class="count">—</span></span>`).join('');
  skeletonRows('watchRows',8); skeletonRows('positionRows',6);
  window.addEventListener('hashchange', switchView);
  window.addEventListener('resize', debounce(patchWatchCards,100));
  document.addEventListener('click', event => {
    const target = event.target.closest('button,a,tr'); if (!target) return;
    if (target.dataset.open) openDrawer(target.dataset.open);
    if (target.hasAttribute('data-close-drawer')) closeDrawer();
    if (target.dataset.closeSymbol) { event.stopPropagation(); closePosition(target.dataset.closeSymbol); return; }
    const container = target.closest('tbody');
    if (container && target.dataset.key) {
      const list = container.id === 'watchRows' ? state.watchlist : container.id === 'signalRows' ? state.signals : container.id === 'closedPositionRows' ? state.closedPositions : state.positions;
      const item = list.find(item => item.symbol === target.dataset.symbol && (container.id !== 'signalRows' || `${item.symbol}-${item.signal_date}` === target.dataset.key));
      openDetail(item);
      container.querySelectorAll('[aria-selected]').forEach(n => n.removeAttribute('aria-selected')); target.setAttribute('aria-selected','true');
    }
    if (target.dataset.symbol && !container && target.closest('#overviewSignals,#watchCards')) openDetail(state.watchlist.find(i => i.symbol === target.dataset.symbol));
    if (target.dataset.positionSymbol) openDetail(state.positions.find(i => i.symbol === target.dataset.positionSymbol));
    if (target.dataset.portfolioTab) selectPortfolioTab(target.dataset.portfolioTab);
    if (target.hasAttribute('data-toggle-manual')) { $('positionForm').hidden = !$('positionForm').hidden; target.setAttribute('aria-expanded',String(!$('positionForm').hidden)); }
    if (target.dataset.retry === 'watch') refreshWatchlist();
    if (target.dataset.retry === 'positions') refreshPositions();
    if (target.dataset.retry === 'kline') renderSelectedKline(true);
    if (target.classList.contains('group-toggle')) toggleGroup(target);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && drawerStack.length) { event.preventDefault(); closeDrawer(); }
    if (event.key === 'Tab' && drawerStack.length) {
      const focusable = [...$(drawerStack.at(-1).id).querySelectorAll('button:not(:disabled),input:not(:disabled),select:not(:disabled),a[href],[tabindex="0"]')].filter(n => n.getClientRects().length);
      const first = focusable[0], last = focusable.at(-1);
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    }
    if (event.target.matches('tr[tabindex]')) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); event.target.click(); }
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); (event.key === 'ArrowDown' ? event.target.nextElementSibling : event.target.previousElementSibling)?.focus(); }
    }
    if (event.target.matches('[role=tab]') && ['ArrowLeft','ArrowRight'].includes(event.key)) { event.preventDefault(); const key = event.target.dataset.portfolioTab === 'current' ? 'history' : 'current'; selectPortfolioTab(key); $(`tab-${key}`).focus(); }
  });
  $('drawerBackdrop').addEventListener('click', closeDrawer);
  $('reloadWorkspace').addEventListener('click', () => location.reload());
  $('paramsDrawer').addEventListener('input', markConfigDirty);
  $('paramsDrawer').addEventListener('change', markConfigDirty);
  $('retryBacktest').addEventListener('click', () => runBacktest(false));
  $('detailAdd').addEventListener('click', () => { addStock(detailItem); $('detailAdd').textContent = '已加入已选'; });
  $('detailKline').addEventListener('click', () => openKline(detailItem.symbol,detailItem.name));
  $('exportReport').addEventListener('click', () => {
    if (!state.result) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(state.result,null,2)],{type:'application/json'}));
    const link = document.createElement('a'); link.href=url; link.download=`回测报告-${state.result.id}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
  });
  setInterval(checkStale,1000);
  if (location.search.includes('dev')) assertChineseLabels();
}
function selectPortfolioTab(key) {
  $('currentPositions').hidden = key !== 'current'; $('positionHistory').hidden = key !== 'history';
  document.querySelectorAll('[data-portfolio-tab]').forEach(n => { const active=n.dataset.portfolioTab === key; n.setAttribute('aria-selected',String(active)); n.tabIndex=active?0:-1; });
}
function toggleGroup(button) {
  const node = $(button.getAttribute('aria-controls'));
  const expand = button.getAttribute('aria-expanded') !== 'true';
  button.setAttribute('aria-expanded',String(expand));
  node.hidden=false;
  const from=expand?0:node.scrollHeight, to=expand?node.scrollHeight:0;
  const animation=node.animate([{height:`${from}px`,overflow:'hidden'},{height:`${to}px`,overflow:'hidden'}],{duration:matchMedia('(prefers-reduced-motion:reduce)').matches?0:expand?220:180,easing:'cubic-bezier(.22,1,.36,1)'});
  animation.onfinish=()=>{node.hidden=!expand;};
}
function checkStale() {
  for (const [key,prefix,threshold,panel] of [['watch','watch',Number($('watchInterval').value)*3000,'watch'],['positions','position',15000,'portfolio'],['kline','kline',10000,'kline']]) {
    const age=updatedAt[key] ? Date.now()-updatedAt[key] : 0;
    const stale=age>threshold;
    $(`${prefix}Stale`).hidden=!stale;
    $(`${prefix}Stale`).textContent=stale?`⚠ 数据延迟 ${Math.floor(age/1000)}s`:'';
    $(panel).classList.toggle('is-stale',stale);
  }
}
function assertChineseLabels() {
  document.querySelectorAll('th,label').forEach(node=>{const style=getComputedStyle(node);if (/[\u4e00-\u9fff]/.test(node.textContent) && node.getClientRects().length) console.assert(parseFloat(style.fontSize)>=12,'中文标签不得小于12px',node);});
}
