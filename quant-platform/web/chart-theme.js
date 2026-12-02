const chartTokens = {};
function tok(name) {
  return chartTokens[name] ||= getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
function ensureChart(id) {
  const node = $(id);
  if (!node || !node.clientWidth || !node.clientHeight || !window.echarts) return null;
  let instance = echarts.getInstanceByDom(node);
  if (!instance) {
    instance = echarts.init(node, null, { renderer: 'canvas', useDirtyRect: true });
    instance.setOption({
      backgroundColor: 'transparent', color: [tok('--ac'), tok('--risk'), tok('--up'), tok('--dn')],
      textStyle: { color: tok('--t2'), fontFamily: tok('--font-ui') },
      animationDuration: 360, animationDurationUpdate: 220, animationEasing: 'cubicOut',
    });
  }
  return instance;
}
function chartAxis(axis = {}, vertical = false) {
  return {
    axisLine: { lineStyle: { color: tok('--line') } }, axisTick: { show: false },
    splitNumber: 4, splitLine: { show: vertical, lineStyle: { color: tok('--line-row'), type: 'dashed' } },
    ...axis,
    axisLabel: { color: tok('--t3b'), fontSize: 11, fontFamily: tok('--font-num'), ...axis.axisLabel },
  };
}
function setChart(id, options, replace = false) {
  const chart = ensureChart(id);
  if (!chart) return;
  const axes = (value, vertical) => Array.isArray(value) ? value.map(a => chartAxis(a, vertical)) : chartAxis(value, vertical);
  chart.setOption({
    animation: !matchMedia('(prefers-reduced-motion:reduce)').matches,
    backgroundColor: 'transparent', textStyle: { color: tok('--t2'), fontFamily: tok('--font-ui') },
    animationDuration: 360, animationDurationUpdate: 220, animationEasing: 'cubicOut',
    ...options,
    title: options.title ? { ...options.title, textStyle: { color: tok('--t1'), fontSize: 13, fontWeight: 400, ...options.title.textStyle } } : undefined,
    tooltip: { backgroundColor: 'rgba(15,20,27,.94)', borderColor: tok('--line'), textStyle: { color: tok('--t1'), fontSize: 12 }, extraCssText: 'backdrop-filter:blur(8px);border-radius:8px', ...options.tooltip },
    xAxis: axes(options.xAxis, false), yAxis: axes(options.yAxis, true),
  }, { notMerge: replace });
}
