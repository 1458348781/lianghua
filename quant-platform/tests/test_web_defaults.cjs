const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
const elements = new Map();
const context = vm.createContext({
  window: { addEventListener() {} },
  document: { getElementById(id) { if (!elements.has(id)) elements.set(id, {}); return elements.get(id); } },
});
vm.runInContext(source.replace(/\ninit\(\);\s*$/, '\n'), context);
vm.runInContext(`
  api = async () => ({ strategies: [{ name: 'divergence_tactic', label: '分歧流2', params: { max_positions: 7, hold_days: 11 } }] });
  renderDivergencePresets = () => {};
  renderParams = () => {};
  updateConfigSummary = () => {};
`, context);
(async () => {
  await vm.runInContext('loadStrategies()', context);
  assert.equal(vm.runInContext('DIVERGENCE_PRESETS.stable.params.max_positions', context), 7);
  assert.equal(vm.runInContext('Object.keys(DIVERGENCE_PRESETS).length', context), 1);
  assert.equal(elements.get('strategyName').value, 'divergence_tactic');
  console.log('Web defaults follow API: OK');
})().catch((error) => { console.error(error); process.exitCode = 1; });
