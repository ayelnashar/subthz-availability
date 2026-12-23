// Compares the model in docs/index.html with the Python simulator (tests/reference_values.json) and with the paper.
// Usage: node tests/check_browser.js
const fs = require('fs'), path = require('path'), root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'docs', 'index.html'), 'utf8');
const model = html.slice(html.indexOf('<script>') + 8, html.indexOf('/* ---------------- end of model'));
const M = new Function(model + ';return {BASE,PAPER_CITIES,gas,staticBudget,availability,maxDistance};')();
const read = f => JSON.parse(fs.readFileSync(path.join(__dirname, f), 'utf8')), cases = read('cases.json'), ref = read('reference_values.json');
const design = o => ({ ...M.BASE, obs: [], ...o }); let bad = 0; const worst = { gas: 0, snr: 0, all: 0, rain: 0, block: 0, point: 0 };
const TOL = { gas: 1e-9, snr: 1e-9, all: 1e-4, rain: 1e-4, block: 1e-4, point: 1e-4 };          // dB/km, dB, share of time
cases.forEach((c, i) => {
  const p = design(c), r = ref.links[i], s = M.staticBudget(p, p.d), out = parts => 1 - M.availability(p, p.d, p.thr, parts);
  const v = { gas: M.gas(p.f, p.T, p.RH, p.P), snr: s.snr, all: out(), rain: out({ rain: 1 }), block: out({ block: 1 }), point: out({ point: 1 }) };
  for (const k in v) { const e = Math.abs(v[k] - r[k]); worst[k] = Math.max(worst[k], e); if (!(e <= TOL[k])) { bad++; console.log(`link ${i}, ${k}: browser ${v[k]}, simulator ${r[k]}`); } }
});
console.log(`${cases.length} random links, largest differences:`, Object.entries(worst).map(([k, e]) => `${k} ${e.toExponential(1)}`).join(', '));
const same = (name, got, want) => { const ok = got.every((g, i) => Math.round(g) === want[i]); if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${got.map(g => g.toFixed(1)).join(', ')} m (paper ${want.join(', ')})`); };
const F = [140, 220, 300];
for (const [t, w] of Object.entries(ref.paper.max_distance_m)) same(`Table 4, ${t}`, F.map(f => M.maxDistance(design({ f }), 8, parseFloat(t))), w);
const S = { '1': [{}, 22], '2/19': [{ streams: '2', xpd: 19 }, 14], '2/30': [{ streams: '2' }, 14], '4': [{ streams: '4' }, 7], '4s': [{ streams: '4', power: 'shared' }, 7] };
for (const [k, [o, thr]] of Object.entries(S)) same(`Table 5, 10 Gb/s, ${k}`, F.map(f => M.maxDistance(design({ f, ...o }), thr, 99.9)), ref.paper.distance_10Gbps_m[k]);
console.log(bad ? `${bad} checks failed` : 'all checks passed'); process.exit(bad ? 1 : 0);
