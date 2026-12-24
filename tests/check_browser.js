// Compares the model in docs/index.html with the Python simulator (tests/reference_values.json) and with the paper.
// Usage: node tests/check_browser.js
const fs = require('fs'), path = require('path'), root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'docs', 'index.html'), 'utf8');
const model = html.slice(html.indexOf('<script>') + 8, html.indexOf('/* ---------------- end of model'));
const M = new Function(model + ';return {BASE,PAPER_CITIES,gas,staticBudget,availability,maxDistance,lossModel,clearance,rainLoss,nArr,pointLoss,streamGain,slant,snrNeed,geoInverse,geoDirect};')();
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
const S20 = { '2/30': [{ streams: '2' }, 22], '4': [{ streams: '4' }, 14], '4s': [{ streams: '4', power: 'shared' }, 14] };
for (const [k, [o, thr]] of Object.entries(S20)) same(`Table 5, 20 Gb/s, ${k}`, F.map(f => M.maxDistance(design({ f, ...o }), thr, 99.9)), ref.paper.distance_20Gbps_m[k]);
const near = (name, got, want, tol) => { const ok = Math.abs(got - want) <= tol; if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${got.toPrecision(5)} (expected ${want.toPrecision(5)})`); };
// obstacle heights count from the ground, whatever the ground level
near('obstacle clearance, ground at 100 m', M.clearance(design({ gA: 100, gB: 100 }), { x: 0.5, h: 14 }).c, M.clearance(design({}), { x: 0.5, h: 14 }).c, 1e-9);
// the rain rate stays anchored at 0.01% of the year for very dry sites
for (const p0 of [0.02, 0.1, 5]) { const p = design({ p0 }); near(`outage at the 0.01% rain loss, rain ${p0}% of the time`, 1 - M.lossModel(p, 500, { rain: 1 })(M.rainLoss(140, 500, 19.8)), 1e-4, 2e-6); }
// pointing outage of a narrow beam whose sway reaches the pattern nulls, against direct integration
{ const p = design({ Gt: 53, Gr: 53, sway: 0.12, d: 300 }), L = M.pointLoss(p, 53), sg = Math.hypot(p.jit / 300, 0.12 * Math.PI / 180), n = 4e6;
  for (const x of [20, 35]) { let s = 0; for (let i = 0; i < n; i++) { const z = 7.5 * (i + 0.5) / n; if (L(sg * z) > x) s += Math.exp(-z * z / 2); } s *= 2 / Math.sqrt(2 * Math.PI) * 7.5 / n;
    near(`pointing outage at ${x} dB, 0.40 deg beam`, 1 - M.lossModel(p, 300, { point: 1 })(x), s, 0.02 * s); } }
const is = (name, ok, text) => { if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${text}`); };
// fixed antenna spacing gives several usable distance ranges; the longest one has to be found
{ const p = design({ f: 300, Gt: 27, Gr: 27, Pt: 10, streams: '4', spAuto: false, sp: 1.8 }), d = M.maxDistance(p, 8, 99.9);
  let far = 0; for (let x = 20; x < 120; x += 0.05) if (M.availability(p, x, 8) >= 0.999) far = x; near('longest distance, fixed spacing of 1.8 m', d, far, 0.06); }
// fixed losses are not spread over the loss grid
{ const p = design({ d: 100, Pt: -19.39, sway: 0, jit: 0, p0: 0.02, med: 8, sln: 0 }), a = M.availability(p, 100, 8), pb = 0.005 / 1.005;
  is('fixed 8 dB blockage inside an 8.005 dB margin', a >= 0.9998, `${(100 * a).toFixed(4)}% (at least 99.98%)`);
  near('blockage outage at a margin equal to the largest loss', 1 - M.lossModel(design({ sway: 0, jit: 0 }), 100, { block: 1 })(35), 0, 1e-12);
  near('fixed 8 dB blockage, margin 7.999 dB', 1 - M.lossModel(p, 100, { block: 1 })(7.999), pb, 1e-12); }
// the search covers the same distances as the input, 20 m to 20 km
is('no distance of 20 m or more', M.maxDistance(design({ Gt: 25, Gr: 25, Pt: 0 }), 8, 99.9) === null, 'none');
// paths share the blockage, not the pointing error
{ const o = { ant: 'dish', Gt: 50, Gr: 50, sway: 0.3, jit: 0, paths: 2 }, q = r => 1 - M.lossModel(design({ ...o, rho: r }), 500, { point: 1 })(3);
  near('two paths, pointing error only, shared blockage 0 or 100%', q(1), q(0), 1e-12);
  const one = 1 - M.lossModel(design({ ...o, paths: 1 }), 500, { point: 1 })(3); near('two independent paths', q(0), one * one, 1e-9); }
// steep path: clearance normal to the ray, distances along the ray
{ const J = M.clearance(design({ d: 100, gB: 100 }), { x: 0.5, h: 26 }).J, l = 299792458 / 140e9, c = Math.SQRT1_2, D = 100 * Math.SQRT2, e = 100 * 100 / 4 / (2 * 4 / 3 * 6371000), t = (1 + e) * c, d1 = D / 2 + t, d2 = D / 2 - t;
  const v = t * Math.sqrt(2 * D / (l * d1 * d2)); near('knife edge on a 45 degree path (dB)', J, 6.9 + 20 * Math.log10(Math.sqrt((v - 0.1) ** 2 + 1) + v - 0.1), 1e-6); }
// WGS 84 geodesic, 20 km to the east from 84 N, 179.9 E
{ const e = M.geoDirect(84, 179.9, 89.148, 20000), g = M.geoInverse(84, 179.9, e.la, e.lo); near('geodesic length (m)', g.s, 20000, 1e-3); near('bearing at B (deg)', g.b2, 270.852, 1e-3); }
console.log(bad ? `${bad} checks failed` : 'all checks passed'); process.exit(bad ? 1 : 0);
