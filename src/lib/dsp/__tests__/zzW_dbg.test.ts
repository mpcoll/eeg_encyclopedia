import { it } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeAverages } from '../../data/erpcore';
import { gaussian, rng } from '../random';
import { tThreshold, tToP, tOneSample, correctP, maxTTest1samp } from '../massUnivariate';
import { runOne } from '../../../components/demos/stats/CPExtent';
const load = (par: string) => {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_${par}.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_${par}.bin`);
  return decodeAverages(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
};
const rows = (d: any, n: number) => Array.from({ length: n }, (_, s) => {
  const row = new Float64Array(28 * 256);
  for (let c = 0; c < 28; c++) for (let t = 0; t < 256; t++) row[c * 256 + t] = d.data[0][s][c][t] - d.data[1][s][c][t];
  return row;
});
it('mc', () => {
  const d = load('n400');
  const X = rows(d, d.data[0].length);
  const names = d.meta.channels_mne; const u = d.meta.u; const cpz = names.indexOf('CPz');
  const near = names.map((_: any, i: number) => i).sort((a: number, b: number) => { const dd = (i: number) => (u[i][0]-u[cpz][0])**2+(u[i][1]-u[cpz][1])**2+(u[i][2]-u[cpz][2])**2; return dd(a)-dd(b); });
  console.log('ROW near', near.slice(0, 13).map((i: number) => names[i]).join(' '));
  const W: Record<string, number[]> = { pt: [0.398, 0.402], w200: [0.3, 0.5], w400: [0.2, 0.6], w800: [0, 0.8], all: [-0.2, 0.8] };
  for (const mode of ['erp', 'noise']) {
    const combos: any[] = [];
    for (const ch of [1, 5, 13, 28]) for (const w of Object.keys(W)) {
      const ts: number[] = []; d.times.forEach((t: number, i: number) => t >= W[w][0] - 1e-6 && t <= W[w][1] + 1e-6 && ts.push(i));
      const idx: number[] = []; for (const c of near.slice(0, ch)) for (const t of ts) idx.push(c * 256 + t);
      combos.push({ ch, w, m: idx.length, idx, unc: 0, bonf: 0 });
    }
    const n = X.length, tc = tThreshold(0.05, n - 1);
    let sig13 = 0;
    for (let e = 0; e < 200; e++) {
      let R: Float64Array[];
      if (mode === 'erp') { const r = rng(1000 + e); R = X.map((row) => (r() < 0.5 ? row.map((v) => -v) : row)); }
      else { const g = gaussian(rng(5000 + e)); R = X.map((row) => Float64Array.from(row, () => g())); }
      const t = tOneSample(R);
      for (const c of combos) { let mx = 0; for (const i of c.idx) mx = Math.max(mx, Math.abs(t[i])); if (mx > tc) c.unc++; if (mx > tThreshold(0.05 / c.m, n - 1)) c.bonf++; }
      if (e === 0) { const c = combos.find((c) => c.ch === 13 && c.w === 'w800'); for (const i of c.idx) if (Math.abs(t[i]) > tc) sig13++; console.log('ROW exp1 13ch 0-800 m', c.m, 'sig', sig13); }
    }
    console.log('ROW', mode, JSON.stringify(combos.map((c) => [c.ch, c.w, c.m, c.unc / 200, c.bonf / 200]).sort((a: any, b: any) => a[2] - b[2])));
  }
}, 300000);
it('fb', () => {
  for (const [par, n] of [['p3', 12], ['n400', 12], ['p3', 34], ['n400', 39]] as [string, number][]) {
    const d = load(par); const X = rows(d, n); const t = tOneSample(X); const p = tToP(t, n - 1);
    const mt = maxTTest1samp(X, { nPermutations: 1000, seed: 1 });
    const out: any[] = [];
    for (const m of ['none', 'bonferroni', 'holm', 'fdr_bh', 'fdr_by', 'maxt']) {
      const r = m === 'maxt' ? Uint8Array.from(mt.p, (v) => (v <= 0.05 ? 1 : 0)) : correctP(p, m as any, 0.05).reject;
      let c = 0, pre = 0, first = 9; for (let i = 0; i < r.length; i++) if (r[i]) { c++; const ti = d.times[i % 256]; if (ti < 0) pre++; else first = Math.min(first, ti); }
      out.push([m, c, pre, Math.round(first * 1000)]);
    }
    console.log('ROW fb', par, n, JSON.stringify(out));
  }
}, 300000);
it('extent', () => {
  for (const [amp, n, sm, p] of [[1.5, 24, 20, 0.05], [1.5, 60, 20, 0.05], [3, 60, 20, 0.05], [1.5, 24, 40, 0.05], [1.5, 24, 0, 0.05], [0, 24, 20, 0.05], [3, 60, 20, 0.001]]) {
    const thr = tThreshold(p, n - 1); const on: number[] = [], off: number[] = [];
    for (let e = 0; e < 100; e++) { const r = runOne(e, amp, n, sm, thr).res; if (r.onset !== null) { on.push(r.onset * 1000); off.push(r.offset! * 1000); } }
    const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
    console.log('ROW ext', amp, n, sm, p, 'det', on.length, 'onset med', med(on), 'min', Math.min(...on), '<=300', on.filter((v) => v <= 300).length, 'offset med', med(off), 'max', Math.max(...off), '>=500', off.filter((v) => v >= 500).length);
  }
}, 600000);
