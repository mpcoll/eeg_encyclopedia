import { it } from 'vitest';
import { runMultiverse, specKey, AUTHORS_SPEC, MV_KEYS, MV_CHOICES } from '../multiverse';
import { loadN170Averages, loadN170Trials } from './statsZShared';
import { gaussian, rng } from '../random';
import { permutation, permutationSplitHalf, pearson, icc, mean, smeMean, attenuate } from '../reliability';
import { simulateLiterature, fixedEffectMean, eggerIntercept, designErrors, seD } from '../smallStudies';
import { meanInWindow } from '../../data/erpcore';
import { pTwoSided } from '../stats';
const med = (x: number[]) => { const s = [...x].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
it('dbg', () => {
  const d = loadN170Averages();
  const input = { times: d.times, sfreq: d.meta.sfreq, channels: d.meta.channels, data: d.data };
  for (const effect of ['category', 'lateral'] as const)
    for (const sample of ['all', 3, 4, 5, 6] as const) {
      const sub = sample === 'all' ? d.meta.subjects.map((_, i) => i) : permutation(37, rng(sample)).slice(0, 12).sort((a, b) => a - b);
      const r = runMultiverse(input, effect, sub);
      const dz = r.map((x) => x.dz).sort((a, b) => a - b);
      const sig = r.filter((x) => x.p < 0.05);
      const au = r.find((x) => specKey(x) === specKey(AUTHORS_SPEC))!;
      const uniq = new Set(r.map((x) => x.scores.map((s) => s.toFixed(6)).join(','))).size;
      const spreads = MV_KEYS.map((k) => { const m = (MV_CHOICES[k] as string[]).map((o) => med(r.filter((x) => x[k] === o).map((x) => x.dz))); return `${k}:${m.map((v) => v.toFixed(2)).join('/')}`; }).join(' ');
      console.log(effect, sample, 'dz', dz[0].toFixed(2), med(dz).toFixed(2), dz[575].toFixed(2), 'sig', sig.length, 'neg', sig.filter((x) => x.dz < 0).length, 'pos', sig.filter((x) => x.dz > 0).length, 'uniq', uniq, 'authors', au.dz.toFixed(2), au.p.toExponential(2), 'rank', dz.filter((v) => v < au.dz).length + 1, '\n  ', spreads, sample === 'all' ? '' : sub.map((i) => d.meta.subjects[i]).join(','));
    }
  // funnel
  for (const dd of [0.2, 0, 0.5]) {
    const st = simulateLiterature(400, 5, 200, dd, 1, rng(1));
    const sig = st.filter((s) => s.p < 0.05);
    const small = sig.filter((s) => s.n <= 20);
    console.log('funnel d', dd, 'sig', sig.length, 'wrong', sig.filter((s) => s.d < 0).length, 'feAll', fixedEffectMean(st).mean.toFixed(3), 'feSig', fixedEffectMean(sig).mean.toFixed(3), 'smallMean', (small.reduce((a, s) => a + Math.abs(s.d), 0) / small.length).toFixed(2), small.length, 'egger', eggerIntercept(sig).intercept.toFixed(2));
    if (dd > 0) for (const n of [10, 20, 50, 100, 200]) { const e = designErrors(dd, seD(n)); console.log('  n', n, e.power.toFixed(3), e.typeM.toFixed(2), e.typeS.toFixed(4)); }
  }
  // attenuation defaults
  for (const [rTrue, relX, relY, n] of [[0.4, 0.5, 0.8, 40], [0.4, 1, 1, 40], [0.4, 0.5, 0.8, 200]]) {
    const g = gaussian(rng(1)); const rs: number[] = []; const ps: number[] = []; const x = new Float64Array(n); const y = new Float64Array(n); const c = Math.sqrt(1 - rTrue * rTrue);
    for (let k = 0; k < 1000; k++) { for (let i = 0; i < n; i++) { const t1 = g(); const t2 = rTrue * t1 + c * g(); x[i] = Math.sqrt(relX) * t1 + Math.sqrt(1 - relX) * g(); y[i] = Math.sqrt(relY) * t2 + Math.sqrt(1 - relY) * g(); } const r = pearson(x, y); const t = (r * Math.sqrt(n - 2)) / Math.sqrt(1 - r * r); rs.push(r); ps.push(pTwoSided(t, n - 2)); }
    const sig = rs.filter((r, i) => ps[i] < 0.05 && r > 0);
    console.log('atten', rTrue, relX, relY, n, 'exp', attenuate(rTrue, relX, relY).toFixed(3), 'mean', mean(rs).toFixed(3), 'sig%', sig.length / 10, 'meanSig', mean(sig).toFixed(3), 'neg', rs.filter((r, i) => ps[i] < 0.05 && r < 0).length);
  }
  // icc defaults
  for (const [n, e, sh] of [[30, 0.6, 0.8], [30, 0.6, 0]]) {
    const g = gaussian(rng(1)); const s1: number[] = []; const s2: number[] = [];
    for (let i = 0; i < n; i++) { const t = g(); s1.push(t + e * g()); s2.push(t + sh + e * g()); }
    const r = icc(s1.map((v, i) => [v, s2[i]]));
    console.log('icc', n, e, sh, 'r', pearson(s1, s2).toFixed(3), 'icc1', r.icc1.toFixed(3), 'icc2', r.icc2.toFixed(3), 'icc3', r.icc3.toFixed(3), 'icc3k', r.icc3k.toFixed(3), 'pop', (1 / (1 + e * e)).toFixed(3));
  }
  // RLRealData defaults
  const tr = loadN170Trials();
  const amps = tr.subjects.map((s) => { const f = (c: string) => s.trials[c].filter((_, i) => !s.flagged[c][i]).map((x) => meanInWindow(x, tr.times, [110, 150])); return { faces: f('faces'), cars: f('cars') }; });
  console.log('max trials', Math.max(...amps.map((a) => Math.max(a.faces.length, a.cars.length))), 'min', Math.min(...amps.map((a) => Math.min(a.faces.length, a.cars.length))));
  const sub = (x: number[], n: number, rand: () => number) => (!Number.isFinite(n) || n >= x.length ? x : permutation(x.length, rand).slice(0, n).map((i) => x[i]));
  for (const nT of [Infinity, 10, 20]) {
    const rand = rng(1);
    const a2 = amps.map((a) => ({ faces: sub(a.faces, nT, rand), cars: sub(a.cars, nT, rand) }));
    const out = (['faces', 'cars', 'diff'] as const).map((id) => {
      const sp = permutationSplitHalf(a2.map((a) => (id === 'diff' ? { a: a.faces, b: a.cars } : { a: a[id] })), 200, rand);
      const smes = a2.map((a) => (id === 'diff' ? Math.hypot(smeMean(a.faces), smeMean(a.cars)) : smeMean(a[id])));
      return `${id} ${sp.estimate.toFixed(2)} [${sp.lo.toFixed(2)},${sp.hi.toFixed(2)}] rmsSME ${Math.sqrt(mean(smes.map((v) => v * v))).toFixed(2)}`;
    });
    console.log('RL', nT, out.join(' | '));
  }
});
