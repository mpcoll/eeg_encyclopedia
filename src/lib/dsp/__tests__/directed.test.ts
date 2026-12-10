import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  fitVar,
  selectOrder,
  grangerMatrix,
  pdc,
  dtf,
  spectralGranger,
  timeReverse,
  simulateVar,
  spectralRadius,
  trgc,
} from '../directed';
import { aecMatrix } from '../envelope';
import { rng, gaussian } from '../random';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/directed_mne.json'), 'utf8'));
const data: number[][] = fx.data;
const epochs = [data];

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}
const flat = (m: number[][]) => m.flat();

describe('VAR fitting (statsmodels)', () => {
  it('matches statsmodels VAR(3) coefficients and ML residual covariance', () => {
    const mdl = fitVar(epochs, 3, { demean: false });
    for (let k = 0; k < 3; k++) expect(maxAbsDiff(mdl.A[k], flat(fx.var3.A[k]))).toBeLessThan(1e-9);
    expect(maxAbsDiff(mdl.sigma, flat(fx.var3.sigma))).toBeLessThan(1e-9);
  });

  it('pools epochs (each demeaned) as NumPy least squares', () => {
    const split = fx.epochs2.split;
    const ep2 = [data.map((r) => r.slice(0, split)), data.map((r) => r.slice(split))];
    const mdl = fitVar(ep2, 2);
    for (let k = 0; k < 2; k++) expect(maxAbsDiff(mdl.A[k], flat(fx.epochs2.A[k]))).toBeLessThan(1e-9);
    expect(maxAbsDiff(mdl.sigma, flat(fx.epochs2.sigma))).toBeLessThan(1e-9);
  });

  it('selects the order with the AIC and BIC values of statsmodels select_order', () => {
    const sel = selectOrder(epochs, fx.order.maxp, { minP: 1 }); // statsmodels starts at 1 without a trend term
    expect(maxAbsDiff(sel.aic, fx.order.aic)).toBeLessThan(1e-9);
    expect(maxAbsDiff(sel.bic, fx.order.bic)).toBeLessThan(1e-9);
    expect(sel.pAic).toBe(fx.order.pAic);
    expect(sel.pBic).toBe(fx.order.pBic);
  });
});

describe('Granger causality, PDC, DTF', () => {
  it('time-domain GC (conditional, pairwise, time-reversed) matches NumPy', () => {
    const p = fx.gc.p;
    expect(maxAbsDiff(grangerMatrix(epochs, p, { conditional: true }), flat(fx.gc.conditional))).toBeLessThan(1e-9);
    expect(maxAbsDiff(grangerMatrix(epochs, p, { conditional: false }), flat(fx.gc.pairwise))).toBeLessThan(1e-9);
    expect(maxAbsDiff(grangerMatrix(timeReverse(epochs), p, { conditional: true }), flat(fx.gc.reversed_conditional))).toBeLessThan(1e-9);
  });

  it('recovers the chain X → Y → Z: conditional GC Z←X is near zero, pairwise is not', () => {
    const c = flat(fx.gc.conditional);
    const pw = flat(fx.gc.pairwise);
    expect(c[1 * 3 + 0]).toBeGreaterThan(0.05); // X→Y
    expect(c[2 * 3 + 1]).toBeGreaterThan(0.05); // Y→Z
    expect(c[2 * 3 + 0]).toBeLessThan(0.01); // X→Z | Y
    expect(pw[2 * 3 + 0]).toBeGreaterThan(c[2 * 3 + 0] + 0.01); // indirect path shows pairwise
  });

  it('PDC and DTF match NumPy at several frequencies', () => {
    const mdl = fitVar(epochs, 3, { demean: false });
    const P = pdc(mdl, fx.freqs, fx.sfreq);
    const D = dtf(mdl, fx.freqs, fx.sfreq);
    fx.freqs.forEach((_: number, k: number) => {
      expect(maxAbsDiff(P[k], flat(fx.pdc[k]))).toBeLessThan(1e-8);
      expect(maxAbsDiff(D[k], flat(fx.dtf[k]))).toBeLessThan(1e-8);
    });
  });

  it('bivariate spectral GC matches NumPy and averages to the time-domain value', () => {
    const mdl = fitVar([data.slice(0, 2)], fx.spectral.p, { demean: false });
    const s = spectralGranger(mdl, fx.spectral.freqs, fx.sfreq);
    expect(maxAbsDiff(s.yToX, fx.spectral.yToX)).toBeLessThan(1e-8);
    expect(maxAbsDiff(s.xToY, fx.spectral.xToY)).toBeLessThan(1e-8);
    const mean = (v: Float64Array) => v.reduce((a, b) => a + b, 0) / v.length;
    expect(Math.abs(mean(s.xToY) - fx.spectral.gc_xy)).toBeLessThan(0.01 * fx.spectral.gc_xy + 1e-3);
  });
});

describe('simulation and time reversal', () => {
  it('simulates a stable VAR whose fit recovers the coefficients', () => {
    const A = [new Float64Array([0.5, 0, 0.4, 0.3]), new Float64Array([-0.3, 0, 0, -0.2])];
    expect(spectralRadius(A, 2)).toBeLessThan(1);
    const x = simulateVar(A, [1, 1], 20000, gaussian(rng(3)));
    const mdl = fitVar([x], 2);
    expect(maxAbsDiff(mdl.A[0], A[0])).toBeLessThan(0.03);
    expect(maxAbsDiff(mdl.A[1], A[1])).toBeLessThan(0.03);
  });

  it('spectral radius of an oscillator equals its pole modulus', () => {
    // x(t) = 2 r cos(w) x(t−1) − r² x(t−2): poles at r e^{±iw}
    const r = 0.95;
    const w = 0.6;
    const A = [new Float64Array([2 * r * Math.cos(w)]), new Float64Array([-r * r])];
    expect(spectralRadius(A, 1)).toBeCloseTo(r, 2);
  });

  it('time-reversed GC keeps a true direction and flags mixed independent sources', () => {
    const randn = gaussian(rng(11));
    // True interaction X → Y
    const A = [new Float64Array([0.6, 0, 0.5, 0.3])];
    const xy = simulateVar(A, [1, 1], 8000, randn);
    const t = trgc([xy], 2, 1, 0, { conditional: false });
    expect(t.net).toBeGreaterThan(0.05);
    expect(t.consistent).toBe(true);
    // Two independent sources, linearly mixed, with unequal sensor noise: no interaction
    const s1 = simulateVar([new Float64Array([0.8])], [1], 8000, randn)[0];
    const s2 = simulateVar([new Float64Array([0.8])], [1], 8000, randn)[0];
    const a = s1.map((v, i) => v + 0.5 * s2[i] + 0.2 * randn());
    const b = s2.map((v, i) => v + 0.5 * s1[i] + 1.5 * randn());
    const u = trgc([[a, b]], 3, 1, 0, { conditional: false });
    expect(Math.abs(u.net)).toBeGreaterThan(0.01); // plain GC sees a direction
    expect(Math.abs(u.score)).toBeLessThan(Math.abs(u.net)); // time reversal removes most of it
  });
});

describe('envelope correlation (mne-connectivity)', () => {
  const sig = fx.aec.re.map((re: number[], i: number) => ({ re: Float64Array.from(re), im: Float64Array.from(fx.aec.im[i]) }));
  for (const orth of [false, 'pairwise'] as const)
    for (const log of [false, true])
      it(`orthogonalize=${orth}, log=${log}`, () => {
        const C = aecMatrix(sig, { orthogonalize: orth, log });
        expect(maxAbsDiff(C, flat(fx.aec[`${orth ? 'pairwise' : 'False'}_${log ? 'True' : 'False'}`]))).toBeLessThan(1e-10);
      });
  it('signed orthogonalized (absolute=False)', () => {
    const C = aecMatrix(sig, { orthogonalize: 'pairwise', absolute: false });
    expect(maxAbsDiff(C, flat(fx.aec.pairwise_False_signed))).toBeLessThan(1e-10);
  });
});
