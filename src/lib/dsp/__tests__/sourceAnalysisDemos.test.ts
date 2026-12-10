/**
 * Simulation models of the ROI, source-connectivity and source-group-statistics demos: the exact
 * cross-spectrum agrees with the time-domain simulation, leakage-robust measures ignore zero-lag
 * mixing, and the group simulation and maximum-statistic null behave as specified.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage } from '../../data/sourceModel';
import { makeMinNorm } from '../inverse';
import { coherency, seedCoherency, sourcePower, ttest1samp } from '../sourceAnalysis';
import { identityCov } from '../../../components/demos/source/saShared';
import { CONN_DEFAULT, connSites, exactCsd, projectComplex, simulateConn } from '../../../components/demos/source/scConn';
import { maxTNull, quantile, simulateGroup } from '../../../components/demos/source/gsSim';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => {
  const b = readFileSync(resolve(root, p));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));

describe('source connectivity model', () => {
  const lf = pickMontage(lfAll, '64');
  const sites = connSites(mesh);
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), 'MNE');

  it('places the sites as documented', () => {
    const name = (v: number) => `${mesh.labelNames[mesh.label[v]]}-${mesh.hemi[v] ? 'rh' : 'lh'}`;
    expect(name(sites.A)).toBe('postcentral-lh');
    expect(name(sites.B)).toBe('postcentral-rh');
    expect(name(sites.C)).toBe('lateraloccipital-rh');
    expect(sites.bg).toHaveLength(300);
  });

  it('exact cross-spectrum agrees with the time-domain simulation', { timeout: 60000 }, () => {
    const cfg = { ...CONN_DEFAULT, lagDeg: 90 };
    const S = exactCsd(lf, sites, cfg);
    const P = sourcePower(op.K, op.nSrc, op.nChan, S);
    const C = seedCoherency(op.K, op.nSrc, op.nChan, S, sites.A, P);
    const sim = simulateConn(lf, sites, cfg, { nTimes: 6000, seed: 1 });
    const [a, an, b] = projectComplex(op.K, 64, [sites.A, sites.An, sites.B], sim.sensors);
    const cb = coherency(a, b);
    const cn = coherency(a, an);
    expect(cb.im).toBeCloseTo(C.im[sites.B], 1);
    // leakage coherency with a neighbour: finite-sample (slow envelopes) differences of up to ~0.1
    expect(Math.abs(Math.hypot(cn.re, cn.im) - Math.hypot(C.re[sites.An], C.im[sites.An]))).toBeLessThan(0.1);
    // the true sources have the requested coherency: 0.6 at a lag of 90° (B lags A)
    const ct = coherency(sim.zA, sim.zB);
    expect(Math.hypot(ct.re, ct.im)).toBeCloseTo(0.6, 1);
    expect(Math.atan2(ct.im, ct.re)).toBeCloseTo(Math.PI / 2, 1);
  });

  it('zero-lag coupling and pure leakage give zero imaginary coherency', () => {
    const S = exactCsd(lf, sites, { ...CONN_DEFAULT, lagDeg: 0 });
    const P = sourcePower(op.K, op.nSrc, op.nChan, S);
    const C = seedCoherency(op.K, op.nSrc, op.nChan, S, sites.A, P);
    let maxIm = 0;
    for (let v = 0; v < op.nSrc; v++) maxIm = Math.max(maxIm, Math.abs(C.im[v]));
    expect(maxIm).toBeLessThan(1e-12);
    expect(Math.hypot(C.re[sites.An], C.im[sites.An])).toBeGreaterThan(0.2);
  });
});

describe('group simulation', () => {
  const lf = pickMontage(lfAll, '64');
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), 'dSPM');
  const cov = identityCov(64, 1);

  it('returns one value per ico-3 source and participant, and is deterministic', () => {
    const cfg = { nSubjects: 6, amp: 10, jitter: 0, source: mesh.ico3[100], seed: 3 };
    const X = simulateGroup(mesh, lf, op, cov, cfg);
    expect(X).toHaveLength(6);
    expect(X[0]).toHaveLength(mesh.ico3.length);
    expect(Array.from(simulateGroup(mesh, lf, op, cov, cfg)[5])).toEqual(Array.from(X[5]));
  });

  it('maximum-|t| null: first permutation is the observed maximum, quantile picks the 95th percentile', () => {
    const X = simulateGroup(mesh, lf, op, cov, { nSubjects: 10, amp: 0, jitter: 0, source: mesh.ico3[0], seed: 4 });
    const t = ttest1samp(X);
    const H0 = maxTNull(X, 50, 1);
    expect(H0[0]).toBeCloseTo(Math.max(...Array.from(t, Math.abs)), 10);
    expect(quantile(Float64Array.from({ length: 100 }, (_, i) => i + 1), 0.95)).toBe(95);
  });
});
