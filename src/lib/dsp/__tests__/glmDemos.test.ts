import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { decodeTrials, type ErpcoreTrialsMeta } from '../../data/erpcore';
import { conditionAverages, groupFit, subjectDesign, fitSubject, terciles } from '../../../components/demos/glm/glmData';
import { row } from '../glm';

const dir = resolve(__dirname, '../../../../public/data');
const meta = JSON.parse(readFileSync(resolve(dir, 'erpcore_p3_trials.json'), 'utf8')) as ErpcoreTrialsMeta;
const buf = readFileSync(resolve(dir, 'erpcore_p3_trials.bin'));
const data = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));

describe('regression ERPs on the ERP CORE P3 trials', () => {
  it('dummy coding reproduces the condition averages of the same trials', () => {
    for (const s of data.subjects.slice(0, 5)) {
      const d = subjectDesign(s, 'cond', 'dummy');
      const f = fitSubject(d);
      const av = conditionAverages(d);
      const b0 = row(f.beta, 0, d.T);
      const b1 = row(f.beta, 1, d.T);
      for (let k = 0; k < d.T; k++) {
        expect(b0[k]).toBeCloseTo(av.rare[k], 9);
        expect(b1[k]).toBeCloseTo(av.frequent[k], 9);
      }
    }
  });
  it('treatment and effect coding give the difference and half the difference', () => {
    const s = data.subjects[0];
    const dd = fitSubject(subjectDesign(s, 'cond', 'dummy'));
    const tr = fitSubject(subjectDesign(s, 'cond', 'treatment'));
    const ef = fitSubject(subjectDesign(s, 'cond', 'effect'));
    const T = dd.m;
    for (let k = 0; k < T; k++) {
      const diff = dd.beta[k] - dd.beta[T + k];
      expect(tr.beta[k]).toBeCloseTo(dd.beta[T + k], 9); // intercept = frequent (reference)
      expect(tr.beta[T + k]).toBeCloseTo(diff, 9);
      expect(ef.beta[k]).toBeCloseTo((dd.beta[k] + dd.beta[T + k]) / 2, 9);
      expect(ef.beta[T + k]).toBeCloseTo(diff / 2, 9);
    }
  });
  it('group numbers quoted on the page', () => {
    const g = groupFit(data, 'cond+rt', 'treatment');
    const t = Array.from(data.times, (x) => Math.round(x * 1000));
    const rtj = g.names.findIndex((n) => n.startsWith('RT'));
    const m = g.second[rtj].mean;
    const tt = g.second[rtj].t;
    let kMax = 0;
    let kMin = 0;
    for (let k = 0; k < m.length; k++) {
      if (m[k] > m[kMax]) kMax = k;
      if (m[k] < m[kMin]) kMin = k;
    }
    const tc = terciles(g);
    const pk = (x: Float64Array) => {
      let k = 0;
      for (let i = 0; i < x.length; i++) if (t[i] >= 200 && x[i] > x[k]) k = i;
      return `${x[k].toFixed(2)} µV at ${t[k]} ms`;
    };
    expect(g.designs.map((d) => d.n).reduce((a, b) => a + b, 0)).toBe(6123);
    expect(m[kMin]).toBeCloseTo(-1.81, 2);
    expect(t[kMin]).toBe(285);
    expect(tt[kMin]).toBeCloseTo(-6.12, 1);
    expect(m[kMax]).toBeCloseTo(2.29, 2);
    expect(t[kMax]).toBe(543);
    expect(tt[kMax]).toBeCloseTo(6.64, 1);
    expect(tc.meanRt.map((x) => Math.round(x))).toEqual([351, 414, 500]);
    expect(tc.observed.map(pk)).toEqual(['15.06 µV at 332 ms', '15.54 µV at 395 ms', '14.08 µV at 402 ms']);
    expect(g.designs.length).toBe(34);
  });
});

import { analyseSubject, decodeOverlap, simulateOverlap, type OverlapMeta } from '../../../components/demos/glm/overlapData';
import ofx from './fixtures/glm_overlap_mne.json';

const ometa = JSON.parse(readFileSync(resolve(dir, 'glm_overlap_p3.json'), 'utf8')) as OverlapMeta;
const obuf = readFileSync(resolve(dir, 'glm_overlap_p3.bin'));
const od = decodeOverlap(ometa, new Int16Array(obuf.buffer, obuf.byteOffset, obuf.byteLength / 2));

describe('overlap correction on the continuous ERP CORE P3 data', () => {
  const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
    return m;
  };
  it('reproduces MNE’s linear_regression_raw for every shipped participant (default settings)', () => {
    od.meta.shipped.forEach((s, i) => {
      const r = analyseSubject(od, i, { rejectPz: od.meta.group_settings.reject_pz_uv, rejectVeog: null });
      const g = od.meta.group.find((x) => x.subject === s.subject)!;
      for (const k of ['rare', 'frequent', 'resp'] as const) {
        expect(maxDiff(r.dec[k], g.dec[k])).toBeLessThan(0.03); // data quantized to 0.02 µV
        expect(maxDiff(r.avg[k], g.avg[k])).toBeLessThan(0.02);
        expect(r.n[k]).toBe(g.n[k]);
      }
      expect(r.pctRejected).toBeCloseTo(g.pct_rejected, 0);
    });
  });
  it('and with VEOG rejection (fixture)', () => {
    const i = od.meta.shipped.findIndex((s) => s.subject === ofx.subject);
    const r = analyseSubject(od, i, { rejectPz: ofx.reject_pz_uv, rejectVeog: ofx.reject_veog_uv });
    for (const k of ['rare', 'frequent', 'resp'] as const) expect(maxDiff(r.dec[k], (ofx.dec as Record<string, number[]>)[k])).toBeLessThan(0.03);
  });
  it('simulation: jittered SOAs are recovered, fixed short SOAs inflate noise', () => {
    const base = { soaMs: 500, noiseUv: 2, nEvents: 300, seed: 3 };
    const jit = simulateOverlap({ ...base, jitterMs: 400 }, false);
    const fixed = simulateOverlap({ ...base, jitterMs: 0 }, false);
    const quiet = simulateOverlap({ ...base, jitterMs: 400, noiseUv: 0 }, false);
    expect(quiet.rmsDec).toBeLessThan(1e-9);
    expect(jit.rmsDec).toBeLessThan(jit.rmsAvg);
    expect(fixed.varianceInflation).toBeGreaterThan(5 * jit.varianceInflation);
  });
});
