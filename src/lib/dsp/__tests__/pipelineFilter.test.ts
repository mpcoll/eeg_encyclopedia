import { describe, expect, it } from 'vitest';
import { mneFilter, mneFirKernel } from '../pipelineFilter';
import { baselineCorrect, cutEpochs, regressionBaseline } from '../epochBaseline';
import fx from './fixtures/preproc_order_mne.json';

// Reference values from MNE 1.13 (data/scripts/make_preproc_order_fixtures.py).
type Case = (typeof fx.filters)[number];

describe('MNE default FIR filter', () => {
  for (const c of fx.filters as Case[]) {
    const label = `${c.signal} ${c.l_freq ?? '–'}–${c.h_freq ?? '–'} Hz`;
    it(`kernel ${label}`, () => {
      const k = mneFirKernel(fx.sfreq, c.l_freq, c.h_freq);
      expect(k.h.length).toBe(c.kernel_length);
      expect(k.h[(k.h.length - 1) / 2]).toBeCloseTo(c.kernel_center, 10);
      expect(k.h.reduce((s, v) => s + v, 0)).toBeCloseTo(c.kernel_sum, 10);
      c.kernel_head.forEach((v, i) => expect(k.h[i]).toBeCloseTo(v, 12));
    });
    it(`output ${label}`, () => {
      const x = fx.signals[c.signal as 'long' | 'short'];
      const y = mneFilter(x, fx.sfreq, c.l_freq, c.h_freq);
      const scale = Math.max(...x.map(Math.abs));
      const tol = 1e-9 * scale;
      c.y_head.forEach((v, i) => expect(Math.abs(y[i] - v)).toBeLessThan(tol));
      const mid = Math.floor(y.length / 2);
      c.y_mid.forEach((v, i) => expect(Math.abs(y[mid + i] - v)).toBeLessThan(tol));
      c.y_tail.forEach((v, i) => expect(Math.abs(y[y.length - 10 + i] - v)).toBeLessThan(tol));
      c.y_every50.forEach((v, i) => expect(Math.abs(y[i * 50] - v)).toBeLessThan(tol));
    });
  }
});

describe('baseline correction (mne.baseline.rescale, mode="mean")', () => {
  const { times, x, cases } = fx.baseline;
  for (const [key, c] of Object.entries(cases)) {
    it(key, () => {
      const y = baselineCorrect(x, times, c.bmin, c.bmax);
      expect(x[0] - y[0]).toBeCloseTo(c.offset, 12);
    });
  }
});

describe('epoching (mne.Epochs)', () => {
  it('keeps the same events and samples', () => {
    const e = fx.epochs;
    const r = cutEpochs(e.x, fx.sfreq, e.events, e.tmin, e.tmax);
    expect(r.epochs.length).toBe(e.n_kept);
    expect(r.kept.map((k) => e.events[k])).toEqual(e.kept_first_sample);
    expect(r.times.length).toBe(e.n_times);
    expect(r.times[0]).toBeCloseTo(e.times_first, 12);
    expect(r.times[r.times.length - 1]).toBeCloseTo(e.times_last, 12);
    e.first_epoch_head.forEach((v, i) => expect(r.epochs[0][i]).toBeCloseTo(v, 12));
  });
});

describe('regression baseline', () => {
  it('recovers known coefficients', () => {
    const cond = [0, 0, 0, 0, 1, 1, 1, 1];
    const base = [1, -2, 0.5, 3, -1, 2, 0, 1.5];
    const y = cond.map((c, i) => 0.3 + 2 * c + 0.4 * base[i]);
    const r = regressionBaseline(y, cond, base);
    expect(r.effect).toBeCloseTo(2, 10);
    expect(r.slope).toBeCloseTo(0.4, 10);
    expect(r.intercept).toBeCloseTo(0.3, 10);
  });
});

describe("MNE 'edge' padding (Evoked.filter and Epochs.filter defaults)", () => {
  for (const c of (fx as unknown as { edge: { l_freq: number | null; h_freq: number | null; x: number[]; y: number[] }[] }).edge) {
    it(`${c.l_freq}-${c.h_freq} Hz`, () => {
      const y = mneFilter(c.x, fx.sfreq, c.l_freq, c.h_freq, 'edge');
      c.y.forEach((v, i) => expect(y[i]).toBeCloseTo(v, 8));
    });
  }
});
