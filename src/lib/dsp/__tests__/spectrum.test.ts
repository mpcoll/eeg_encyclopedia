import { describe, expect, it } from 'vitest';
import fx from './fixtures/spectrum_mne.json';
import { dft, multitaper, periodogram, welch } from '../spectrum';

function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>) {
  let peak = 0;
  for (let i = 0; i < b.length; i++) peak = Math.max(peak, Math.abs(b[i]));
  let err = 0;
  for (let i = 0; i < b.length; i++) err = Math.max(err, Math.abs(a[i] - b[i]));
  return err / peak;
}

describe('dft', () => {
  it('matches a direct DFT for a length that is not a power of two', () => {
    const n = 37;
    const x = Array.from({ length: n }, (_, i) => Math.sin(i * 0.7) + 0.3 * Math.cos(i * 2.1));
    const re = Float64Array.from(x);
    const im = new Float64Array(n);
    dft(re, im);
    for (const k of [0, 1, 5, 18, 36]) {
      let r = 0;
      let s = 0;
      for (let j = 0; j < n; j++) (r += x[j] * Math.cos((2 * Math.PI * k * j) / n)), (s -= x[j] * Math.sin((2 * Math.PI * k * j) / n));
      expect(re[k]).toBeCloseTo(r, 9);
      expect(im[k]).toBeCloseTo(s, 9);
    }
  });
});

describe('power spectra match MNE', () => {
  const x = fx.signal;
  const sf = fx.sfreq;
  const check = (got: { freqs: Float64Array; psd: Float64Array }, ref: { freqs: number[]; psd: number[] }) => {
    expect(got.freqs.length).toBe(ref.freqs.length);
    expect(maxRelErr(got.freqs, ref.freqs)).toBeLessThan(1e-12);
    expect(maxRelErr(got.psd, ref.psd)).toBeLessThan(1e-9);
  };
  it('Welch, MNE defaults', () => check(welch(x, sf), fx.welch_default));
  it('Welch, Hann, overlap, median', () =>
    check(welch(x, sf, { nFft: 200, nPerSeg: 150, nOverlap: 75, window: 'hann', average: 'median' }), fx.welch_hann_median));
  it('periodogram', () => check(periodogram(x, sf), fx.periodogram_boxcar));
  it('multitaper, 2 Hz bandwidth', () => check(multitaper(x, sf, { bandwidth: 2 }), fx.multitaper_bw2));
  it('multitaper, default bandwidth', () => check(multitaper(x, sf), fx.multitaper_default));
});

describe('zero-padding', () => {
  it('periodogram with nFft > n interpolates the same spectrum', () => {
    const x = fx.signal.slice(0, 200);
    const a = periodogram(x, fx.sfreq);
    const b = periodogram(x, fx.sfreq, { nFft: 800 });
    expect(b.freqs.length).toBe(401);
    for (let k = 0; k < a.freqs.length; k++) expect(b.psd[4 * k]).toBeCloseTo(a.psd[k], 10);
  });
});
