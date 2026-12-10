import { describe, expect, it } from 'vitest';
import { decimate, roundHalfEven, firGain, firwinKaiser, kaiser, polyphaseFilter, resampleFFT, resamplePoly } from '../resample';
import fx from './fixtures/resample_mne.json';

const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

describe('Kaiser FIR design matches scipy.signal.firwin', () => {
  it('window and filter', () => {
    expect(maxAbsDiff(kaiser(9, 5), fx.kaiser_9_5)).toBeLessThan(1e-12);
    expect(maxAbsDiff(firwinKaiser(41, 0.5, 5), fx.firwin_41_0p5_kaiser5)).toBeLessThan(1e-12);
  });
});

describe('resampling matches SciPy and MNE', () => {
  const x = fx.x;
  for (const c of fx.cases) {
    it(`polyphase ${c.up}/${c.down}`, () => {
      expect(maxAbsDiff(resamplePoly(x, c.up, c.down), c.scipy_poly_constant)).toBeLessThan(1e-9);
      // MNE derives up/down from the output and input lengths
      const finalLen = Math.max(roundHalfEven((c.up / c.down) * x.length), 1);
      expect(maxAbsDiff(resamplePoly(x, finalLen, x.length, { mode: 'reflect' }), c.mne_poly_raw)).toBeLessThan(1e-9);
      expect(maxAbsDiff(resamplePoly(x, finalLen, x.length, { mode: 'edge' }), c.mne_poly_edge)).toBeLessThan(1e-9);
    });
    it(`fft ${c.up}/${c.down}`, () => {
      expect(maxAbsDiff(resampleFFT(x, c.up, c.down), c.mne_fft_raw)).toBeLessThan(1e-9);
      expect(maxAbsDiff(resampleFFT(x, c.up, c.down, { pad: 'edge' }), c.mne_fft_edge)).toBeLessThan(1e-9);
      expect(maxAbsDiff(resampleFFT(x, c.up, c.down, { npad: 0 }), c.mne_fft_npad0)).toBeLessThan(1e-9);
    });
  }
});

describe('basic properties', () => {
  it('decimation keeps every k-th sample', () => {
    expect(Array.from(decimate([0, 1, 2, 3, 4, 5, 6], 3))).toEqual([0, 3, 6]);
  });
  it('the polyphase filter passes low and blocks high frequencies', () => {
    const h = polyphaseFilter(1, 4); // at the original rate, new Nyquist = 1/8 of fs
    expect(firGain(h, 1, 0)).toBeCloseTo(1, 6);
    expect(firGain(h, 1, 0.05)).toBeGreaterThan(0.99);
    expect(firGain(h, 1, 0.2)).toBeLessThan(1e-3);
  });
});
