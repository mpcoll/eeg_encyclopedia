import { describe, expect, it } from 'vitest';
import fx from './fixtures/compare_spectral_mne.json';
import { arPSD, enbw, lfilter, multitaperENBW, multitaperPSD, simulateAR, type ARSpec } from '../arProcess';
import { gaussian, rng } from '../random';
import { getWindow, welch } from '../spectrum';

const spec: ARSpec = { sfreq: fx.sfreq, components: fx.components, filter: fx.filter, whiteSigma: fx.white };

function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>) {
  let peak = 0;
  for (let i = 0; i < b.length; i++) peak = Math.max(peak, Math.abs(b[i]));
  let err = 0;
  for (let i = 0; i < b.length; i++) err = Math.max(err, Math.abs(a[i] - b[i]));
  return err / peak;
}

describe('AR process', () => {
  it('analytic PSD matches SciPy', () => {
    fx.f.forEach((f, i) => expect(arPSD(spec, f) / fx.psd_true[i]).toBeCloseTo(1, 9));
  });
  it('lfilter matches SciPy', () => {
    expect(maxRelErr(lfilter(fx.filter.b, fx.filter.a, fx.lfilter_in), fx.lfilter_out)).toBeLessThan(1e-12);
  });
  it('simulated signals have the analytic PSD on average', () => {
    const s: ARSpec = { sfreq: 128, components: fx.components, whiteSigma: 0.05 };
    const randn = gaussian(rng(1));
    const x = simulateAR(s, 128 * 400, randn);
    const { freqs, psd } = welch(x, 128, { nFft: 256, nOverlap: 128, window: 'hann' });
    for (const f of [3, 5, 20, 30, 40]) { // away from the narrow 10 Hz peak, which 2 s segments smooth
      const i = freqs.findIndex((v) => v >= f);
      const err = 10 * Math.log10(psd[i] / arPSD(s, freqs[i]));
      expect(Math.abs(err)).toBeLessThan(0.6);
    }
  });
});

describe('multitaper', () => {
  for (const bw of [2, 4])
    for (const adaptive of [false, true]) {
      const key = `bw${bw}_${adaptive ? 'adaptive' : 'eig'}` as keyof typeof fx.multitaper;
      it(`matches MNE, bandwidth ${bw} Hz, adaptive=${adaptive}`, () => {
        const r = multitaperPSD(fx.signal, fx.sfreq, bw, adaptive);
        expect(r.freqs.length).toBe(fx.freqs.length);
        expect(maxRelErr(r.psd, fx.multitaper[key])).toBeLessThan(1e-7);
      });
    }
});

describe('resolution', () => {
  it('ENBW of standard windows', () => {
    expect(enbw(getWindow('boxcar', 1000), 100)).toBeCloseTo(0.1, 6);
    expect(enbw(getWindow('hann', 1000), 100)).toBeCloseTo(0.15, 4);
    expect(enbw(getWindow('hamming', 1000), 100)).toBeCloseTo(0.1363, 3);
  });
  it('multitaper ENBW is close to the full bandwidth', () => {
    const v = multitaperENBW(512, 128, 2);
    expect(v).toBeGreaterThan(1.5);
    expect(v).toBeLessThan(2.5);
  });
});
