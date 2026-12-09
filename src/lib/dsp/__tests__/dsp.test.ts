import { describe, expect, it } from 'vitest';
import fixture from './fixtures/morlet_mne.json';
import { fft, ifft } from '../fft';
import { fwhmTime, morlet, nCyclesFor } from '../morlet';
import { tfrMorlet } from '../tfr';
import { simulateTrials } from '../simulate';

function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>) {
  let peak = 0;
  for (let i = 0; i < b.length; i++) peak = Math.max(peak, Math.abs(b[i]));
  let err = 0;
  for (let i = 0; i < b.length; i++) err = Math.max(err, Math.abs(a[i] - b[i]));
  return err / peak;
}

describe('fft', () => {
  it('round-trips', () => {
    const re = Float64Array.from({ length: 64 }, (_, i) => Math.sin(i) + i * 0.01);
    const im = new Float64Array(64);
    const orig = re.slice();
    fft(re, im);
    ifft(re, im);
    expect(maxRelErr(re, orig)).toBeLessThan(1e-12);
  });

  it('finds a pure tone at the right bin', () => {
    const n = 128;
    const re = Float64Array.from({ length: n }, (_, i) => Math.cos((2 * Math.PI * 5 * i) / n));
    const im = new Float64Array(n);
    fft(re, im);
    const mags = Array.from(re, (r, k) => Math.hypot(r, im[k]));
    expect(mags.indexOf(Math.max(...mags.slice(0, n / 2)))).toBe(5);
  });
});

describe('Morlet wavelets match MNE-Python', () => {
  it('wavelet samples', () => {
    const w = morlet(fixture.sfreq, 10, 5, 'mne');
    expect(w.re.length).toBe(fixture.wavelet_10hz_5cyc.re.length);
    expect(maxRelErr(w.re, fixture.wavelet_10hz_5cyc.re)).toBeLessThan(1e-10);
    expect(maxRelErr(w.im, fixture.wavelet_10hz_5cyc.im)).toBeLessThan(1e-10);
  });

  it('zero-mean wavelet', () => {
    const w = morlet(fixture.sfreq, 4, 2, 'mne', true);
    expect(maxRelErr(w.re, fixture.wavelet_4hz_2cyc_zero_mean.re)).toBeLessThan(1e-10);
    expect(maxRelErr(w.im, fixture.wavelet_4hz_2cyc_zero_mean.im)).toBeLessThan(1e-10);
  });

  it('FWHM', () => {
    expect(fwhmTime(10, 7)).toBeCloseTo(fixture.fwhm_10hz_7cyc, 12);
  });

  it('average power and ITC (tfr_array_morlet)', () => {
    const res = tfrMorlet(fixture.trials, {
      sfreq: fixture.sfreq,
      freqs: fixture.freqs,
      nCycles: fixture.n_cycles,
      norm: 'mne',
      zeroMean: false, // fixture made with mne.time_frequency.morlet defaults
      itc: true,
    });
    fixture.freqs.forEach((_, fi) => {
      expect(maxRelErr(res.power[fi], fixture.power[fi])).toBeLessThan(1e-9);
      expect(maxRelErr(res.itc![fi], fixture.itc[fi])).toBeLessThan(1e-9);
    });
  });
});

describe('amplitude normalization', () => {
  it('recovers the amplitude of a sinusoid', () => {
    const sfreq = 250;
    const { trials } = simulateTrials({
      sfreq, tmin: 0, tmax: 4, nTrials: 1, noise: 0,
      bursts: [{ freq: 12, center: 2, fwhm: 1000, amplitude: 3, phaseLocked: true }],
    });
    const res = tfrMorlet(trials, { sfreq, freqs: [12], nCycles: 7, norm: 'amplitude' });
    const mid = Math.floor(trials[0].length / 2);
    expect(Math.sqrt(res.power[0][mid])).toBeCloseTo(3, 2);
  });
});

describe('n_cycles strategies', () => {
  it('ramp spans nMin..nMax', () => {
    const n = nCyclesFor({ mode: 'ramp', nMin: 3, nMax: 10 }, [4, 8, 16, 32]);
    expect(n[0]).toBeCloseTo(3);
    expect(n[3]).toBeCloseTo(10);
  });
  it('proportional gives constant temporal FWHM', () => {
    const freqs = [4, 10, 40];
    const n = nCyclesFor({ mode: 'proportional', divisor: 2 }, freqs);
    const widths = freqs.map((f, i) => fwhmTime(f, n[i]));
    expect(widths[0]).toBeCloseTo(widths[2], 12);
  });
});

describe('padding', () => {
  it('reflect padding keeps a stationary sinusoid flat at the edges', () => {
    const sfreq = 200;
    const { trials } = simulateTrials({
      sfreq, tmin: 0, tmax: 2, nTrials: 1, noise: 0,
      bursts: [{ freq: 10, center: 1, fwhm: 1000, amplitude: 1, phaseLocked: true }],
    });
    const zero = tfrMorlet(trials, { sfreq, freqs: [10], nCycles: 7, norm: 'amplitude' });
    const refl = tfrMorlet(trials, { sfreq, freqs: [10], nCycles: 7, norm: 'amplitude', pad: 'reflect' });
    expect(Math.sqrt(zero.power[0][0])).toBeLessThan(0.6); // zero-padding halves the edge estimate
    expect(Math.sqrt(refl.power[0][0])).toBeGreaterThan(0.9);
    expect(refl.power[0].length).toBe(trials[0].length);
  });
});

describe('baseline', () => {
  it('dB is 0 in the baseline for constant power', async () => {
    const { applyBaseline } = await import('../baseline');
    const out = applyBaseline([Float64Array.from([2, 2, 2, 4])], [0, 1, 2, 3], [0, 2], 'db');
    expect(out[0][0]).toBeCloseTo(0);
    expect(out[0][3]).toBeCloseTo(10 * Math.log10(2));
  });
});
