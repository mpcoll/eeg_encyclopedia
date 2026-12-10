import { describe, expect, it } from 'vitest';
import { aliasFrequency, downsample, fftLowpass, lsbSize, quantize, rms, signedAlias, sincReconstruct } from '../sampling';
import { welch } from '../spectrum';

const sine = (n: number, f: number, fs: number, ph = 0) => Float64Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * f * (i / fs) + ph));

describe('aliasing', () => {
  it('folds frequencies into [0, fs/2]', () => {
    expect(aliasFrequency(40, 50)).toBeCloseTo(10);
    expect(aliasFrequency(60, 50)).toBeCloseTo(10);
    expect(aliasFrequency(120, 125)).toBeCloseTo(5);
    expect(aliasFrequency(180, 125)).toBeCloseTo(55);
    expect(aliasFrequency(150, 200)).toBeCloseTo(50);
    expect(aliasFrequency(10, 50)).toBeCloseTo(10);
    expect(aliasFrequency(25, 50)).toBeCloseTo(25);
    expect(signedAlias(40, 50)).toBeCloseTo(-10);
  });

  it('samples of f and of its alias are identical', () => {
    const fs = 50;
    const a = sine(100, 40, fs, 0.3);
    const fa = signedAlias(40, fs);
    const b = sine(100, fa, fs, 0.3);
    for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i], 9);
  });
});

describe('downsampling', () => {
  const fs = 1000;
  const n = 4000;
  const x = Float64Array.from(sine(n, 10, fs), (v, i) => v + 0.5 * Math.sin(2 * Math.PI * 120 * (i / fs)));

  it('keeping every k-th sample aliases 120 Hz to 5 Hz at 125 Hz', () => {
    const y = downsample(x, fs, 8, false);
    expect(y.length).toBe(500);
    const p = welch(y, 125, { nFft: 500, nPerSeg: 500, window: 'hann' });
    const at = (f: number) => p.psd[Math.round(f * 4)];
    expect(at(5) / at(20)).toBeGreaterThan(1e6);
  });

  it('low-passing first removes the alias and keeps the 10 Hz component', () => {
    const y = downsample(x, fs, 8, true);
    const p = welch(y, 125, { nFft: 500, nPerSeg: 500, window: 'hann' });
    const at = (f: number) => p.psd[Math.round(f * 4)];
    expect(at(5) / at(10)).toBeLessThan(1e-12);
    expect(rms(y)).toBeCloseTo(Math.SQRT1_2, 6);
  });

  it('fftLowpass leaves a component below the cutoff untouched', () => {
    const s = sine(1000, 7, 100);
    const y = fftLowpass(s, 100, 20);
    for (let i = 0; i < s.length; i++) expect(y[i]).toBeCloseTo(s[i], 9);
  });
});

describe('quantization', () => {
  it('has the expected step, error and saturation', () => {
    expect(lsbSize(16, 5e3)).toBeCloseTo(10e3 / 65536, 9);
    const x = Float64Array.from({ length: 20000 }, (_, i) => 40 * Math.sin(i * 0.01234) + 3 * Math.sin(i * 0.377));
    const lsb = lsbSize(10, 500);
    const { y, clipped } = quantize(x, 10, 500);
    expect(clipped).toBe(0);
    const err = rms(Float64Array.from(y, (v, i) => v - x[i]));
    expect(err / (lsb / Math.sqrt(12))).toBeGreaterThan(0.95);
    expect(err / (lsb / Math.sqrt(12))).toBeLessThan(1.05);
    const sat = quantize([600, -600, 10], 10, 500);
    expect(sat.clipped).toBeCloseTo(2 / 3);
    expect(sat.y[0]).toBeCloseTo(500 - lsb);
    expect(sat.y[1]).toBeCloseTo(-500);
  });
});

describe('sinc reconstruction', () => {
  it('recovers a band-limited signal between its samples', () => {
    const fs = 25;
    const t0 = -20;
    const xs = Float64Array.from({ length: 40 * fs + 1 }, (_, n) => Math.sin(2 * Math.PI * 7 * (t0 + n / fs) + 0.4));
    const t = Float64Array.from({ length: 50 }, (_, j) => j * 0.0137);
    const y = sincReconstruct(xs, t0, fs, t);
    for (let j = 0; j < t.length; j++) expect(Math.abs(y[j] - Math.sin(2 * Math.PI * 7 * t[j] + 0.4))).toBeLessThan(0.02);
  });
});
