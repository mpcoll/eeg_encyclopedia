import { describe, expect, it } from 'vitest';
import { ampPhase, fromAmpPhase, phaseRandomize, probe } from '../fourier';
import { rng } from '../random';

// Reference values from numpy.fft.rfft (one-sided amplitude |X|/n, doubled except at 0 Hz and Nyquist).
const SF = 200;
const N = 200;
const t = Array.from({ length: N }, (_, i) => i / SF);
const x = t.map((s) => Math.cos(2 * Math.PI * 6 * s + 0.3) + 0.7 * Math.cos(2 * Math.PI * 10 * s - 1.2) + 0.25 + 0.2 * Math.cos(2 * Math.PI * 100 * s));

describe('Fourier helpers match numpy.fft.rfft', () => {
  it('amplitude and phase on bins (even length)', () => {
    const { freqs, amp, phase } = ampPhase(x, SF);
    expect(freqs[10]).toBeCloseTo(10, 12);
    expect(amp[0]).toBeCloseTo(0.25, 10);
    expect(amp[6]).toBeCloseTo(1, 10);
    expect(phase[6]).toBeCloseTo(0.3, 10);
    expect(amp[10]).toBeCloseTo(0.7, 10);
    expect(phase[10]).toBeCloseTo(-1.2, 10);
    expect(amp[100]).toBeCloseTo(0.2, 10);
  });
  it('odd length', () => {
    const y = Array.from({ length: 7 }, (_, i) => i * i - 3);
    const { amp, phase } = ampPhase(y, 1);
    const ref = [10, 14.6333406, 7.74177698, 6.15875247];
    const refPh = [0, 1.68641076, 2.33625646, 2.87917093];
    ref.forEach((v, k) => expect(amp[k]).toBeCloseTo(v, 6));
    refPh.forEach((v, k) => expect(phase[k]).toBeCloseTo(v, 6));
  });
  it('fromAmpPhase inverts ampPhase', () => {
    const { amp, phase } = ampPhase(x, SF);
    const back = fromAmpPhase(amp, phase, N);
    back.forEach((v, i) => expect(v).toBeCloseTo(x[i], 10));
  });
  it('phase randomization keeps the amplitude spectrum', () => {
    const s = phaseRandomize(x, rng(3));
    const a0 = ampPhase(x, SF).amp;
    const a1 = ampPhase(s, SF).amp;
    a0.forEach((v, k) => expect(a1[k]).toBeCloseTo(v, 10));
  });
  it('probe gives the Fourier coefficient on a bin', () => {
    const p = probe(x, SF, 10);
    expect(p.amp).toBeCloseTo(0.7, 10);
    expect(p.phase).toBeCloseTo(-1.2, 10);
  });
});
