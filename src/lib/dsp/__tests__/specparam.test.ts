import { describe, expect, it } from 'vitest';
import fx from './fixtures/specparam_ref.json';
import { aperiodicCurve, gaussians, specparam } from '../specparam';

describe('specparam port', () => {
  it('gives the same answer as the specparam package on a noise-free spectrum', () => {
    // Package values (specparam 2.0.0rc7) for this spectrum; both are slightly off the generating
    // parameters (offset 1.5, exponent 1.8) because peaks are fitted relative to the robust initial fit.
    const freqs = Array.from({ length: 79 }, (_, i) => 2 + 0.5 * i);
    const ap = aperiodicCurve(freqs, 1.5, 0, 1.8, 'fixed');
    const pk = gaussians(freqs, [10, 0.8, 1.2, 22, 0.3, 2]);
    const r = specparam(freqs, ap.map((v, i) => v + pk[i]), { peakWidthLimits: [1, 8] });
    expect(r.aperiodic.offset).toBeCloseTo(1.50763663, 5);
    expect(r.aperiodic.exponent).toBeCloseTo(1.80250151, 5);
    expect(r.peaks[0].cf).toBeCloseTo(10.00163073, 4);
    expect(r.peaks[0].pw).toBeCloseTo(0.79116449, 4);
    expect(r.peaks[0].bw).toBeCloseTo(2.34820376, 4);
    expect(r.peaks[1].cf).toBeCloseTo(22.00525802, 4);
    expect(r.peaks[1].bw).toBeCloseTo(3.82222453, 3);
  });

  for (const c of fx.cases) {
    it(`agrees with the specparam package: ${c.name}`, () => {
      const s = c.settings as { peak_width_limits?: [number, number]; max_n_peaks?: number; min_peak_height?: number; aperiodic_mode: 'fixed' | 'knee' };
      const r = specparam(c.freqs, c.power, { peakWidthLimits: s.peak_width_limits, maxNPeaks: s.max_n_peaks, minPeakHeight: s.min_peak_height, aperiodicMode: s.aperiodic_mode });
      const expPy = c.aperiodic[c.aperiodic.length - 1];
      expect(Math.abs(r.aperiodic.exponent - expPy)).toBeLessThan(0.05);
      expect(Math.abs(r.aperiodic.offset - c.aperiodic[0])).toBeLessThan(0.06);
      expect(r.peaks.length).toBe(c.peaks.length);
      expect(Math.abs(r.rSquared - c.r_squared)).toBeLessThan(0.002);
      // Overlapping peaks can be split differently by the two optimizers (the split is not
      // well determined); at least half of the package's peaks have a counterpart within 0.3 Hz.
      const matched = c.peaks.filter((p) => r.peaks.some((q) => Math.abs(q.cf - p[0]) < 0.3)).length;
      expect(matched).toBeGreaterThanOrEqual(c.peaks.length / 2);
    });
  }
});
