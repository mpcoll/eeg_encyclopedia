import { describe, expect, it } from 'vitest';
import {
  area,
  fractionalAreaLatency,
  fractionalPeakLatency,
  jackknifeT,
  leaveOneOut,
  localPeak,
  meanAmplitude,
  peak,
  retrieveSubjectScores,
  type Polarity,
} from '../erpMeasures';
import ref from './fixtures/erp_measures.json';

// Reference values from data/scripts/make_erp_measurement_fixtures.py (MNE get_peak / crop, NumPy, SciPy).
const { times, x, cases, jackknife } = ref as unknown as {
  times: number[];
  x: number[];
  cases: (Record<string, number | null> & { t0: number; t1: number; pol: Polarity })[];
  jackknife: { d: number[]; J: number[]; t_uncorrected: number; t_corrected: number; t_direct: number; retrieved: number[] };
};

describe('ERP measures match MNE / NumPy', () => {
  for (const c of cases) {
    it(`${c.pol} component in ${c.t0}–${c.t1} s`, () => {
      const p = peak(x, times, c.t0, c.t1, c.pol);
      expect(p.amplitude).toBeCloseTo(c.peak_amplitude as number, 10);
      expect(p.latency).toBeCloseTo(c.peak_latency as number, 10);
      expect(meanAmplitude(x, times, c.t0, c.t1)).toBeCloseTo(c.mean_amplitude as number, 10);
      expect(area(x, times, c.t0, c.t1, 'positive')).toBeCloseTo(c.area_positive as number, 10);
      expect(area(x, times, c.t0, c.t1, 'negative')).toBeCloseTo(c.area_negative as number, 10);
      expect(area(x, times, c.t0, c.t1, 'signed')).toBeCloseTo(c.area_signed as number, 10);
      expect(area(x, times, c.t0, c.t1, 'unsigned')).toBeCloseTo(c.area_unsigned as number, 10);
      expect(fractionalAreaLatency(x, times, c.t0, c.t1, 0.5, c.pol)).toBeCloseTo(c.fal50 as number, 10);
      expect(fractionalAreaLatency(x, times, c.t0, c.t1, 0.25, c.pol)).toBeCloseTo(c.fal25 as number, 10);
      const f = fractionalPeakLatency(x, times, c.t0, c.t1, 0.5, c.pol);
      if (c.fpl50 === null) expect(f).toBeNaN();
      else expect(f).toBeCloseTo(c.fpl50, 10);
    });
  }

  it('local peak equals the peak on a smooth waveform and rejects a window edge', () => {
    // The P3 is smooth: its local peak is the absolute peak.
    const lp = localPeak(x, times, 0.3, 0.6, 'pos');
    expect(lp?.latency).toBeCloseTo(peak(x, times, 0.3, 0.6, 'pos').latency, 10);
    // A window on the falling flank of a smooth bump: the absolute maximum is at the left edge, which
    // is not a local peak.
    const t = Array.from({ length: 101 }, (_, i) => i / 100);
    const bump = t.map((v) => Math.exp(-((v - 0.3) ** 2) / 0.02));
    expect(peak(bump, t, 0.5, 0.8, 'pos').latency).toBeCloseTo(0.5, 10);
    expect(localPeak(bump, t, 0.5, 0.8, 'pos')).toBeNull();
    expect(localPeak(bump, t, 0.1, 0.8, 'pos')?.latency).toBeCloseTo(0.3, 10);
  });
});

describe('jackknife', () => {
  it('leave-one-out means', () => {
    const rows = jackknife.d.map((v) => [v]);
    leaveOneOut(rows).forEach((r, i) => expect(r[0]).toBeCloseTo(jackknife.J[i], 12));
  });
  it('corrected t equals the direct t for a linear measure (Ulrich & Miller, 2001)', () => {
    const r = jackknifeT(jackknife.J);
    expect(r.tUncorrected).toBeCloseTo(jackknife.t_uncorrected, 9);
    expect(r.t).toBeCloseTo(jackknife.t_corrected, 9);
    expect(r.t).toBeCloseTo(jackknife.t_direct, 9);
    expect(r.df).toBe(9);
  });
  it('retrieves the single-subject scores (Smulders, 2010)', () => {
    retrieveSubjectScores(jackknife.J).forEach((v, i) => expect(v).toBeCloseTo(jackknife.d[i], 12));
  });
});
