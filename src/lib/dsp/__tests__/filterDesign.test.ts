import { describe, expect, it } from 'vitest';
import fx from './fixtures/filter_mne.json';
import {
  butterSos,
  firFilter,
  iirFilter,
  estimateRingingSamples,
  minimumPhase,
  mneFir,
  mneNotch,
  sosResponse,
  type FirWindow,
} from '../filterDesign';

interface Summary {
  n: number;
  sum: number;
  full: number[] | null;
  head: number[];
  center: number[];
}

function compareSummary(h: Float64Array, ref: Summary, tol = 1e-9) {
  expect(h.length).toBe(ref.n);
  let s = 0;
  for (const v of h) s += v;
  expect(Math.abs(s - ref.sum)).toBeLessThan(Math.max(5e-9, tol));
  if (ref.full) ref.full.forEach((v, i) => expect(Math.abs(h[i] - v)).toBeLessThan(tol));
  ref.head.forEach((v, i) => expect(Math.abs(h[i] - v)).toBeLessThan(tol));
  const c = Math.floor(h.length / 2);
  const c0 = Math.max(c - 50, 0);
  ref.center.forEach((v, i) => expect(Math.abs(h[c0 + i] - v)).toBeLessThan(tol));
}

const maxAbs = (a: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
};

describe('MNE FIR design', () => {
  for (const c of fx.fir) {
    const s = c.spec as { sfreq: number; l_freq: number | null; h_freq: number | null; h_trans_bandwidth?: number; fir_window?: FirWindow };
    it(`matches mne.filter.create_filter ${JSON.stringify(s)}`, () => {
      const d = mneFir({ sfreq: s.sfreq, lFreq: s.l_freq, hFreq: s.h_freq, hTrans: s.h_trans_bandwidth ?? 'auto', window: s.fir_window ?? 'hamming' });
      compareSummary(d.h, c as Summary);
    });
  }
  for (const c of fx.notch) {
    it(`matches mne.filter.notch_filter at ${c.freqs} Hz (sfreq ${c.sfreq})`, () => {
      const d = mneNotch(c.sfreq, c.freqs);
      compareSummary(d.h, c as Summary, 1e-8);
    });
  }
});

describe('minimum phase', () => {
  for (const c of fx.minimum_phase) {
    const s = c.spec as { sfreq: number; l_freq: number | null; h_freq: number | null };
    it(`matches MNE phase='minimum' ${JSON.stringify(s)}`, () => {
      const lin = mneFir({ sfreq: s.sfreq, lFreq: s.l_freq, hFreq: s.h_freq });
      // The homomorphic method takes the log of |H|, which is ~1e-17 at the zeros of a high-pass
      // filter: round-off there differs between FFT implementations (SciPy's included), so
      // high-pass minimum-phase filters agree to ~2e-5 only.
      compareSummary(minimumPhase(lin.h), c as Summary, s.l_freq != null ? 5e-5 : 1e-7);
    });
  }
});

describe('Butterworth', () => {
  for (const c of fx.iir) {
    it(`matches scipy.signal.butter(${c.order}, ${c.wn_hz} Hz, ${c.btype}) and MNE padlen`, () => {
      const sos = butterSos(c.order, c.wn_hz / (c.sfreq / 2), c.btype as 'lowpass' | 'highpass');
      const r = sosResponse(sos, c.freqs, c.sfreq);
      c.mag.forEach((m, i) => expect(Math.abs(r.mag[i] - m)).toBeLessThan(1e-9 + 1e-7 * m));
      // phase: compare wrapped difference
      c.phase.forEach((p, i) => {
        if (c.mag[i] < 1e-6) return;
        const d = Math.atan2(Math.sin(r.phase[i] - p), Math.cos(r.phase[i] - p));
        expect(Math.abs(d)).toBeLessThan(1e-6);
      });
      expect(estimateRingingSamples(sos)).toBe(c.padlen);
    });
  }
});

describe('filtering a signal as mne.filter.filter_data does', () => {
  const x = fx.x;
  for (const c of fx.apply) {
    const s = c.spec as { l_freq: number | null; h_freq: number | null; method: 'fir' | 'iir'; phase: string };
    it(JSON.stringify(s), () => {
      let y: Float64Array;
      if (s.method === 'fir') {
        const d = mneFir({ sfreq: fx.sfreq, lFreq: s.l_freq, hFreq: s.h_freq });
        const h = s.phase === 'minimum' ? minimumPhase(d.h) : d.h;
        y = firFilter(h, x, s.phase as 'zero' | 'minimum');
      } else {
        const sos = butterSos(4, ((s.l_freq ?? s.h_freq) as number) / (fx.sfreq / 2), s.l_freq != null ? 'highpass' : 'lowpass');
        y = iirFilter(sos, x, s.phase as 'zero' | 'forward');
      }
      const ref = c.y;
      const err = maxAbs(y.map((v, i) => v - ref[i]));
      // minimum-phase high-pass: see the round-off note above
      const rel = s.phase === 'minimum' && s.l_freq != null ? 2e-3 : 1e-6;
      expect(err).toBeLessThan(rel * Math.max(1, maxAbs(ref)));
    });
  }
  it('notch at 60 Hz', () => {
    const d = mneNotch(fx.sfreq, [60]);
    const y = firFilter(d.h, x, 'zero');
    const err = maxAbs(y.map((v, i) => v - fx.notch_apply[i]));
    expect(err).toBeLessThan(1e-6 * maxAbs(fx.notch_apply));
  });
});
