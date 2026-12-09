/**
 * Group spectra in absolute frequency vs aligned to each participant's individual alpha frequency
 * (real resting-state EEG, mean of O1 and O2, 20 participants), with fixed or IAF-anchored bands.
 */
import { useEffect, useMemo, useState } from 'react';
import { welch } from '../../../lib/dsp/spectrum';
import { loadEegbciRest, type EegbciRestData, type RestCondition } from '../../../lib/data/eegbciRest';
import { LinePlot, Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { IAF_BANDS, estimateIaf, interp } from './baDsp';
import { alignedCode } from './code/bandsAlpha';

type Axis = 'absolute' | 'aligned';
type Estimator = 'paf' | 'cog';

const OFFSETS = Array.from({ length: 89 }, (_, i) => -6 + i * 0.25); // -6 ... +16 Hz

/** Group peak inside a search window, and the width of the contiguous region within 3 dB of it. */
function width3dB(x: number[], y: number[], win: [number, number]): { peak: number; at: number; width: number } {
  let k = -1;
  x.forEach((v, i) => v >= win[0] && v <= win[1] && (k < 0 || y[i] > y[k]) && (k = i));
  let lo = k;
  let hi = k;
  while (lo > 0 && y[lo - 1] >= y[k] - 3) lo--;
  while (hi < y.length - 1 && y[hi + 1] >= y[k] - 3) hi++;
  return { peak: y[k], at: x[k], width: x[hi] - x[lo] };
}

export default function BAAlignedSpectra() {
  const [data, setData] = useState<EegbciRestData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cond, setCond] = useState<RestCondition>('closed');
  const [axis, setAxis] = useState<Axis>('absolute');
  const [estimator, setEstimator] = useState<Estimator>('paf');

  useEffect(() => {
    loadEegbciRest().then(setData, (e: Error) => setError(e.message));
  }, []);

  const spectra = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const n = 4 * sfreq;
    const out = {} as Record<RestCondition, { freqs: number[]; db: number[][]; paf: number[]; cog: number[] }>;
    for (const c of ['open', 'closed'] as RestCondition[]) {
      let freqs: Float64Array | null = null;
      const db: number[][] = [];
      const paf: number[] = [];
      const cog: number[] = [];
      data.meta.subjects.forEach((_, s) => {
        const a = welch(data.data[c][s].O1, sfreq, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hann', fmin: 1, fmax: 40 });
        const b = welch(data.data[c][s].O2, sfreq, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hann', fmin: 1, fmax: 40 });
        freqs = a.freqs;
        const p = Float64Array.from(a.psd, (v, k) => (v + b.psd[k]) / 2);
        const est = estimateIaf(freqs, p, [7, 14]);
        db.push(Array.from(p, (v) => 10 * Math.log10(v)));
        paf.push(est.hasPeak ? est.paf : NaN);
        cog.push(est.cog);
      });
      out[c] = { freqs: Array.from(freqs!), db, paf, cog };
    }
    return out;
  }, [data]);

  const res = useMemo(() => {
    if (!spectra) return null;
    const s = spectra[cond];
    const iafs = estimator === 'paf' ? s.paf : s.cog;
    let x: number[];
    let curves: number[][];
    if (axis === 'absolute') {
      const keep = s.freqs.map((f, k) => (f <= 30 ? k : -1)).filter((k) => k >= 0);
      x = keep.map((k) => s.freqs[k]);
      curves = s.db.map((d) => keep.map((k) => d[k]));
    } else {
      x = OFFSETS;
      curves = s.db.flatMap((d, i) => (Number.isFinite(iafs[i]) ? [OFFSETS.map((o) => interp(s.freqs, d, iafs[i] + o))] : []));
    }
    const mean = x.map((_, j) => curves.reduce((acc, c) => acc + c[j], 0) / curves.length);
    const finite = iafs.filter(Number.isFinite);
    return { x, curves, mean, n: curves.length, ...width3dB(x, mean, axis === 'absolute' ? [6, 15] : [-3, 3]), iafMean: finite.reduce((a, b) => a + b, 0) / finite.length };
  }, [spectra, cond, axis, estimator]);

  const code = <CodeBlock code={alignedCode({ cond, aligned: axis === 'aligned', estimator })} />;

  const controls = (
    <div className="demo-controls">
      <Segmented<RestCondition>
        label="Recording"
        value={cond}
        onChange={setCond}
        options={[
          { value: 'closed', label: 'Eyes closed' },
          { value: 'open', label: 'Eyes open' },
        ]}
      />
      <Segmented<Axis>
        label="Frequency axis"
        value={axis}
        onChange={setAxis}
        options={[
          { value: 'absolute', label: 'Absolute (Hz)' },
          { value: 'aligned', label: 'Relative to each IAF' },
        ]}
      />
      <Segmented<Estimator>
        label="IAF estimate"
        value={estimator}
        onChange={setEstimator}
        options={[
          { value: 'paf', label: 'Peak (PAF)' },
          { value: 'cog', label: 'Centre of gravity' },
        ]}
      />
    </div>
  );

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the data…</p>
        {code}
      </div>
    );

  const aligned = axis === 'aligned';
  const muted = 'var(--text-muted)';
  const spans = aligned
    ? [
        { x0: IAF_BANDS.theta[0], x1: IAF_BANDS.theta[1], label: 'theta', color: 'var(--c-decide)' },
        { x0: IAF_BANDS.lowerAlpha[0], x1: IAF_BANDS.lowerAlpha[1], label: 'lower α', color: 'var(--accent)' },
        { x0: IAF_BANDS.upperAlpha[0], x1: IAF_BANDS.upperAlpha[1], label: 'upper α', color: 'var(--c-pitfall)' },
      ]
    : [
        { x0: 4, x1: 8, label: 'theta', color: 'var(--c-decide)' },
        { x0: 8, x1: 13, label: 'alpha', color: 'var(--accent)' },
      ];
  const all = res.curves.flat().filter(Number.isFinite);
  const yDomain: [number, number] = [Math.floor(Math.min(...all) / 5) * 5, Math.ceil(Math.max(...all) / 5) * 5];

  return (
    <div>
      {controls}
      <div className="demo-panel-title">
        {cond === 'closed' ? 'Eyes closed' : 'Eyes open'}, mean of O1 and O2: {res.n} participants{aligned ? `, aligned to each ${estimator === 'paf' ? 'PAF' : 'CoG'}` : ''}
      </div>
      <LinePlot
        x={res.x}
        xDomain={aligned ? [-6, 16] : [1, 30]}
        yDomain={yDomain}
        height={300}
        xLabel={aligned ? 'Frequency relative to the IAF (Hz)' : 'Frequency (Hz)'}
        yLabel="dB re 1 µV²/Hz"
        spans={spans}
        series={[...res.curves.map((y) => ({ y, color: 'color-mix(in srgb, var(--text-muted) 35%, transparent)' })), { y: res.mean, color: 'var(--text)' }]}
        vlines={aligned ? [{ x: 0, label: 'IAF', color: muted }] : []}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: muted }}>individual spectra</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>group mean (of the dB spectra)</span>
      </div>
      <div className="demo-readout">
        <span>
          group peak <b>{fmt(res.peak, 3)}</b> dB at <b>{aligned ? `IAF ${res.at >= 0 ? '+' : '−'}${fmt(Math.abs(res.at), 2)}` : fmt(res.at, 3)}</b> Hz
        </span>
        <span>
          width within 3 dB of the peak <b>{fmt(res.width, 2)}</b> Hz
        </span>
        <span>
          mean IAF ({estimator === 'paf' ? 'PAF' : 'CoG'}) <b>{fmt(res.iafMean, 3)}</b> Hz
        </span>
        {estimator === 'paf' && res.n < 20 && aligned && (
          <span>
            <b>{20 - res.n}</b> without a peak in 7–14 Hz left out
          </span>
        )}
      </div>
      {code}
    </div>
  );
}
