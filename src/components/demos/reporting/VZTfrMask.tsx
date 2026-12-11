/**
 * Displaying a time-frequency map: units of the baseline correction, a colour scale centred on 0,
 * and three ways of showing which pixels pass a threshold (unmasked, masked, outlined).
 * Real data: EEG Motor Movement/Imagery, right-fist trials at C3.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import { colormaps } from '../../../lib/dsp/colormaps';
import { frequencies } from '../../../lib/dsp/morlet';
import { linearScale, niceTicks } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import { contourSegments } from './vzTopo';
import { normalizedAverage, pixelTests, trialPower, type TfUnit } from './vzTfr';
import { tfMaskCode } from './code/visualization';

const FREQS = frequencies(4, 35, 24, 'log');
const NCYC = FREQS.map((f) => Math.max(3, f / 2));
const BASE: [number, number] = [-1.5, -0.5];
const VIEW: [number, number] = [-1, 5.5];
const DECIM = 4;

type Display = 'none' | 'mask' | 'outline';
type Thresh = '05' | '001' | 'bonf';
type Limits = 'sym' | 'minmax';
type NTrials = '20' | '60' | 'all';

export default function VZTfrMask() {
  const [data, setData] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [unit, setUnit] = useState<TfUnit>('db');
  const [display, setDisplay] = useState<Display>('none');
  const [thresh, setThresh] = useState<Thresh>('bonf');
  const [limits, setLimits] = useState<Limits>('sym');
  const [nTrials, setNTrials] = useState<NTrials>('all');
  useEffect(() => {
    loadEegbci().then(setData, (e: Error) => setError(e.message));
  }, []);

  const base = useMemo(() => {
    if (!data) return null;
    const trials = data.trials.right.C3;
    const power = trialPower(trials, data.meta.sfreq, FREQS, NCYC, DECIM);
    const times = Array.from({ length: power[0][0].length }, (_, j) => data.times[j * DECIM]);
    const baseIdx = times.map((t, i) => (t >= BASE[0] && t <= BASE[1] ? i : -1)).filter((i) => i >= 0);
    const view = times.map((t, i) => (t >= VIEW[0] && t <= VIEW[1] ? i : -1)).filter((i) => i >= 0);
    return { power, times, baseIdx, view, n: trials.length };
  }, [data]);

  // The first trials in the file come from the first participants (the file is ordered by participant).
  const sub = useMemo(() => {
    if (!base) return null;
    const n = nTrials === 'all' ? base.n : Math.min(base.n, Number(nTrials));
    const power = base.power.slice(0, n);
    return { power, n, tests: pixelTests(power, base.baseIdx) };
  }, [base, nTrials]);

  const res = useMemo(() => {
    if (!base || !sub) return null;
    const avg = normalizedAverage(sub.power, base.baseIdx, unit);
    const crop = (rows: Float64Array[]) => rows.map((r) => Float64Array.from(base.view, (i) => r[i]));
    const map = crop(avg);
    const p = crop(sub.tests.p);
    const nPix = map.length * map[0].length;
    const alpha = thresh === '05' ? 0.05 : thresh === '001' ? 0.001 : 0.05 / nPix;
    const sig = p.map((r) => Array.from(r, (v) => v < alpha));
    let lo = Infinity;
    let hi = -Infinity;
    for (const r of map) for (const v of r) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    const a = Math.max(Math.abs(lo), Math.abs(hi));
    const nSig = sig.reduce((s, r) => s + r.filter(Boolean).length, 0);
    return { map, sig, lo, hi, vmin: limits === 'sym' ? -a : lo, vmax: limits === 'sym' ? a : hi, nSig, nPix, alpha, times: base.view.map((i) => base.times[i]) };
  }, [base, sub, unit, thresh, limits]);

  const [href, setHref] = useState('');
  useEffect(() => {
    if (!res) return;
    const nF = res.map.length;
    const nT = res.map[0].length;
    const c = document.createElement('canvas');
    c.width = nT;
    c.height = nF;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const im = ctx.createImageData(nT, nF);
    const lut = colormaps.rdbu;
    const span = res.vmax - res.vmin || 1;
    for (let f = 0; f < nF; f++)
      for (let t = 0; t < nT; t++) {
        const k = Math.max(0, Math.min(255, Math.round(((res.map[f][t] - res.vmin) / span) * 255)));
        const o = ((nF - 1 - f) * nT + t) * 4;
        let r = lut[k * 3];
        let g = lut[k * 3 + 1];
        let b = lut[k * 3 + 2];
        if (display === 'mask' && !res.sig[f][t]) {
          // Non-significant pixels: faded towards grey, as mask_style='mask' with a low mask_alpha.
          const grey = 0.299 * r + 0.587 * g + 0.114 * b;
          r = 0.25 * r + 0.75 * (0.5 * grey + 0.5 * 200);
          g = 0.25 * g + 0.75 * (0.5 * grey + 0.5 * 200);
          b = 0.25 * b + 0.75 * (0.5 * grey + 0.5 * 200);
        }
        im.data[o] = r;
        im.data[o + 1] = g;
        im.data[o + 2] = b;
        im.data[o + 3] = 255;
      }
    ctx.putImageData(im, 0, 0);
    setHref(c.toDataURL());
  }, [res, display]);

  const outline = useMemo(() => {
    if (!res || display !== 'outline') return [];
    const nF = res.map.length;
    const nT = res.map[0].length;
    // Grid with rows top = highest frequency, padded with zeros so that edges close.
    const n = Math.max(nF, nT) + 2;
    const g = new Float64Array(n * n);
    for (let f = 0; f < nF; f++) for (let t = 0; t < nT; t++) g[(nF - f) * n + (t + 1)] = res.sig[f][t] ? 1 : 0;
    return contourSegments(g, n, 0.5).map(([x1, y1, x2, y2]) => [x1 - 1, y1 - 1, x2 - 1, y2 - 1]);
  }, [res, display]);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  if (!res || !base) return <p className="demo-note">Loading the EEG Motor Movement/Imagery trials and computing single-trial power…</p>;
  const W = 640;
  const H = 300;
  const m = { top: 24, right: 80, bottom: 40, left: 52 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const nT = res.map[0].length;
  const nF = res.map.length;
  const sx = linearScale([res.times[0], res.times[nT - 1]], [m.left, m.left + pw]);
  const fy = (f: number) => {
    const a = (Math.log(f) - Math.log(FREQS[0])) / (Math.log(FREQS[nF - 1]) - Math.log(FREQS[0]));
    return m.top + ph - ph / nF / 2 - a * (ph - ph / nF);
  };
  const cellW = pw / nT;
  const cellH = ph / nF;
  const unitLabel = unit === 'db' ? 'dB' : unit === 'percent' ? '%' : 'z';
  const cbY = linearScale([res.vmin, res.vmax], [m.top + ph, m.top]);
  const lut = colormaps.rdbu;
  const zeroAt = (0 - res.vmin) / (res.vmax - res.vmin || 1);

  return (
    <div>
      <VZControls>
        <VZSeg label="Baseline correction" options={[{ value: 'db', label: 'dB (logratio)' }, { value: 'percent', label: 'Percent' }, { value: 'zscore', label: 'z-score' }]} value={unit} onChange={setUnit} />
        <VZSeg label="Colour limits" options={[{ value: 'sym', label: 'Symmetric around 0' }, { value: 'minmax', label: 'Minimum to maximum' }]} value={limits} onChange={setLimits} />
        <VZSeg wide label="Show the test" options={[{ value: 'none', label: 'Unthresholded map' }, { value: 'mask', label: 'Fade non-significant pixels' }, { value: 'outline', label: 'Outline significant pixels' }]} value={display} onChange={setDisplay} />
        <VZSeg label="Threshold" options={[{ value: '05', label: 'p < .05' }, { value: '001', label: 'p < .001' }, { value: 'bonf', label: 'Bonferroni' }]} value={thresh} onChange={setThresh} />
        <VZSeg label="Trials" options={[{ value: '20', label: 'First 20' }, { value: '60', label: 'First 60' }, { value: 'all', label: `All ${base.n}` }]} value={nTrials} onChange={setNTrials} />
      </VZControls>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Time-frequency map">
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>C3, {sub?.n} right-fist trials, power relative to −1.5 to −0.5 s</text>
        {href && <image href={href} x={m.left} y={m.top} width={pw} height={ph} preserveAspectRatio="none" />}
        <rect x={m.left} y={m.top} width={pw} height={ph} fill="none" stroke="var(--border)" />
        {outline.map(([x1, y1, x2, y2], i) => (
          <line key={i} x1={m.left + (x1 + 0.5) * cellW} y1={m.top + (y1 + 0.5) * cellH} x2={m.left + (x2 + 0.5) * cellW} y2={m.top + (y2 + 0.5) * cellH} stroke="var(--fig-ink)" strokeWidth={1.3} />
        ))}
        <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={m.top + ph} stroke="var(--fig-ink)" strokeDasharray="3 3" />
        <text x={sx(0) + 3} y={m.top + 11} className="tick">cue</text>
        {niceTicks(res.times[0], res.times[nT - 1], 7).map((v) => (
          <text key={v} x={sx(v)} y={m.top + ph + 16} className="tick" textAnchor="middle">{v}</text>
        ))}
        {[4, 6, 8, 10, 15, 20, 30].map((f) => (
          <text key={f} x={m.left - 6} y={fy(f) + 4} className="tick" textAnchor="end">{f}</text>
        ))}
        <text x={m.left + pw / 2} y={H - 6} className="label" textAnchor="middle">Time (s)</text>
        <text transform={`translate(14 ${m.top + ph / 2}) rotate(-90)`} className="label" textAnchor="middle">Frequency (Hz)</text>
        <defs>
          <linearGradient id="vztf-grad" x1="0" y1="1" x2="0" y2="0">
            {Array.from({ length: 11 }, (_, i) => {
              const k = Math.round((i / 10) * 255);
              return <stop key={i} offset={i / 10} stopColor={`rgb(${lut[k * 3]},${lut[k * 3 + 1]},${lut[k * 3 + 2]})`} />;
            })}
          </linearGradient>
        </defs>
        <rect x={W - m.right + 14} y={m.top} width={11} height={ph} fill="url(#vztf-grad)" stroke="var(--border)" />
        {niceTicks(res.vmin, res.vmax, 5).map((v) => (
          <text key={v} x={W - m.right + 29} y={cbY(v) + 4} className="tick">{v}</text>
        ))}
        {limits === 'minmax' && <line x1={W - m.right + 10} x2={W - m.right + 29} y1={m.top + ph * (1 - zeroAt)} y2={m.top + ph * (1 - zeroAt)} stroke="var(--fig-ink)" />}
        <text x={W - m.right + 20} y={m.top - 6} className="tick" textAnchor="middle">{unitLabel}</text>
      </svg>
      <div className="demo-readout">
        <span>
          Range {res.lo.toFixed(1)} to {res.hi.toFixed(1)} {unitLabel} · {res.nSig} of {res.nPix} pixels below p = {res.alpha < 0.001 ? res.alpha.toExponential(1) : res.alpha} ({((100 * res.nSig) / res.nPix).toFixed(0)}%)
          {limits === 'minmax' ? ` · the white middle of the colour bar is ${((res.vmin + res.vmax) / 2).toFixed(1)} ${unitLabel}, not 0 (black tick)` : ''}
        </span>
      </div>
      <p className="demo-note">
        Real data: {base.n} trials of cued right-fist movement (cue at 0 s) from 10 participants of the EEG Motor Movement/Imagery dataset, channel C3
        (average reference, 80 Hz), Morlet wavelets 4–35 Hz with n_cycles = f/2 (at least 3). The file lists the trials participant by participant, so the
        first 20 come from participant 1 and the first 60 from participants 1–3. Test: for each pixel, a one-sample t-test across trials of each trial’s
        change in dB from its own baseline mean. Trials are pooled across participants, so this is a test for display, not a group-level inference;
        Bonferroni divides 0.05 by the {res.nPix} pixels shown.
      </p>
      <CodeBlock code={tfMaskCode({ unit, display, thresh, limits, nTrials })} title="MNE-Python: AverageTFR.plot with a mask" />
    </div>
  );
}
