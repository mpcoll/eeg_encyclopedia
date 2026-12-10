/**
 * Resampling real ERP CORE N170 epochs (PO8, 256 Hz) with MNE's three options: keeping every k-th
 * sample (decim, no filter), FFT resampling (the default of Epochs.resample) and polyphase resampling.
 * Top: the participant's average for faces, before and after. Bottom: the mean single-trial spectrum.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { decimate, resampleFFT, resamplePoly, roundHalfEven } from '../../../lib/dsp/resample';
import { getWindow } from '../../../lib/dsp/spectrum';
import { dft } from '../../../lib/dsp/spectrum';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { erpResampleCode } from './code/resampling';

export type RSMethod = 'decim' | 'fft' | 'polyphase';
const FACTORS = [2, 3, 4];
const SFREQ = 256;
const N170_WIN: [number, number] = [0.11, 0.15]; // the authors' N170 measurement window
export const RS_DEFAULT_SUBJECT = 4; // ERP CORE participant number

/** Resample one epoch as MNE does (Epochs.decimate / Epochs.resample with pad="edge"). */
export function resampleEpoch(x: Float64Array, factor: number, method: RSMethod, i0: number): Float64Array {
  if (method === 'decim') return decimate(x, factor, i0 % factor);
  const finalLen = Math.max(roundHalfEven(x.length / factor), 1);
  if (method === 'fft') return resampleFFT(x, 1, factor, { pad: 'edge' });
  return resamplePoly(x, finalLen, x.length, { mode: 'edge' });
}

/** Periodogram (Hann window, normalized like MNE's psd_array_welch) of one epoch, µV²/Hz. */
function periodogram(x: Float64Array, fs: number): Float64Array {
  const n = x.length;
  const w = getWindow('hann', n);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  let wss = 0;
  for (let i = 0; i < n; i++) {
    re[i] = (x[i] - mean) * w[i];
    wss += w[i] * w[i];
  }
  dft(re, im);
  const m = Math.floor(n / 2) + 1;
  const p = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    p[k] = (re[k] * re[k] + im[k] * im[k]) / (fs * wss);
    if (k > 0 && !(n % 2 === 0 && k === m - 1)) p[k] *= 2;
  }
  return p;
}

export default function RSErpRealData() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('n170').then(setData, (e) => setError(String(e?.message ?? e)));
  }, []);
  const [sIdx, setSIdx] = useState<number | null>(null);
  const [fIdx, setFIdx] = useState(2);
  const [method, setMethod] = useState<RSMethod>('decim');
  const factor = FACTORS[fIdx];
  const fsNew = SFREQ / factor;

  useEffect(() => {
    if (data && sIdx === null) setSIdx(Math.max(0, data.subjects.findIndex((s) => s.subject === RS_DEFAULT_SUBJECT)));
  }, [data, sIdx]);

  const result = useMemo(() => {
    if (!data || sIdx === null) return null;
    const subj = data.subjects[sIdx];
    const times = Array.from(data.times);
    const i0 = times.findIndex((t) => Math.abs(t) < 1e-9);
    const keep = (cond: string) => subj.trials[cond].filter((_, k) => !subj.flagged[cond][k]);
    const faces = keep('faces');
    const all = [...faces, ...keep('cars')];
    const rs = (x: Float64Array) => resampleEpoch(x, factor, method, i0);
    const avg = (xs: Float64Array[]) => {
      const out = new Float64Array(xs[0].length);
      for (const x of xs) for (let i = 0; i < x.length; i++) out[i] += x[i] / xs.length;
      return out;
    };
    const avgOrig = avg(faces);
    const avgNew = avg(faces.map(rs));
    const tNew =
      method === 'decim'
        ? Array.from(avgNew, (_, j) => times[(i0 % factor) + j * factor])
        : Array.from(avgNew, (_, j) => times[0] + j / fsNew);
    const peak = (x: ArrayLike<number>, t: number[]) => {
      let best = -1;
      for (let i = 0; i < t.length; i++) if (t[i] >= N170_WIN[0] - 1e-9 && t[i] <= N170_WIN[1] + 1e-9 && (best < 0 || x[i] < x[best])) best = i;
      return best < 0 ? null : { t: t[best], v: x[best] };
    };
    // mean single-trial spectrum, faces and cars
    const meanSpec = (xs: Float64Array[], fs: number) => {
      const p = xs.map((x) => periodogram(x, fs));
      const out = new Float64Array(p[0].length);
      for (const q of p) for (let k = 0; k < q.length; k++) out[k] += q[k] / p.length;
      return out;
    };
    const specOrig = meanSpec(all, SFREQ);
    const specNew = meanSpec(all.map(rs), fsNew);
    const fOrig = Array.from(specOrig, (_, k) => (k * SFREQ) / all[0].length);
    const nNew = all.map(rs)[0].length;
    const fNew = Array.from(specNew, (_, k) => (k * fsNew) / nNew);
    // mean power between half the new Nyquist frequency and the new Nyquist frequency
    const nyq = fsNew / 2;
    const bandDb = (spec: Float64Array, f: number[]) => {
      let s = 0;
      let c = 0;
      f.forEach((fk, k) => {
        if (fk >= nyq / 2 && fk <= nyq) (s += spec[k]), c++;
      });
      return 10 * Math.log10(s / c);
    };
    const all_ = [...avgOrig, ...avgNew];
    const lo = Math.min(...all_);
    const hi = Math.max(...all_);
    const pad = 0.08 * (hi - lo);
    return {
      yDomain: [lo - pad, hi + pad] as [number, number],
      subject: subj.subject,
      nFaces: faces.length,
      nAll: all.length,
      times,
      avgOrig: Array.from(avgOrig),
      tNew,
      avgNew: Array.from(avgNew),
      peakOrig: peak(avgOrig, times),
      peakNew: peak(avgNew, tNew),
      fOrig,
      specOrig: Array.from(specOrig, (v) => 10 * Math.log10(v)),
      fNew,
      specNew: Array.from(specNew, (v) => 10 * Math.log10(v)),
      bandOrig: bandDb(specOrig, fOrig),
      bandNew: bandDb(specNew, fNew),
    };
  }, [data, sIdx, factor, method, fsNew]);

  // Across all participants: change in the N170 measures of the faces average
  const group = useMemo(() => {
    if (!data) return null;
    const times = Array.from(data.times);
    const i0 = times.findIndex((t) => Math.abs(t) < 1e-9);
    let dAmp = 0;
    let dLat = 0;
    let dMean = 0;
    for (const subj of data.subjects) {
      const faces = subj.trials.faces.filter((_, k) => !subj.flagged.faces[k]);
      const avgO = meanOf(faces);
      const avgN = meanOf(faces.map((x) => resampleEpoch(x, factor, method, i0)));
      const tN = method === 'decim' ? Array.from(avgN, (_, j) => times[(i0 % factor) + j * factor]) : Array.from(avgN, (_, j) => times[0] + j / fsNew);
      const po = peakIn(avgO, times);
      const pn = peakIn(avgN, tN);
      if (po && pn) {
        dAmp += Math.abs(pn.v - po.v);
        dLat += Math.abs(pn.t - po.t) * 1000;
      }
      dMean += Math.abs(meanIn(avgN, tN) - meanIn(avgO, times));
    }
    const n = data.subjects.length;
    return { n, dAmp: dAmp / n, dLat: dLat / n, dMean: dMean / n };
  }, [data, factor, method, fsNew]);

  const controls = (
    <div className="demo-controls">
      <Slider
        label="Participant"
        value={sIdx ?? 0}
        min={0}
        max={data ? data.subjects.length - 1 : 0}
        step={1}
        format={(i) => (data ? `${data.subjects[i].subject}` : '–')}
        onChange={setSIdx}
      />
      <Slider label="New sampling rate" value={fIdx} min={0} max={FACTORS.length - 1} step={1} format={(i) => `${fmt(SFREQ / FACTORS[i], 3)} Hz`} onChange={setFIdx} />
      <Segmented
        label="Method"
        options={[
          { value: 'decim', label: 'Every k-th' },
          { value: 'fft', label: 'FFT' },
          { value: 'polyphase', label: 'Polyphase' },
        ]}
        value={method}
        onChange={setMethod}
      />
    </div>
  );
  const code = (
    <CodeBlock
      code={erpResampleCode({ subject: result?.subject ?? RS_DEFAULT_SUBJECT, factor, method })}
      note="Downloads this participant’s ERP CORE epochs from OSF (about 8 MB) and keeps the epochs the authors did not flag, as the demo does."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!result)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE epochs…</p>
      </div>
    );
  const col = method === 'decim' ? 'var(--c-pitfall)' : 'var(--accent)';
  const pk = (p: { t: number; v: number } | null) => (p ? `${p.v.toFixed(2)} µV at ${(p.t * 1000).toFixed(1)} ms` : '–');
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <LinePlot
          width={400}
          x={result.times}
          xDomain={[-0.1, 0.3]}
          yDomain={result.yDomain}
          height={250}
          xLabel="Time (s)"
          yLabel="µV"
          title={`Participant ${result.subject}, faces (${result.nFaces} epochs), PO8`}
          spans={[{ x0: N170_WIN[0], x1: N170_WIN[1], color: 'var(--text-muted)' }]}
          series={[{ y: result.avgOrig, color: 'var(--text-muted)' }]}
          dots={result.tNew.map((x, k) => ({ x, y: result.avgNew[k], color: col }))}
        />
        <LinePlot
          width={400}
          x={result.fOrig}
          xDomain={[0, 128]}
          yDomain={[-30, 20]}
          height={250}
          xLabel="Frequency (Hz)"
          yLabel="dB re 1 µV²/Hz"
          title="Mean single-trial spectrum"
          series={[
            { y: result.specOrig, color: 'var(--text-muted)' },
            { y: result.fOrig.map((f) => (f <= fsNew / 2 + 1e-9 ? interp(result.fNew, result.specNew, f) : NaN)), color: col },
          ]}
          vlines={[{ x: fsNew / 2, label: 'new Nyquist' }]}
        />
      </div>
      <div className="demo-readout">
        <span>
          N170 peak (110–150 ms), 256 Hz: <b>{pk(result.peakOrig)}</b>
        </span>
        <span>
          at {fmt(fsNew, 3)} Hz: <b>{pk(result.peakNew)}</b> (samples every {fmt(1000 / fsNew, 3)} ms)
        </span>
        {group && (
          <span>
            all {group.n} participants, mean change: peak <b>{group.dAmp.toFixed(2)} µV</b>, <b>{group.dLat.toFixed(1)} ms</b>; mean amplitude 110–150 ms{' '}
            <b>{group.dMean.toFixed(2)} µV</b>
          </span>
        )}
        <span>
          power {fmt(fsNew / 4, 3)}–{fmt(fsNew / 2, 3)} Hz: <b>{(result.bandNew - result.bandOrig >= 0 ? '+' : '') + (result.bandNew - result.bandOrig).toFixed(1)} dB</b> vs 256 Hz
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE N170 task, the epochs of one participant that the authors kept (faces and cars, {result.nAll} in all), already downsampled by them from
        1024 to 256 Hz and not low-pass filtered. Left: the average for faces at 256 Hz (grey line) and after resampling (dots); shaded, the authors’ N170 window.
        Right: the spectrum of the single epochs, averaged; the coloured curve stops at the new Nyquist frequency.
      </p>
      {code}
    </div>
  );
}

/** Linear interpolation of y(x) at x0 (x increasing). */
function interp(x: number[], y: number[], x0: number): number {
  if (x0 <= x[0]) return y[0];
  for (let i = 1; i < x.length; i++)
    if (x[i] >= x0) {
      const a = (x0 - x[i - 1]) / (x[i] - x[i - 1]);
      return y[i - 1] * (1 - a) + y[i] * a;
    }
  return y[y.length - 1];
}

function meanOf(xs: Float64Array[]): Float64Array {
  const out = new Float64Array(xs[0].length);
  for (const x of xs) for (let i = 0; i < x.length; i++) out[i] += x[i] / xs.length;
  return out;
}

/** Most negative sample within the authors' N170 window. */
function peakIn(x: ArrayLike<number>, t: number[]): { t: number; v: number } | null {
  let best = -1;
  for (let i = 0; i < t.length; i++) if (t[i] >= N170_WIN[0] - 1e-9 && t[i] <= N170_WIN[1] + 1e-9 && (best < 0 || x[i] < x[best])) best = i;
  return best < 0 ? null : { t: t[best], v: x[best] };
}

/** Mean of the samples within the authors' N170 window. */
function meanIn(x: ArrayLike<number>, t: number[]): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < t.length; i++) if (t[i] >= N170_WIN[0] - 1e-9 && t[i] <= N170_WIN[1] + 1e-9) (s += x[i]), c++;
  return s / c;
}
