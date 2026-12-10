/**
 * Downsampling a real 1024 Hz recording (ERP CORE P3 task, participant 31, two channels with strong
 * 60 Hz line noise and its harmonics). Keeping every k-th sample folds each harmonic above the new
 * Nyquist frequency onto a lower frequency; Raw.resample (FFT or polyphase) removes them first.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, rereference, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { decimate, resampleFFT, resamplePoly } from '../../../lib/dsp/resample';
import { welch } from '../../../lib/dsp/spectrum';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { lineNoiseAliasCode } from './code/resampling';
import type { RSMethod } from './RSErpRealData';

const FS = 1024;
const FACTORS = [2, 4, 8];
const CHANNELS = ['C4', 'F3', 'Cz'] as const;
const HARMONICS = [60, 120, 180, 240, 300, 360, 420, 480];
const T_SHOW: [number, number] = [5, 6]; // 1 s of the excerpt for the time plot

/** Frequency at which a component at f appears after sampling at fs. */
export function aliasOf(f: number, fs: number): number {
  return Math.abs((((f + fs / 2) % fs) + fs) % fs - fs / 2);
}

/** Resample continuous data as MNE's Raw methods do (decim: every k-th sample). */
export function resampleRaw(x: Float64Array, factor: number, method: RSMethod): Float64Array {
  if (method === 'decim') return decimate(x, factor, 0);
  if (method === 'fft') return resampleFFT(x, 1, factor, { pad: 'reflect_limited' });
  return resamplePoly(x, 1, factor, { mode: 'reflect' });
}

/** Welch PSD with 2 s Hamming segments (MNE psd_array_welch with n_fft = n_per_seg = 2 s), in dB. */
function psdDb(x: Float64Array, fs: number) {
  const n = Math.round(2 * fs);
  const p = welch(x, fs, { nFft: n, nPerSeg: n, window: 'hamming' });
  return { f: Array.from(p.freqs), db: Array.from(p.psd, (v) => 10 * Math.log10(v)) };
}

const nearest = (f: number[], f0: number) => {
  let best = 0;
  for (let i = 1; i < f.length; i++) if (Math.abs(f[i] - f0) < Math.abs(f[best] - f0)) best = i;
  return best;
};

export default function RSLineNoiseAlias() {
  const [data, setData] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreRaw('hirate').then(setData, (e) => setError(String(e?.message ?? e)));
  }, []);
  const [channel, setChannel] = useState<(typeof CHANNELS)[number]>('C4');
  const [fIdx, setFIdx] = useState(2);
  const [method, setMethod] = useState<RSMethod>('decim');
  const factor = FACTORS[fIdx];
  const fsNew = FS / factor;

  const referenced = useMemo(() => (data ? rereference(data.data, data.meta.channels, 'p9p10') : null), [data]);

  const orig = useMemo(() => {
    if (!data || !referenced) return null;
    const x = referenced[data.meta.channels.indexOf(channel)];
    return { x, psd: psdDb(x, FS) };
  }, [data, referenced, channel]);

  const result = useMemo(() => {
    if (!orig) return null;
    const y = resampleRaw(orig.x, factor, method);
    const psd = psdDb(y, fsNew);
    const aliases = HARMONICS.filter((h) => h > fsNew / 2).map((h) => {
      const a = aliasOf(h, fsNew);
      const iO = nearest(orig.psd.f, a);
      const iN = nearest(psd.f, a);
      return { h, a, src: orig.psd.db[nearest(orig.psd.f, h)], excess: psd.db[iN] - orig.psd.db[iO] };
    });
    // aliases that add at least 1 dB first (largest first), then the strongest harmonics
    const key = (a: { excess: number; src: number }) => (a.excess >= 1 ? 1000 + a.excess : a.src);
    const worst = [...aliases].sort((p, q) => key(q) - key(p)).slice(0, 3);
    const i0 = Math.round(T_SHOW[0] * FS);
    const i1 = Math.round(T_SHOW[1] * FS);
    const j0 = Math.round(T_SHOW[0] * fsNew);
    const j1 = Math.round(T_SHOW[1] * fsNew);
    return {
      psd,
      aliases,
      worst,
      tO: Array.from({ length: i1 - i0 }, (_, i) => (i0 + i) / FS),
      xO: Array.from(orig.x.subarray(i0, i1)),
      tN: Array.from({ length: j1 - j0 }, (_, j) => (j0 + j) / fsNew),
      xN: Array.from(y.subarray(j0, j1)),
    };
  }, [orig, factor, method, fsNew]);

  const controls = (
    <div className="demo-controls">
      <Segmented label="Channel" options={CHANNELS.map((c) => ({ value: c, label: c }))} value={channel} onChange={setChannel} />
      <Slider label="New sampling rate" value={fIdx} min={0} max={FACTORS.length - 1} step={1} format={(i) => `${FS / FACTORS[i]} Hz`} onChange={setFIdx} />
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
      code={lineNoiseAliasCode({ channel, factor, method })}
      note="Downloads participant 31’s raw ERP CORE recording from OSF (about 67 MB) and cuts the demo’s excerpt from it."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!orig || !result)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE recording…</p>
      </div>
    );
  const col = method === 'decim' ? 'var(--c-pitfall)' : 'var(--accent)';
  const nyq = fsNew / 2;
  const sign = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1);
  const all = [...result.xO, ...result.xN];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const pad = 0.08 * (hi - lo);
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <LinePlot
          width={400}
          x={orig.psd.f}
          xDomain={[0, nyq]}
          yDomain={[-25, 30]}
          height={250}
          xLabel="Frequency (Hz)"
          yLabel="dB re 1 µV²/Hz"
          title={`${channel}: spectrum, 0 to the new Nyquist frequency`}
          series={[
            { y: orig.psd.db, color: 'var(--text-muted)' },
            { y: orig.psd.f.map((f) => (f <= nyq + 1e-9 ? result.psd.db[nearest(result.psd.f, f)] : NaN)), color: col },
          ]}
          vlines={result.worst.map((w) => ({ x: w.a, label: `${w.h}→${fmt(w.a, 3)}`, color: 'var(--c-pitfall)' }))}
        />
        <LinePlot
          width={400}
          x={result.tO}
          xDomain={T_SHOW}
          yDomain={[lo - pad, hi + pad]}
          height={250}
          xLabel="Time in the excerpt (s)"
          yLabel="µV"
          title="One second, 1024 Hz (grey) and resampled"
          series={[{ y: result.xO, color: 'var(--text-muted)' }]}
          dots={result.tN.length <= 160 ? result.tN.map((x, k) => ({ x, y: result.xN[k], color: col })) : undefined}
        />
      </div>
      <div className="demo-readout">
        {result.aliases.length === 0 ? (
          <span>no mains harmonic up to 480 Hz lies above the new Nyquist frequency</span>
        ) : (
          result.worst.map((w) => (
            <span key={w.h}>
              {w.h} Hz harmonic ({w.src.toFixed(0)} dB) lands at <b>{fmt(w.a, 3)} Hz</b>: <b>{sign(w.excess)} dB</b> vs the 1024 Hz spectrum there
            </span>
          ))
        )}
      </div>
      <p className="demo-note">
        Real data: ERP CORE P3 task, participant 31, 15 s recorded at 1024 Hz with no filter other than the amplifier’s anti-aliasing filter (half-power at 204.8 Hz),
        referenced to the mean of P9 and P10. F3 and C4 carry strong 60 Hz line noise and harmonics (the authors interpolated both); Cz is a normal channel.
        Left: Welch spectra (2 s segments) of the original (grey) and the downsampled data; red lines mark where the three most visible harmonics land.
      </p>
      {code}
    </div>
  );
}
