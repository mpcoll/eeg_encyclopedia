/**
 * Zero-padding is not resolution: two close sinusoids, analysed (left) from T s of data zero-padded
 * to k·T, and (right) from k·T s of real data. Both spectra have the same bin spacing, 1/(k·T);
 * only the longer recording can separate the two peaks.
 */
import { useEffect, useMemo, useState } from 'react';
import { paddedPeriodogram } from '../../../lib/dsp/psExtras';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { zeroPadCode } from './code/powerSpectra';

const SFREQ = 200;
const F1 = 10;
const DURS = [0.5, 1, 2];
const FACTORS = [1, 2, 4, 8];
const XLIM: [number, number] = [6, 15];
const FLOOR = -40;

function signal(n: number, f2: number, phase: number): number[] {
  return Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * F1 * (i / SFREQ)) + Math.sin(2 * Math.PI * f2 * (i / SFREQ) + phase));
}

/** Hann-windowed periodogram (zero-padded to nFft), in dB re its own maximum, within XLIM. */
function spectrum(x: number[], nFft: number) {
  const { freqs, psd } = paddedPeriodogram(x, SFREQ, 'hann', nFft);
  const idx = Array.from(freqs)
    .map((f, i) => (f >= XLIM[0] && f <= XLIM[1] ? i : -1))
    .filter((i) => i >= 0);
  const max = Math.max(...idx.map((i) => psd[i]));
  const db = idx.map((i) => Math.max(10 * Math.log10(psd[i] / max), FLOOR - 5));
  const f = idx.map((i) => freqs[i]);
  // Peaks: local maxima above −20 dB (well above the Hann side lobes, about −31 dB).
  const peaks = f.filter((_, j) => j > 0 && j < db.length - 1 && db[j] > -20 && db[j] >= db[j - 1] && db[j] > db[j + 1]);
  return { f, db, peaks };
}

export default function PSZeroPad() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [durIdx, setDurIdx] = useState(1);
  const [kIdx, setKIdx] = useState(2);
  const [gap, setGap] = useState(0.6);
  const [phaseDeg, setPhaseDeg] = useState(180);
  const phase = (phaseDeg * Math.PI) / 180;
  const T = DURS[durIdx];
  const k = FACTORS[kIdx];
  const f2 = F1 + gap;

  const res = useMemo(() => {
    if (!ready) return null;
    const n = Math.round(T * SFREQ);
    const short = signal(n, f2, phase);
    const long = signal(n * k, f2, phase);
    const padded = spectrum(short, n * k);
    const longer = spectrum(long, n * k);
    // The bins of the unpadded short spectrum (every 1/T Hz) lie on the padded curve.
    const bins = padded.f.map((f, j) => ({ x: f, y: padded.db[j] })).filter((_, j) => k > 1 && Math.abs(padded.f[j] * T - Math.round(padded.f[j] * T)) < 1e-6);
    const tAll = Array.from({ length: n * k }, (_, i) => i / SFREQ);
    return { padded, longer, bins, tAll, shortPadded: [...short, ...new Array(n * k - n).fill(0)], long };
  }, [ready, T, k, f2, phase]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Recorded data T" value={durIdx} min={0} max={DURS.length - 1} step={1} format={(i) => `${DURS[i]} s`} onChange={setDurIdx} />
      <Slider label="Factor k (padding, or longer recording)" value={kIdx} min={0} max={FACTORS.length - 1} step={1} format={(i) => `× ${FACTORS[i]}`} onChange={setKIdx} />
      <Slider label="Gap between the sinusoids" value={gap} min={0.2} max={3} step={0.1} format={(v) => v.toFixed(1)} unit="Hz" onChange={setGap} />
      <Slider label="Phase of the second sinusoid" value={phaseDeg} min={0} max={345} step={15} format={(v) => `${v}°`} onChange={setPhaseDeg} />
    </div>
  );
  const code = <CodeBlock code={zeroPadCode({ dur: T, k, f2 }, SFREQ, F1, phase)} title="MNE-Python equivalent of the current settings" />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  const P = 'var(--c-pitfall)';
  const vlines = [
    { x: F1, label: 'f₁', color: 'var(--text-muted)' },
    { x: f2, label: 'f₂', color: 'var(--text-muted)' },
  ];
  const peakTxt = (p: number[]) => (p.length === 1 ? `one peak (at ${fmt(p[0], 3)} Hz)` : `${p.length} peaks (${p.map((v) => fmt(v, 3)).join(' and ')} Hz)`);
  const panel = (title: string, sub: string, y: number[], color: string, s: { f: number[]; db: number[]; peaks: number[] }, dots: { x: number; y: number }[], dataLen: number) => (
    <div>
      <div className="demo-panel-title">{title}</div>
      <p className="demo-note" style={{ marginTop: 0 }}>{sub}</p>
      <LinePlot x={res.tAll} height={110} width={400} xLabel="Time (s)" yDomain={[-2.2, 2.2]} series={[{ y, color }]} />
      <LinePlot
        x={s.f}
        xDomain={XLIM}
        yDomain={[FLOOR, 3]}
        height={230}
        width={400}
        xLabel="Frequency (Hz)"
        yLabel="dB re peak"
        vlines={vlines}
        series={[{ y: s.db, color }]}
        dots={dots.map((d) => ({ ...d, color: 'var(--text-muted)' }))}
      />
      <div className="demo-readout">
        <span>
          bin spacing <b>{fmt(1 / (T * k), 3)}</b> Hz
        </span>
        <span>
          resolution ≈ 1/(data length) = <b>{fmt(1 / dataLen, 3)}</b> Hz
        </span>
        <span>
          <b>{peakTxt(s.peaks)}</b>
        </span>
      </div>
    </div>
  );

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        {panel(`Zero-padded: ${T} s of data + ${fmt(T * (k - 1), 2)} s of zeros`, `FFT of ${Math.round(T * k * SFREQ)} points, ${Math.round(T * SFREQ)} of them data`, res.shortPadded, P, res.padded, res.bins, T)}
        {panel(`Recorded longer: ${fmt(T * k, 2)} s of data`, `FFT of ${Math.round(T * k * SFREQ)} points, all of them data`, res.long, A, res.longer, [], T * k)}
      </div>
      <p className="demo-note">
        Two sinusoids of equal amplitude at {F1} and {fmt(f2, 2)} Hz, Hann window, sampled at {SFREQ} Hz. Both spectra have the same number of
        bins. {k > 1 ? 'Grey dots: the bins of the unpadded spectrum, every 1/T Hz; padding only adds points on the same curve.' : 'With k = 1 the two analyses are identical.'}
      </p>
      {code}
    </div>
  );
}
