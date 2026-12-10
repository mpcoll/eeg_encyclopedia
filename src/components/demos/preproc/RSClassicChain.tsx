/**
 * Rational resampling step by step (Schafer & Rabiner 1973; Crochiere & Rabiner 1981): insert L−1 zeros
 * between samples (rate L·fs; the spectrum now contains images), low-pass with a Kaiser-windowed sinc
 * (removing the images and everything above the new Nyquist frequency), keep every M-th sample.
 * Simulated recording at 500 Hz with mains noise at 60, 120 and 180 Hz.
 */
import { useEffect, useMemo, useState } from 'react';
import { firGain, polyphaseFilter, resamplePoly } from '../../../lib/dsp/resample';
import { shapedNoise } from '../../../lib/dsp/sampling';
import { welch } from '../../../lib/dsp/spectrum';
import { aliasFrequency } from '../../../lib/dsp/sampling';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { chainCode } from './code/resampling';

const FS = 500;
const N = 8 * FS;
export const CHAIN_TARGETS: { up: number; down: number }[] = [
  { up: 3, down: 5 },
  { up: 1, down: 2 },
  { up: 2, down: 5 },
  { up: 1, down: 4 },
];
const LINE = [
  { f: 60, a: 5 },
  { f: 120, a: 2 },
  { f: 180, a: 3 },
];

function simulate(): Float64Array {
  const randn = gaussian(rng(5));
  const bg = shapedNoise(N, FS, (f) => (f > 0 ? 1 / Math.max(f, 1) ** 0.75 : 0), 8, randn);
  const alpha = shapedNoise(N, FS, (f) => (f >= 8 && f <= 12 ? 1 : 0), 6, randn);
  const white = shapedNoise(N, FS, () => 1, 0.3, randn);
  return Float64Array.from(bg, (v, i) => {
    let s = v + alpha[i] + white[i];
    for (const l of LINE) s += l.a * Math.sin(2 * Math.PI * l.f * (i / FS));
    return s;
  });
}

/** Welch PSD in dB (2 s Hann segments, 50% overlap). */
function psdDb(x: Float64Array, fs: number) {
  const nper = 2 * fs;
  const { freqs, psd } = welch(x, fs, { nFft: nper, nPerSeg: nper, nOverlap: nper / 2, window: 'hann' });
  return { f: Array.from(freqs), db: Array.from(psd, (v) => 10 * Math.log10(Math.max(v, 1e-12))) };
}

export default function RSClassicChain() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [tIdx, setTIdx] = useState(2);
  const [halfLenFactor, setHalfLenFactor] = useState(10);
  const [cutoffScale, setCutoffScale] = useState(1);
  const { up, down } = CHAIN_TARGETS[tIdx];
  const fsUp = FS * up;
  const fsNew = (FS * up) / down;
  const nyqNew = fsNew / 2;

  const x = useMemo(() => (ready ? simulate() : null), [ready]);
  const orig = useMemo(() => (x ? psdDb(x, FS) : null), [x]);
  const zeroIns = useMemo(() => {
    if (!x) return null;
    const xu = new Float64Array(N * up);
    for (let i = 0; i < N; i++) xu[i * up] = x[i] * up;
    return psdDb(xu, fsUp);
  }, [x, up, fsUp]);
  const h = useMemo(() => polyphaseFilter(up, down, { halfLenFactor, cutoffScale }), [up, down, halfLenFactor, cutoffScale]);
  const out = useMemo(() => (x ? psdDb(resamplePoly(x, up, down, { filter: h }), fsNew) : null), [x, up, down, h, fsNew]);

  const controls = (
    <div className="demo-controls">
      <Slider label="New sampling rate" value={tIdx} min={0} max={CHAIN_TARGETS.length - 1} step={1} format={(i) => `${(FS * CHAIN_TARGETS[i].up) / CHAIN_TARGETS[i].down} Hz (L = ${CHAIN_TARGETS[i].up}, M = ${CHAIN_TARGETS[i].down})`} onChange={setTIdx} />
      <Slider label="Filter half-length" value={halfLenFactor} min={1} max={20} step={1} format={(v) => `${v} × max(L, M)`} onChange={setHalfLenFactor} />
      <Slider label="Filter cutoff" value={cutoffScale} min={0.7} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}% of the new Nyquist`} onChange={setCutoffScale} />
    </div>
  );
  const code = <CodeBlock code={chainCode({ up, down, halfLenFactor, cutoffScale })} />;
  if (!orig || !zeroIns || !out)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const gainDb = (f: number) => 20 * Math.log10(Math.max(firGain(h, fsUp, f), 1e-6));
  const fGain = zeroIns.f;
  const at = (s: { f: number[]; db: number[] }, f: number) => s.db[Math.round((f / (s.f[1] - s.f[0])))];
  const aliased = LINE.filter((l) => l.f > nyqNew).map((l) => ({ ...l, to: aliasFrequency(l.f, fsNew) }));
  const passEdge = 0.8 * nyqNew;
  const mults = h.length; // per sample at the high rate (direct form)
  return (
    <div>
      {controls}
      <LinePlot
        x={zeroIns.f}
        xDomain={[0, fsUp / 2]}
        yDomain={[-40, 25]}
        height={210}
        yLabel="dB re 1 µV²/Hz"
        title={up > 1 ? `1. After inserting ${up - 1} zero${up > 2 ? 's' : ''} between samples: ${fsUp} Hz` : `1. The recording at ${FS} Hz (L = 1: no zeros to insert)`}
        series={[{ y: zeroIns.db, color: 'var(--text-muted)' }]}
        spans={up > 1 ? [{ x0: FS / 2, x1: fsUp / 2, color: 'var(--c-pitfall)', label: 'images' }] : undefined}
        vlines={[{ x: nyqNew, label: 'new Nyquist' }]}
      />
      <LinePlot
        x={fGain}
        xDomain={[0, fsUp / 2]}
        yDomain={[-100, 5]}
        height={170}
        yLabel="Gain (dB)"
        title={`2. Low-pass filter: ${h.length} taps, Kaiser window`}
        series={[{ y: fGain.map(gainDb), color: 'var(--c-decide)' }]}
        vlines={[{ x: nyqNew }]}
      />
      <LinePlot
        x={orig.f}
        xDomain={[0, FS / 2]}
        yDomain={[-40, 25]}
        height={210}
        xLabel="Frequency (Hz)"
        yLabel="dB re 1 µV²/Hz"
        title={`3. After keeping every ${down === 2 ? '2nd' : down === 3 ? '3rd' : `${down}th`} sample: ${fsNew} Hz`}
        series={[
          { y: orig.db, color: 'var(--text-muted)' },
          { y: orig.f.map((f) => (f <= nyqNew ? at(out, f) : NaN)), color: 'var(--accent)' },
        ]}
        vlines={[{ x: nyqNew, label: 'new Nyquist' }]}
      />
      <div className="demo-readout">
        <span>
          filter gain at {fmt(passEdge, 3)} Hz (80% of the new Nyquist): <b>{gainDb(passEdge).toFixed(2)} dB</b>
        </span>
        {aliased.map((l) => (
          <span key={l.f}>
            {l.f} Hz: filter <b>{gainDb(l.f).toFixed(0)} dB</b>; at {fmt(l.to, 3)} Hz the output is <b>{(at(out, l.to) - at(orig, l.to) >= 0 ? '+' : '') + (at(out, l.to) - at(orig, l.to)).toFixed(1)} dB</b> vs the original
          </span>
        ))}
        <span>
          multiplications per output sample: <b>{Math.round(h.length / up)}</b> (polyphase) instead of <b>{mults * down}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated recording at {FS} Hz (1/f background, alpha, mains noise at 60, 120 and 180 Hz). Grey in panel 3: the original spectrum. Inserting zeros keeps every
        frequency of the original and adds mirror copies of it (images) above {FS / 2} Hz; the filter must remove them and everything above the new Nyquist
        frequency before every {down === 1 ? '' : `${down}th `}sample is kept. A polyphase implementation never multiplies by the inserted zeros and computes only
        the samples it keeps.
      </p>
      {code}
    </div>
  );
}
