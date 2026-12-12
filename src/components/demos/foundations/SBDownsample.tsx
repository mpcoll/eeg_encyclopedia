/**
 * Downsampling a simulated recording made at 1000 Hz, by keeping every k-th sample (no filter) or by
 * low-passing first. Line-noise harmonics (and muscle activity) above the new Nyquist frequency
 * fold into the EEG range when no anti-aliasing filter is applied.
 */
import { useEffect, useMemo, useState } from 'react';
import { aliasFrequency, downsample, shapedNoise } from '../../../lib/dsp/sampling';
import { welch } from '../../../lib/dsp/spectrum';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { downsampleCode } from './code/signalBasics';

const SFREQ = 1000;
const N = 8000;
const TARGETS = [500, 250, 200, 125, 100];
const XMAX = 200;
const LINE_AMPS = [5, 2, 3]; // µV, fundamental and 2nd and 3rd harmonics
const LINE_PHASES = [0.4, 1.3, 2.2]; // rad
const BETA: [number, number] = [13, 30]; // COBIDAS beta, 13 to 30 Hz

type Method = 'none' | 'lowpass';

const ordinal = (k: number) => (k === 2 ? '2nd' : k === 3 ? '3rd' : `${k}th`);

/** Simulated EEG in µV; components kept separate so the line frequency and muscle can be toggled. */
function simulate() {
  const randn = gaussian(rng(7));
  const background = shapedNoise(N, SFREQ, (f) => (f > 0 ? 1 / Math.max(f, 1) ** 0.75 : 0), 8, randn);
  const alpha = shapedNoise(N, SFREQ, (f) => (f >= 8 && f <= 12 ? 1 : 0), 6, randn);
  const amp = shapedNoise(N, SFREQ, () => 1, 0.3, randn);
  const muscle = shapedNoise(N, SFREQ, (f) => (f >= 20 && f <= 250 ? 1 : 0), 10, randn);
  const base = Float64Array.from(background, (v, i) => v + alpha[i] + amp[i]);
  return { base, muscle };
}

/** Welch PSD (2 s Hann segments, 50% overlap) in dB re 1 µV²/Hz, on a 0.5 Hz grid up to XMAX. */
function psdDb(x: ArrayLike<number>, sfreq: number) {
  const nper = 2 * sfreq;
  const { freqs, psd } = welch(x, sfreq, { nFft: nper, nPerSeg: nper, nOverlap: nper / 2, window: 'hann' });
  const out = new Array(2 * XMAX + 1).fill(NaN);
  freqs.forEach((f, k) => {
    const j = Math.round(f * 2);
    if (j <= 2 * XMAX) out[j] = 10 * Math.log10(psd[k]);
  });
  return out as number[];
}

export default function SBDownsample() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [line, setLine] = useState<'50' | '60'>('60');
  const [tIdx, setTIdx] = useState(4);
  const [method, setMethod] = useState<Method>('none');
  const [muscle, setMuscle] = useState(false);
  const fsNew = TARGETS[tIdx];
  const factor = SFREQ / fsNew;
  const nyq = fsNew / 2;
  const lf = Number(line);

  const sim = useMemo(() => (ready ? simulate() : null), [ready]);
  const signal = useMemo(() => {
    if (!sim) return null;
    return Float64Array.from(sim.base, (v, i) => {
      const t = i / SFREQ;
      let s = v + (muscle ? sim.muscle[i] : 0);
      LINE_AMPS.forEach((a, h) => (s += a * Math.sin(2 * Math.PI * lf * (h + 1) * t + LINE_PHASES[h])));
      return s;
    });
  }, [sim, muscle, lf]);
  const orig = useMemo(() => (signal ? psdDb(signal, SFREQ) : null), [signal]);
  const ds = useMemo(() => (signal ? psdDb(downsample(signal, SFREQ, factor, method === 'lowpass'), fsNew) : null), [signal, factor, method, fsNew]);

  // Line-noise components above the new Nyquist frequency and where they fold to.
  const aliases = LINE_AMPS.map((_, h) => lf * (h + 1))
    .filter((f) => f > nyq + 1e-9)
    .map((f) => ({ f, at: aliasFrequency(f, fsNew) }));

  const controls = (
    <div className="demo-controls">
      <Slider label="New sampling rate" value={tIdx} min={0} max={TARGETS.length - 1} step={1} format={(i) => `${TARGETS[i]} Hz`} onChange={setTIdx} />
      <Segmented
        label="How"
        options={[
          { value: 'none', label: 'Every k-th sample' },
          { value: 'lowpass', label: 'Low-pass first' },
        ]}
        value={method}
        onChange={setMethod}
      />
      <Segmented
        label="Mains frequency"
        options={[
          { value: '50', label: '50 Hz' },
          { value: '60', label: '60 Hz' },
        ]}
        value={line}
        onChange={setLine}
      />
      <Checkbox label="Add muscle activity (20–250 Hz)" checked={muscle} onChange={setMuscle} />
    </div>
  );
  const code = <CodeBlock code={downsampleCode({ line: lf, fsNew, lowpass: method === 'lowpass', muscle }, aliases)} />;
  if (!orig || !ds)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const fx = Array.from({ length: 2 * XMAX + 1 }, (_, j) => j / 2);
  const at = (arr: number[], f: number) => arr[Math.round(f * 2)];
  // Band power (mean PSD) over beta, 13 to 30 Hz inclusive on the 0.5 Hz grid, in dB.
  const band = (arr: number[]) => {
    let s = 0;
    let c = 0;
    for (let j = BETA[0] * 2; j <= BETA[1] * 2; j++) if (Number.isFinite(arr[j])) (s += 10 ** (arr[j] / 10)), c++;
    return 10 * Math.log10(s / c);
  };
  const betaDiff = band(ds) - band(orig);
  const vlines = [
    ...(nyq < XMAX ? [{ x: nyq, color: 'var(--text-muted)' }] : []),
    ...(method === 'none'
      ? [...new Set(aliases.map((a) => a.at))]
          .filter((at) => at > 0.5 && at < nyq - 0.5)
          .map((at) => ({ x: at, label: 'alias', color: 'var(--c-pitfall)' }))
      : []),
  ];

  return (
    <div>
      {controls}
      <LinePlot
        x={fx}
        xDomain={[0, XMAX]}
        yDomain={[-40, 25]}
        height={280}
        xLabel="Frequency (Hz)"
        yLabel="Power (dB re 1 µV²/Hz)"
        series={[
          { y: orig, color: 'var(--text-muted)', label: 'Recorded at 1000 Hz' },
          { y: ds, color: method === 'none' ? 'var(--c-pitfall)' : 'var(--accent)', label: 'Downsampled' },
        ]}
        vlines={vlines}
        spans={nyq < XMAX ? [{ x0: nyq, x1: XMAX, color: 'var(--text-muted)', label: 'above the new Nyquist frequency' }] : []}
      />
      <div className="demo-readout">
        <span>
          new Nyquist frequency <b>{fmt(nyq, 3)}</b> Hz (every {ordinal(factor)} sample kept)
        </span>
        {aliases.length === 0 ? (
          <span>
            <b>no line-noise component above it</b>
          </span>
        ) : (
          aliases.map((a) => (
            <span key={a.f}>
              {method === 'none' ? `${a.f} Hz → ${fmt(a.at, 3)} Hz:` : `${a.f} Hz (filtered out), at ${fmt(a.at, 3)} Hz:`}{' '}
              <b>
                {at(ds, a.at) - at(orig, a.at) >= 0 ? '+' : ''}
                {(at(ds, a.at) - at(orig, a.at)).toFixed(1)} dB
              </b>
            </span>
          ))
        )}
        <span>
          beta power (13–30 Hz): <b>{(betaDiff >= 0 ? '+' : '') + betaDiff.toFixed(1)} dB</b>
        </span>
        <span>
          10 Hz (alpha): <b>{(at(ds, 10) - at(orig, 10) >= 0 ? '+' : '') + (at(ds, 10) - at(orig, 10)).toFixed(1)} dB</b>
        </span>
      </div>
      <p className="demo-note">
        Grey: the spectrum of the simulated recording at 1000 Hz (1/f background, alpha, mains noise at {lf} Hz with harmonics at {2 * lf} and {3 * lf} Hz
        {muscle ? ', muscle activity' : ''}). Coloured: after downsampling to {fsNew} Hz; shaded, the frequencies it can no longer represent. The dB values compare the
        two spectra at each alias frequency.
      </p>
      {code}
    </div>
  );
}
