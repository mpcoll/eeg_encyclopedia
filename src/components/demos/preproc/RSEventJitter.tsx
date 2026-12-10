/**
 * Resample, then epoch vs epoch, then resample. Simulated recording at 1000 Hz with events on its
 * 1 ms grid. Resampling the continuous data first moves every event to the nearest sample of the new
 * rate (MNE rounds the event sample index), so each epoch is shifted by a different amount, up to
 * half a sample. Epoching first keeps every epoch aligned to the 1 ms grid.
 */
import { useEffect, useMemo, useState } from 'react';
import { rng } from '../../../lib/dsp/random';
import { roundHalfEven } from '../../../lib/dsp/resample';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { jitterCode } from './code/resampling';

export const JITTER_RATES = [500, 250, 200, 125, 100];
const TMIN = -0.1;
const TMAX = 0.5;
const N_TRIALS = 300;
const F_SSR = 40;

export type JitterSignal = 'erp' | 'ssr';
type Order = 'resample-first' | 'epoch-first';

/** The response, in µV, at time t (s) after the true event. */
export function response(kind: JitterSignal, t: number): number {
  if (kind === 'erp') {
    const g = (mu: number, sd: number) => Math.exp(-((t - mu) ** 2) / (2 * sd * sd));
    return 3 * g(0.1, 0.015) - 5 * g(0.17, 0.02);
  }
  if (t < 0) return 0;
  const env = t < 0.05 ? 0.5 - 0.5 * Math.cos((Math.PI * t) / 0.05) : 1;
  return env * Math.sin(2 * Math.PI * F_SSR * t);
}

/** Timing error (s) of each epoch after resampling the continuous data: events on a 1 ms grid. */
export function epochShifts(fsNew: number, order: Order, n = N_TRIALS, seed = 11): number[] {
  if (order === 'epoch-first') return new Array(n).fill(0);
  const rand = rng(seed);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const sample = 5000 + Math.floor(rand() * 600000); // event at a random sample of the 1000 Hz recording
    const newIdx = roundHalfEven((sample * fsNew) / 1000);
    out.push(newIdx / fsNew - sample / 1000);
  }
  return out;
}

export default function RSEventJitter() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [rIdx, setRIdx] = useState(4);
  const [kind, setKind] = useState<JitterSignal>('ssr');
  const [order, setOrder] = useState<Order>('resample-first');
  const fs = JITTER_RATES[rIdx];

  const result = useMemo(() => {
    if (!ready) return null;
    const shifts = epochShifts(fs, order);
    const n = Math.round((TMAX - TMIN) * fs) + 1;
    const t = Array.from({ length: n }, (_, k) => TMIN + k / fs);
    // epoch time t_k corresponds to t_k + shift after the true event
    const avg = t.map((tk) => shifts.reduce((s, e) => s + response(kind, tk + e), 0) / shifts.length);
    const tFine = Array.from({ length: 601 }, (_, k) => TMIN + k / 1000);
    const truth = tFine.map((tk) => response(kind, tk));
    // phase-locking at 40 Hz across epochs: |mean exp(i 2π f shift)|
    let c = 0;
    let s = 0;
    for (const e of shifts) {
      c += Math.cos(2 * Math.PI * F_SSR * e);
      s += Math.sin(2 * Math.PI * F_SSR * e);
    }
    const itc = Math.hypot(c, s) / shifts.length;
    // amplitude of the 40 Hz response in the average over 0.1–0.5 s, relative to a single trial
    let ac = 0;
    let as = 0;
    let tc = 0;
    let ts = 0;
    t.forEach((tk, k) => {
      if (tk < 0.1 - 1e-9) return;
      const cw = Math.cos(2 * Math.PI * F_SSR * tk);
      const sw = Math.sin(2 * Math.PI * F_SSR * tk);
      ac += avg[k] * cw;
      as += avg[k] * sw;
      const r = response(kind, tk);
      tc += r * cw;
      ts += r * sw;
    });
    const ampRatio = Math.hypot(ac, as) / Math.hypot(tc, ts);
    // P1 and N1 peaks of the average
    let iMax = 0;
    let iMin = 0;
    t.forEach((tk, k) => {
      if (avg[k] > avg[iMax]) iMax = k;
      if (avg[k] < avg[iMin]) iMin = k;
    });
    const ms = shifts.map((e) => e * 1000);
    const sd = Math.sqrt(ms.reduce((a, v) => a + v * v, 0) / ms.length - (ms.reduce((a, v) => a + v, 0) / ms.length) ** 2);
    return { t, avg, tFine, truth, itc, ampRatio, p1: { t: t[iMax], v: avg[iMax] }, n1: { t: t[iMin], v: avg[iMin] }, lo: Math.min(...ms), hi: Math.max(...ms), sd };
  }, [ready, fs, kind, order]);

  const controls = (
    <div className="demo-controls">
      <Slider label="New sampling rate" value={rIdx} min={0} max={JITTER_RATES.length - 1} step={1} format={(i) => `${JITTER_RATES[i]} Hz`} onChange={setRIdx} />
      <Segmented
        label="Order"
        options={[
          { value: 'resample-first', label: 'Resample raw, then epoch' },
          { value: 'epoch-first', label: 'Epoch, then resample' },
        ]}
        value={order}
        onChange={setOrder}
      />
      <Segmented
        label="Response"
        options={[
          { value: 'ssr', label: '40 Hz steady-state' },
          { value: 'erp', label: 'P1–N1' },
        ]}
        value={kind}
        onChange={setKind}
      />
    </div>
  );
  const code = <CodeBlock code={jitterCode({ fsNew: fs, kind })} note="Builds a 1000 Hz recording with the response at each event and compares the two orders; the printed values match the readouts up to the random event times." />;
  if (!result)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const xd: [number, number] = kind === 'ssr' ? [-0.05, 0.25] : [-0.05, 0.35];
  return (
    <div>
      {controls}
      <LinePlot
        x={result.tFine}
        xDomain={xd}
        yDomain={kind === 'ssr' ? [-1.2, 1.2] : [-5.6, 3.6]}
        height={260}
        xLabel="Time after the event (s)"
        yLabel="µV"
        series={[{ y: result.truth, color: 'var(--text-muted)', label: 'single trial (true response)' }]}
      />
      <LinePlot
        x={result.t}
        xDomain={xd}
        yDomain={kind === 'ssr' ? [-1.2, 1.2] : [-5.6, 3.6]}
        height={260}
        xLabel="Time after the event (s)"
        yLabel="µV"
        title={`Average of ${N_TRIALS} epochs at ${fs} Hz`}
        series={[{ y: result.avg, color: order === 'resample-first' ? 'var(--c-pitfall)' : 'var(--accent)' }]}
        dots={result.t.length <= 80 ? result.t.map((x, k) => ({ x, y: result.avg[k], color: order === 'resample-first' ? 'var(--c-pitfall)' : 'var(--accent)' })).filter((d) => d.x >= xd[0] && d.x <= xd[1]) : undefined}
      />
      <div className="demo-readout">
        <span>
          epoch timing error:{' '}
          <b>{order === 'epoch-first' ? '0 ms' : `${fmt(result.lo, 2)} to +${fmt(result.hi, 2)} ms (SD ${result.sd.toFixed(2)} ms)`}</b>
        </span>
        {kind === 'ssr' ? (
          <>
            <span>
              40 Hz phase-locking (ITC) across epochs: <b>{result.itc.toFixed(3)}</b>
            </span>
            <span>
              40 Hz amplitude of the average: <b>{(100 * result.ampRatio).toFixed(1)}%</b> of the true response
            </span>
          </>
        ) : (
          <>
            <span>
              P1 <b>{result.p1.v.toFixed(2)} µV</b> at {Math.round(result.p1.t * 1000)} ms (true 3.00 at 100)
            </span>
            <span>
              N1 <b>{result.n1.v.toFixed(2)} µV</b> at {Math.round(result.n1.t * 1000)} ms (true −5.00 at 170)
            </span>
          </>
        )}
      </div>
      <p className="demo-note">
        Simulated, noise-free: the same response on every trial, with events at random times on the 1 ms grid of a 1000 Hz recording. Top: the true response. Bottom:
        the average of the epochs at the new rate. With ‘Resample raw, then epoch’, each event moves to the nearest sample at {fs} Hz, so every epoch starts up to
        half a sample ({fmt(500 / fs, 3)} ms) early or late.
      </p>
      {code}
    </div>
  );
}
