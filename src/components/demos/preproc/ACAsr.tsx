/**
 * Simulated data: ASR with an adjustable cutoff. A 120 s, 19-channel recording with blinks,
 * saccades and muscle bursts (acSim.ts) is cleaned with the simplified ASR of
 * src/lib/dsp/artifactCorrection.ts, calibrated on automatically selected clean seconds. The
 * traces show one window; the lower plot shows, for every cutoff, how much artifact is left and how
 * much of the artifact-free brain signal was changed.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { asrCalibrate, asrProcess } from '../../../lib/dsp/artifactCorrection';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { AC_CHANNELS, DEFAULT_SIM, rms, simulate, type Sim } from './acSim';
import { Legend, StackedTraces } from './acTraces';
import { cleanCalibration } from './caStrategies';
import { asrCode } from './code/artifactCorrection';

const KS = [2, 3, 5, 7, 10, 15, 20, 30];
const SHOW = ['Fp1', 'F7', 'Fz', 'T7', 'Pz'];
const WIN = 6;
type View = 'blink' | 'muscle' | 'saccade';

interface Res {
  Y: Float64Array[];
  fraction: number;
  residual: number;
  distortion: number;
}

function evaluate(sim: Sim, Y: Float64Array[]): { residual: number; distortion: number } {
  let residual = 0;
  let distortion = 0;
  Y.forEach((row, c) => {
    const d = row.map((v, t) => v - sim.truth[c][t]);
    residual += rms(d, sim.artifactMask, 1);
    distortion += rms(d, sim.artifactMask, 0);
  });
  return { residual: residual / Y.length, distortion: distortion / Y.length };
}

/** Start of a display window around the first strong event of a type after 10 s. */
function windowStart(sim: Sim, view: View): number {
  const src = view === 'blink' ? sim.artifacts.blink : view === 'muscle' ? sim.artifacts.muscleL : sim.artifacts.hsac;
  const thr = view === 'blink' ? 80 : view === 'muscle' ? 15 : 30;
  for (let t = 10 * sim.sfreq; t < sim.n - WIN * sim.sfreq; t++) if (Math.abs(src[t]) > thr) return Math.max(0, t / sim.sfreq - 2);
  return 10;
}

export default function ACAsr() {
  const [ready, setReady] = useState(false);
  const [kIdx, setKIdx] = useState(KS.indexOf(5));
  const [view, setView] = useState<View>('muscle');
  const [results, setResults] = useState<(Res | null)[]>(() => KS.map(() => null));
  const cache = useRef<(Res | null)[]>(KS.map(() => null));
  useEffect(() => setReady(true), []);

  const sim = useMemo(() => (ready ? simulate({ ...DEFAULT_SIM, leak: 0 }) : null), [ready]);
  const cal = useMemo(() => (sim ? cleanCalibration(sim.eeg, sim.sfreq) : null), [sim]);

  // compute the selected cutoff first, then the others one by one without blocking the page
  useEffect(() => {
    if (!sim || !cal) return;
    let alive = true;
    const order = [kIdx, ...KS.map((_, i) => i).filter((i) => i !== kIdx)];
    const step = (j: number) => {
      if (!alive || j >= order.length) return;
      const i = order[j];
      if (!cache.current[i]) {
        const state = asrCalibrate(cal.data, sim.sfreq, KS[i]);
        const out = asrProcess(sim.eeg, sim.sfreq, state);
        cache.current[i] = { Y: out.Y, fraction: out.fractionModified, ...evaluate(sim, out.Y) };
        setResults(cache.current.slice());
      }
      setTimeout(() => step(j + 1), 0);
    };
    step(0);
    return () => {
      alive = false;
    };
  }, [sim, cal, kIdx]);

  const cur = results[kIdx];
  const t0 = sim ? windowStart(sim, view) : 0;
  const i0 = sim ? Math.round(t0 * sim.sfreq) : 0;
  const i1 = sim ? i0 + Math.round(WIN * sim.sfreq) : 0;
  const idx = SHOW.map((ch) => AC_CHANNELS.indexOf(ch));
  const none = sim ? evaluate(sim, sim.eeg) : null;
  const done = results.filter(Boolean).length;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Cutoff k (SD of clean data)" value={kIdx} min={0} max={KS.length - 1} step={1} format={(i) => String(KS[i])} onChange={setKIdx} />
        <Segmented
          label="Window"
          value={view}
          onChange={setView}
          options={[
            { value: 'muscle', label: 'Muscle burst' },
            { value: 'blink', label: 'Blink' },
            { value: 'saccade', label: 'Saccade' },
          ]}
        />
      </div>
      {!sim || !cur ? (
        <p className="demo-readout">Computing…</p>
      ) : (
        <>
          <Legend
            items={[
              { label: 'Recorded', color: 'var(--text-muted)' },
              { label: `After ASR (k = ${KS[kIdx]})`, color: 'var(--accent)' },
              { label: 'True brain signal', color: 'var(--c-pitfall)', dashed: true },
            ]}
          />
          <StackedTraces
            channels={SHOW}
            t0={t0}
            sfreq={sim.sfreq}
            spacing={60}
            scaleUv={50}
            layers={[
              { label: 'Recorded', color: 'var(--text-muted)', rows: idx.map((c) => sim.eeg[c].subarray(i0, i1)), opacity: 0.7 },
              { label: 'ASR', color: 'var(--accent)', rows: idx.map((c) => cur.Y[c].subarray(i0, i1)) },
              { label: 'Truth', color: 'var(--c-pitfall)', rows: idx.map((c) => sim.truth[c].subarray(i0, i1)), dashed: true, width: 1 },
            ]}
          />
          <p className="demo-readout">
            Calibration: <b>{cal?.seconds}</b> clean seconds of 120, chosen automatically · components removed at <b>{fmt(100 * cur.fraction, 2)}%</b> of
            the update points · artifact left: <b>{fmt(cur.residual, 2)} µV</b> RMS (none: {fmt(none!.residual, 3)}) · artifact-free signal changed by{' '}
            <b>{fmt(cur.distortion, 2)} µV</b> RMS
          </p>
          <LinePlot
            x={KS}
            xLog
            height={210}
            title={done < KS.length ? `Trade-off across cutoffs (computing ${done}/${KS.length})` : 'Trade-off across cutoffs'}
            xLabel="Cutoff k"
            yLabel="RMS (µV), mean of channels"
            series={[
              { y: results.map((r) => (r ? r.residual : NaN)), label: 'Artifact left', color: 'var(--c-pitfall)' },
              { y: results.map((r) => (r ? r.distortion : NaN)), label: 'Brain signal changed', color: 'var(--accent)' },
            ]}
            dots={[
              { x: KS[kIdx], y: cur.residual, color: 'var(--c-pitfall)' },
              { x: KS[kIdx], y: cur.distortion, color: 'var(--accent)' },
            ]}
          />
          <Legend
            items={[
              { label: 'Artifact left (samples with artifacts)', color: 'var(--c-pitfall)' },
              { label: 'Brain signal changed (artifact-free samples)', color: 'var(--accent)' },
            ]}
          />
        </>
      )}
      <CodeBlock
        code={asrCode(KS[kIdx])}
        note="Uses meegkit's ASR, a port of the reference implementation (clean_rawdata), on a NumPy version of the simulation. Its random numbers differ from the demo's. On these simulated data meegkit behaves like the simplified version: cutoffs of 20 and above leave the data untouched."
      />
    </div>
  );
}
