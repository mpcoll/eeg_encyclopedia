/**
 * Comparison arena: STFT, Morlet wavelets, filter-Hilbert and multitapers on the same data.
 * A simulated testbed with known ground truth, or the real motor EEG data.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { applyBaseline } from '../../../lib/dsp/baseline';
import { kernelResolution, tfrKernels, type TFMethod } from '../../../lib/dsp/kernels';
import { simulateTrials, type Burst } from '../../../lib/dsp/simulate';
import { frequencies } from '../../../lib/dsp/morlet';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import Heatmap, { type Rect } from '../Heatmap';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import { DEFAULT_PARAMS, METHODS, METHOD_INFO, MethodControls, bankFor, type TFParams } from './methods';
import CodePanel from './CodePanel';
import { freqsExpression, type CodeContext } from './mneCode';

type Scenario = 'testbed' | 'real';

/* ---------- Simulated testbed ---------- */
const SIM = { sfreq: 250, tmin: -0.5, tmax: 2.5 };
const SIM_FREQS = frequencies(3, 60, 48, 'log');
const SIM_VIEW: [number, number] = [-0.3, 2.3];
const MAX_TRIALS = 40;
const BROADBAND = Array.from({ length: 8 }, (_, i) => 44 + 2 * i);
const SIM_BURSTS: Burst[] = [
  { freq: 6, center: 0.4, fwhm: 0.6, amplitude: 0.9 },
  { freq: 10, center: 0.4, fwhm: 0.6, amplitude: 0.9 },
  { freq: 35, center: 1.05, fwhm: 0.05, amplitude: 1.6, jitter: 0.005 },
  { freq: 35, center: 1.25, fwhm: 0.05, amplitude: 1.6, jitter: 0.005 },
  ...BROADBAND.map((freq) => ({ freq, center: 1.9, fwhm: 0.5, amplitude: 0.32 })),
];
const TRUTH: Rect[] = [
  { t0: 0.1, t1: 0.7, f0: 5.5, f1: 6.5 },
  { t0: 0.1, t1: 0.7, f0: 9.5, f1: 10.5, label: '6 + 10 Hz' },
  { t0: 1.025, t1: 1.075, f0: 34, f1: 36 },
  { t0: 1.225, t1: 1.275, f0: 34, f1: 36, label: '2 × 35 Hz' },
  { t0: 1.65, t1: 2.15, f0: 43, f1: 59 },
];
let simCache: { times: Float64Array; trials: Float64Array[] } | null = null;
const simData = () =>
  (simCache ??= simulateTrials({ ...SIM, nTrials: MAX_TRIALS, bursts: SIM_BURSTS, noise: 1, noiseExponent: 1, seed: 7 }));

/* ---------- Real data ---------- */
const REAL_FREQS = Array.from({ length: 32 }, (_, i) => 4 + i);
const REAL_VIEW: [number, number] = [-1, 6.5];
const REAL_BASELINE: [number, number] = [-1.5, -0.5];

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

interface Input {
  scenario: Scenario;
  sfreq: number;
  freqs: number[];
  times: Float64Array;
  trials: Float64Array[];
  view: [number, number];
}

function analyse(method: TFMethod, p: TFParams, inp: Input) {
  const bank = bankFor(method, p, inp.sfreq, inp.freqs);
  const { power } = tfrKernels(inp.trials, bank);
  const i0 = inp.times.findIndex((t) => t >= inp.view[0]);
  const i1 = inp.times.findIndex((t) => t > inp.view[1]);
  let db: Float64Array[];
  if (inp.scenario === 'real') {
    db = applyBaseline(power, inp.times, REAL_BASELINE, 'db');
  } else {
    // Relative to each frequency's median power over the displayed window (≈ the background).
    db = power.map((row) => {
      const m = median(Array.from(row.slice(i0, i1)));
      return row.map((v) => 10 * Math.log10(v / m));
    });
  }
  const res = bank.map((s) => kernelResolution(s, inp.sfreq));
  const margin = Math.min(inp.view[0] - inp.times[0], inp.times[inp.times.length - 1] - inp.view[1]);
  return {
    map: db.map((r) => r.slice(i0, i1)),
    times: inp.times.slice(i0, i1),
    edges: res.map((r) => Math.max(0, r.support99 - margin)),
    fwhmT: res.map((r) => r.fwhmTime * 1000),
    fwhmF: res.map((r) => r.fwhmFreq),
  };
}

function useAnalysis(method: TFMethod, p: TFParams, inp: Input | null) {
  const key = JSON.stringify(p[method]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => (inp ? analyse(method, p, inp) : null), [method, key, inp]);
}

export default function TFArena() {
  const [scenario, setScenario] = useState<Scenario>('testbed');
  const [nTrials, setNTrials] = useState(20);
  const [showTruth, setShowTruth] = useState(true);
  const [params, setParams] = useState<TFParams>(DEFAULT_PARAMS);
  const [real, setReal] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (scenario === 'real' && !real) loadEegbci().then(setReal, (e: Error) => setError(e.message));
  }, [scenario, real]);

  const dParams = useDeferredValue(params);
  const dScenario = useDeferredValue(scenario);
  const dTrials = useDeferredValue(nTrials);

  const input = useMemo<Input | null>(() => {
    if (dScenario === 'testbed') {
      const sim = simData();
      return { scenario: 'testbed', sfreq: SIM.sfreq, freqs: SIM_FREQS, times: sim.times, trials: sim.trials.slice(0, dTrials), view: SIM_VIEW };
    }
    if (!real) return null;
    return { scenario: 'real', sfreq: real.meta.sfreq, freqs: REAL_FREQS, times: real.times, trials: real.trials.right.C3, view: REAL_VIEW };
  }, [dScenario, dTrials, real]);

  const results = {
    stft: useAnalysis('stft', dParams, input),
    morlet: useAnalysis('morlet', dParams, input),
    hilbert: useAnalysis('hilbert', dParams, input),
    multitaper: useAnalysis('multitaper', dParams, input),
  };

  const busy = dParams !== params || dScenario !== scenario || dTrials !== nTrials;
  const freqs = input?.freqs ?? SIM_FREQS;
  const isReal = scenario === 'real';

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.8rem' }}>
        <Segmented<Scenario>
          label="Data"
          value={scenario}
          onChange={setScenario}
          options={[
            { value: 'testbed', label: 'Simulated testbed' },
            { value: 'real', label: 'Real EEG (right fist, C3)' },
          ]}
        />
        {!isReal && (
          <>
            <Slider label="Trials averaged" min={1} max={MAX_TRIALS} step={1} value={nTrials} onChange={setNTrials} />
            <Checkbox label="Show ground truth" checked={showTruth} onChange={setShowTruth} />
          </>
        )}
      </div>
      {isReal && error && <p className="demo-readout">Real-data files are not available here ({error}).</p>}
      {isReal && !error && !real && <p className="demo-readout">Loading EEG data (~1.5 MB)…</p>}
      <div className="demo-pair" style={{ opacity: busy ? 0.65 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        {METHODS.map((m) => {
          const r = results[m];
          return (
            <div key={m}>
              <p className="demo-panel-title" style={{ color: METHOD_INFO[m].color }}>{METHOD_INFO[m].label}</p>
              {r ? (
                <Heatmap
                  width={420}
                  height={250}
                  data={r.map}
                  times={r.times}
                  freqs={freqs}
                  colormap="rdbu"
                  vmin={isReal ? -3 : -9}
                  vmax={isReal ? 3 : 9}
                  colorbarLabel={isReal ? 'dB re. baseline' : 'dB re. median'}
                  truth={!isReal && showTruth ? TRUTH : undefined}
                  edgeSeconds={r.edges}
                  markers={isReal && real ? [{ t: 0, label: 'cue' }, { t: real.meta.movement_end_s, label: 'stop' }] : undefined}
                />
              ) : (
                <div style={{ aspectRatio: '420 / 250', background: 'var(--bg-soft, transparent)' }} />
              )}
              <div className="demo-controls" style={{ marginTop: '0.2rem' }}>
                <MethodControls method={m} params={params} onChange={setParams} />
              </div>
            </div>
          );
        })}
      </div>

      <p className="demo-sub" style={{ marginTop: '1.2rem' }}>Resolution of each method with the settings above (measured from the kernels)</p>
      <div className="demo-pair">
        <LinePlot
          width={400}
          height={220}
          x={freqs}
          xLabel="Frequency (Hz)"
          yLabel="Time FWHM (ms)"
          yDomain={[0, 600]}
          series={METHODS.flatMap((m) => (results[m] ? [{ y: results[m]!.fwhmT, color: METHOD_INFO[m].color }] : []))}
        />
        <LinePlot
          width={400}
          height={220}
          x={freqs}
          xLabel="Frequency (Hz)"
          yLabel="Frequency FWHM (Hz)"
          yDomain={[0, 25]}
          series={METHODS.flatMap((m) => (results[m] ? [{ y: results[m]!.fwhmF, color: METHOD_INFO[m].color }] : []))}
        />
      </div>
      <div className="demo-legend">
        {METHODS.map((m) => (
          <span key={m} style={{ ['--sw' as string]: METHOD_INFO[m].color }}>{METHOD_INFO[m].label}</span>
        ))}
      </div>
      <p className="demo-note">
        {isReal
          ? `Average of ${real?.trials.right.C3.length ?? '…'} right-fist trials from 10 participants; baseline ${REAL_BASELINE[0]} to ${REAL_BASELINE[1]} s.`
          : 'Power is shown relative to each frequency’s median over time (≈ the background).'}{' '}
        Pale zones at the edges are where a kernel (99% of its energy) extends beyond the epoch.
      </p>
      <CodePanel
        params={params}
        ctx={(m: TFMethod): CodeContext => ({
          freqsExpr: freqsExpression(freqs),
          freqs,
          pick: 'C3',
          tmin: isReal && real ? real.meta.tmin : SIM.tmin,
          tmax: isReal && real ? real.times[real.times.length - 1] : SIM.tmax,
          baseline: isReal ? REAL_BASELINE : [-0.4, -0.1],
          fwhmT: results[m]?.fwhmT,
          fwhmF: results[m]?.fwhmF,
        })}
        note={
          isReal
            ? 'The code runs on participant 1, so its map is noisier than the one above, which pools the epochs of 10 participants; the method’s smoothing is the same (MNE scales Morlet and multitaper power differently, which the baseline removes). The filter-Hilbert code filters the continuous recording rather than each epoch, so values near the epoch edges differ slightly.'
            : 'The testbed maps are shown relative to each frequency’s median; with real epochs you would normalize to a pre-stimulus baseline, as the code does.'
        }
      />
    </div>
  );
}
