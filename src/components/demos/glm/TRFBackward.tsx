/**
 * Simulated data: a backward model (decoder) reconstructing the envelope from 16 EEG channels,
 * and why its weights are not brain maps: decoder weights vs Haufe et al. (2014) patterns.
 */
import { useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import { crossvalCurve, fitFromCovs, haufePatternsFull, pearson, predict, trfCovs } from '../../../lib/dsp/trf';
import { SIM_CHANNELS, ocularTopography, simulateMulti, speechTopography } from '../../../lib/dsp/trfSim';
import { TRF_LAMBDAS, fmtLambda, share, useDebounced } from './trfShared';
import { backwardCode } from './code/temporalResponseFunctions';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

const FS = 32;
const MINUTES = 10;
const U: Vec3[] = SIM_CHANNELS.map(([, u]) => u);
const FRONT = ['Fp1', 'Fp2', 'F7', 'F8'].map((n) => SIM_CHANNELS.findIndex(([m]) => m === n));

let splineCache: ReturnType<typeof splineMatrix> | null = null;
function spline() {
  if (!splineCache) {
    const maxAng = Math.max(...U.map((e) => Math.acos(e[2])));
    const lim = Math.cos(Math.min(Math.PI, maxAng + (12 * Math.PI) / 180));
    splineCache = splineMatrix(U, gridPoints().map((g) => (g && g[2] >= lim ? g : null)));
  }
  return splineCache;
}

function scaled(v: ArrayLike<number>): Float64Array {
  let m = 0;
  for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
  return Float64Array.from(v, (x) => x / (m || 1));
}

export default function TRFBackward() {
  const [snr, setSnr] = useState(-15);
  const [interf, setInterf] = useState(30);
  const [lagMs, setLagMs] = useState(188);
  const dSnr = useDebounced(snr);
  const dInterf = useDebounced(interf);

  const fit = useMemo(() => {
    const sim = simulateMulti({ nTrials: MINUTES, trialSec: 60, fs: FS, snrDb: dSnr, interfDb: dInterf, seed: 2 });
    const c = trfCovs(sim.trials, 0, 0.25, FS, -1);
    const train = Array.from({ length: MINUTES - 2 }, (_, i) => i);
    const cv = crossvalCurve(c, sim.trials, TRF_LAMBDAS, train);
    const best = cv.indexOf(Math.max(...cv));
    const W = fitFromCovs(c, train, TRF_LAMBDAS[best]);
    let rTest = 0;
    for (const i of [MINUTES - 2, MINUTES - 1]) rTest += pearson(predict(sim.trials[i].response, c.lags, W, 1, FS)[0], sim.trials[i].stimulus[0]) / 2;
    const pat = haufePatternsFull(c, train, W);
    return { c, cv, best, W, rTest, pat };
  }, [dSnr, dInterf]);

  const L = fit.c.lags.length;
  const lagIdx = fit.pat.lagsMs.reduce((b, v, i) => (Math.abs(v - lagMs) < Math.abs(fit.pat.lagsMs[b] - lagMs) ? i : b), 0);
  // weights at that lag: backward lag index runs over −250 … 0 ms, the forward one is reversed
  const w = Float64Array.from({ length: 16 }, (_, ch) => fit.W[1 + (L - 1 - lagIdx) * 16 + ch]);
  const p = Float64Array.from(fit.pat.pattern, (row) => row[lagIdx]);
  const ts = speechTopography();
  const to = ocularTopography();
  const S = spline();
  const el = SIM_CHANNELS.map(([name, u]) => ({ u, name, label: true, highlight: FRONT.includes(SIM_CHANNELS.findIndex(([m]) => m === name)) }));
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio per channel" value={snr} min={-30} max={0} step={1} unit="dB" onChange={setSnr} />
        <Slider label="Eye-movement-like interference" value={interf} min={0} max={40} step={1} unit="dB" onChange={setInterf} />
        <Slider label="Lag shown" value={lagMs} min={0} max={250} step={31.25} format={(v) => Math.round(fit.pat.lagsMs[fit.pat.lagsMs.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(fit.pat.lagsMs[b] - v) ? i : b), 0)]).toString()} unit="ms" onChange={setLagMs} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))' }}>
        <HeadMap values={interpolate(S, scaled(w))} vmax={1} unit="relative" electrodes={el} title={`Decoder weights, EEG ${Math.round(fit.pat.lagsMs[lagIdx])} ms after`} />
        <HeadMap values={interpolate(S, scaled(p))} vmax={1} unit="relative" electrodes={el} title="Haufe pattern" />
        <HeadMap values={interpolate(S, scaled(ts))} vmax={1} unit="relative" electrodes={el} title="Speech source (true)" />
        <HeadMap values={interpolate(S, scaled(to))} vmax={1} unit="relative" electrodes={el} title="Interference (true)" />
      </div>
      <div className="demo-readout">
        <span>
          λ = {fmtLambda(TRF_LAMBDAS[fit.best])} (leave-one-out on {MINUTES - 2} min); envelope reconstruction r on 2 held-out minutes = <b>{fmt(fit.rTest, 3)}</b>
        </span>
        <span>
          share of |value| at Fp1, Fp2, F7, F8 (outlined): weights <b>{fmt(share(w, FRONT), 2)}</b>, pattern <b>{fmt(share(p, FRONT), 2)}</b>, speech source{' '}
          {fmt(share(ts, FRONT), 2)}
        </span>
        <span>
          r with the speech source map: weights <b>{fmt(pearson(w, ts), 2)}</b>, pattern <b>{fmt(pearson(p, ts), 2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated, not recorded: one frontocentral source follows the envelope through the TRF of the forward demo; a slow, eye-movement-like source
        (frontal-pole maximum, unrelated to the speech) and independent pink noise at each channel are added. {MINUTES} minutes at {FS} Hz; the decoder
        uses the EEG 0 to 250 ms after each envelope sample. Maps are scaled to their own maximum; the sign of a map at one lag follows the TRF
        deflection at that lag (negative around the N1-like 100 ms). The pattern is Cov(EEG)·w / Var(reconstruction) with the full covariance of the
        lagged EEG.
      </p>
      <CodeBlock
        title="mTRFpy equivalent (same simulation)"
        code={backwardCode({ minutes: MINUTES, snrDb: dSnr, interfDb: dInterf, lambdas: TRF_LAMBDAS, seed: 2, lagMs: Math.round(fit.pat.lagsMs[lagIdx]) })}
      />
    </div>
  );
}
