/**
 * Simulated version of Sutton, Braren, Zubin & John (1965): averaged responses to the same stimulus
 * when the participant is certain of what comes next vs when it is one of several possibilities.
 * The sensory components (N1, P2) are identical; only a positive component near 300 ms grows with
 * uncertainty. The P3 amplitude is assumed proportional to 1 − p (improbability), an illustrative
 * choice in the spirit of Duncan-Johnson & Donchin (1977), not a fit to the 1965 data.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { meanIn, rng, timeAxis } from './ecShared';
import { suttonCode } from './code/erpComponents';

const T = timeAxis(-100, 696, 4); // 250 Hz
const P3_MAX = 12;
const NOISE = 15; // µV, single-trial background EEG (white, for simplicity)
const SEED = 4;
const N1_WIN: [number, number] = [80, 120];
const P3_WIN: [number, number] = [250, 400];

/** One decimal, without a negative zero. */
const f1 = (v: number) => (Math.abs(v) < 0.05 ? 0 : v).toFixed(1);

const g = (t: number, lat: number, sd: number, amp: number) => amp * Math.exp(-0.5 * ((t - lat) / sd) ** 2);

function average(p3Amp: number, nTrials: number, seed: number): number[] {
  const r = rng(seed);
  const out = new Array(T.length).fill(0);
  for (let k = 0; k < nTrials; k++)
    for (let i = 0; i < T.length; i++) out[i] += r.gauss() * NOISE;
  return T.map((t, i) => out[i] / nTrials + g(t, 100, 20, -5) + g(t, 180, 30, 4) + g(t, 320, 70, p3Amp));
}

export default function ECClassicSutton() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [prob, setProb] = useState(0.5);
  const [nTrials, setNTrials] = useState(60);

  const res = useMemo(() => {
    if (!ready) return null;
    const certain = average(0, nTrials, SEED);
    const uncertain = average(P3_MAX * (1 - prob), nTrials, SEED + 1);
    return {
      certain,
      uncertain,
      n1c: meanIn(T, certain, ...N1_WIN),
      n1u: meanIn(T, uncertain, ...N1_WIN),
      p3c: meanIn(T, certain, ...P3_WIN),
      p3u: meanIn(T, uncertain, ...P3_WIN),
    };
  }, [ready, prob, nTrials]);

  const code = <CodeBlock code={suttonCode({ prob, nTrials, noise: NOISE, p3Max: P3_MAX, seed: SEED })} title="MNE-Python equivalent of the current settings" />;
  const controls = (
    <div className="demo-controls">
      <Slider label="Probability of the stimulus, when uncertain" value={prob} min={0.1} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setProb} />
      <Slider label="Trials averaged per condition" value={nTrials} min={5} max={200} step={5} onChange={setNTrials} />
    </div>
  );
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  return (
    <div>
      {controls}
      <LinePlot
        x={T}
        series={[
          { y: res.certain, color: 'var(--text-muted)', label: 'certain' },
          { y: res.uncertain, color: 'var(--accent)', label: 'uncertain' },
        ]}
        xLabel="Time after the stimulus (ms)"
        yLabel="Voltage at Cz (µV), positive up"
        yDomain={[-10, 16]}
        height={260}
        spans={[
          { x0: N1_WIN[0], x1: N1_WIN[1], label: 'N1', color: 'var(--c-math)' },
          { x0: P3_WIN[0], x1: P3_WIN[1], label: 'P3', color: 'var(--c-pitfall)' },
        ]}
      />
      <p className="demo-note">Grey: stimulus known in advance (certain). Blue: the same stimulus when it was one of the possible stimuli (uncertain).</p>
      <div className="demo-readout">
        <span>
          N1 (80–120 ms): certain <b>{f1(res.n1c)}</b> µV, uncertain <b>{f1(res.n1u)}</b> µV
        </span>
        <span>
          P3 (250–400 ms): certain <b>{f1(res.p3c)}</b> µV, uncertain <b>{f1(res.p3u)}</b> µV
        </span>
        <span>
          residual noise in each average ≈ <b>{(NOISE / Math.sqrt(nTrials)).toFixed(1)}</b> µV
        </span>
      </div>
      <p className="demo-note">
        Simulated, not the original recordings. The size of the late positivity is assumed to grow with the improbability of the stimulus (1 − p), an
        illustrative choice; Sutton et al. reported the direction of the effect, not this relation.
      </p>
      {code}
    </div>
  );
}
