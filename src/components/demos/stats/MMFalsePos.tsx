/**
 * Simulated: false-positive rate of the condition effect when images (items) vary and when the
 * effect varies across participants, with no true effect. Each simulated experiment: N participants
 * see M images per condition once; amplitude = participant intercept + participant slope × cond +
 * image effect + trial noise. Analyses: by-participant paired t-test on condition means (F1),
 * likelihood-ratio tests of three mixed models (ML fits, χ²(1)).
 */
import { useEffect, useRef, useState } from 'react';
import { fmt, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { chi2df1Upper, crossProducts, fitCrossedLmm, keepFixed, type RandomTerm } from '../../../lib/dsp/crossedLmm';
import { gaussian, rng } from '../../../lib/dsp/random';
import { tTestRel } from '../../../lib/dsp/stats';
import { HBars, wilson } from './statsYShared';
import { mmFalsePosCode } from './code/mixedModels';

const SD_INTERCEPT = 3;
const SD_RESID = 6;
type NSim = '100' | '200' | '500';

export interface FpParams {
  nSubj: number;
  nItems: number;
  sdItem: number;
  sdSlope: number;
}

const ANALYSES = [
  { key: 'f1', label: 'paired t-test on participant means', color: 'var(--c-pitfall)' },
  { key: 'int', label: 'LMM (1 | participant)', color: 'var(--c-pitfall)' },
  { key: 'slope', label: 'LMM (1 + cond || participant)', color: 'var(--c-decide)' },
  { key: 'crossed', label: 'LMM … + (1 | image)', color: 'var(--accent)' },
] as const;
type Key = (typeof ANALYSES)[number]['key'];

/** One simulated experiment under H0; returns the p-value of each analysis. */
export function simulateOnce(p: FpParams, g: () => number): Record<Key, number> {
  const { nSubj: N, nItems: M } = p;
  const n = N * 2 * M;
  const s = new Int32Array(n);
  const item = new Int32Array(n);
  const c = new Float64Array(n);
  const y = new Float64Array(n);
  const X = new Float64Array(2 * n);
  const bi = Array.from({ length: 2 * M }, () => p.sdItem * g());
  const cond = Array.from({ length: N }, () => [0, 0]);
  let k = 0;
  for (let a = 0; a < N; a++) {
    const b0 = SD_INTERCEPT * g();
    const b1 = p.sdSlope * g();
    for (let b = 0; b < 2 * M; b++) {
      const cc = b < M ? -0.5 : 0.5;
      s[k] = a;
      item[k] = b;
      c[k] = cc;
      y[k] = b0 + b1 * cc + bi[b] + SD_RESID * g();
      X[2 * k] = 1;
      X[2 * k + 1] = cc;
      cond[a][b < M ? 0 : 1] += y[k] / M;
      k++;
    }
  }
  const f1 = tTestRel(
    cond.map((r) => r[1]),
    cond.map((r) => r[0]),
  ).p;
  const tS: RandomTerm = { name: 'participant', group: s, nLevels: N };
  const tSc: RandomTerm = { name: 'participant × cond', group: s, nLevels: N, covariate: c };
  const tI: RandomTerm = { name: 'image', group: item, nLevels: 2 * M };
  const lrt = (terms: RandomTerm[]) => {
    const cp = crossProducts({ y, X, p: 2, terms });
    const full = fitCrossedLmm(cp, { reml: false, fast: true });
    const red = fitCrossedLmm(keepFixed(cp, [0]), { reml: false, fast: true, fastStep: 0.05, starts: [Array.from(full.theta, (t) => Math.max(t, 0.02))] });
    return chi2df1Upper(Math.max(0, red.deviance - full.deviance));
  };
  return { f1, int: lrt([tS]), slope: lrt([tS, tSc]), crossed: lrt([tS, tSc, tI]) };
}

export default function MMFalsePos() {
  const [nSubj, setNSubj] = useState(24);
  const [nItems, setNItems] = useState(12);
  const [sdItem, setSdItem] = useState(2);
  const [sdSlope, setSdSlope] = useState(2);
  const [nSim, setNSim] = useState<NSim>('200');
  const [seed, setSeed] = useState(1);
  const [state, setState] = useState<{ done: number; total: number; hits: Record<Key, number>; params: FpParams } | null>(null);
  const [running, setRunning] = useState(false);
  const runId = useRef(0);

  const params: FpParams = { nSubj, nItems, sdItem, sdSlope };
  const run = () => {
    const id = ++runId.current;
    const total = Number(nSim);
    const g = gaussian(rng(1000 + seed));
    const hits: Record<Key, number> = { f1: 0, int: 0, slope: 0, crossed: 0 };
    const p = { ...params };
    let done = 0;
    setRunning(true);
    setState({ done, total, hits: { ...hits }, params: p });
    const step = () => {
      if (id !== runId.current) return;
      const t0 = performance.now();
      while (done < total && performance.now() - t0 < 60) {
        const r = simulateOnce(p, g);
        for (const a of ANALYSES) if (r[a.key] < 0.05) hits[a.key]++;
        done++;
      }
      setState({ done, total, hits: { ...hits }, params: p });
      if (done < total) setTimeout(step, 0);
      else setRunning(false);
    };
    setTimeout(step, 10);
  };
  useEffect(
    () => () => {
      runId.current++;
    },
    [],
  );
  const stop = () => {
    runId.current++;
    setRunning(false);
  };
  const stale = state && JSON.stringify(state.params) !== JSON.stringify(params);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={8} max={40} step={4} onChange={setNSubj} />
        <Slider label="Images per condition" value={nItems} min={4} max={30} step={2} onChange={setNItems} />
        <Slider label="SD of image effects" value={sdItem} min={0} max={4} step={0.5} unit="µV" onChange={setSdItem} />
        <Slider label="SD of participants’ condition effects" value={sdSlope} min={0} max={4} step={0.5} unit="µV" onChange={setSdSlope} />
      </div>
      <div className="demo-controls">
        <Segmented<NSim>
          label="Simulated experiments"
          options={[
            { value: '100', label: '100' },
            { value: '200', label: '200' },
            { value: '500', label: '500' },
          ]}
          value={nSim}
          onChange={setNSim}
        />
        <div>
          <div className="demo-sub">&nbsp;</div>
          {running ? (
            <button type="button" className="demo-button" onClick={stop}>
              Stop
            </button>
          ) : (
            <button
              type="button"
              className="demo-button"
              onClick={() => {
                setSeed((x) => x + 1);
                run();
              }}
            >
              Run simulations
            </button>
          )}
        </div>
      </div>
      {state ? (
        <>
          <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
            Proportion of experiments with p &lt; 0.05 for the condition effect (true effect = 0), with 95% intervals
          </div>
          <HBars
            label="False-positive rate of each analysis"
            rows={ANALYSES.map((a) => {
              const k = state.hits[a.key];
              const [lo, hi] = wilson(k, Math.max(1, state.done));
              return { label: a.label, value: state.done ? k / state.done : 0, lo, hi, color: a.color, note: state.done ? `${fmt((100 * k) / state.done, 2)}%` : '–' };
            })}
            domain={[0, Math.max(0.2, ...ANALYSES.map((a) => (state.done ? wilson(state.hits[a.key], state.done)[1] : 0)))]}
            ref={{ x: 0.05, label: 'α = 0.05' }}
            xLabel="false-positive rate"
            format={(v) => `${Math.round(v * 100)}%`}
            labelWidth={250}
          />
          <div className="demo-readout">
            <span>
              {state.done} of {state.total} experiments{running ? '…' : ''} ({state.params.nSubj} participants × {2 * state.params.nItems} images, image SD{' '}
              {state.params.sdItem} µV, participant effect SD {state.params.sdSlope} µV)
              {stale && !running ? ' — settings changed: run again' : ''}
            </span>
          </div>
        </>
      ) : (
        <p className="demo-readout">Press “Run simulations” (about 10 s for 200 experiments with the default settings).</p>
      )}
      <p className="demo-note">
        Every participant sees every image once; participant intercept SD {SD_INTERCEPT} µV and trial noise SD {SD_RESID} µV are fixed. The image
        effects are drawn once per experiment and shared by all participants, so with few images the two sets differ by chance in every experiment. The
        mixed-model p-values are likelihood-ratio tests of ML fits with and without the condition effect.
      </p>
      <CodeBlock title="statsmodels equivalent (one simulated experiment)" code={mmFalsePosCode(params)} />
    </div>
  );
}
