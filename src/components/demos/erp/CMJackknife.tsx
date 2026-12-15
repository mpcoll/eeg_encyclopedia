/**
 * Detecting a latency difference between two conditions: single-participant latency scores with a
 * paired t test, against the jackknife (scores of leave-one-out grand averages, t divided by n − 1;
 * Miller, Patterson & Ulrich, 1998; Ulrich & Miller, 2001), for peak, 50% peak and 50% area latency.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { jackknifeT, leaveOneOut } from '../../../lib/dsp/erpMeasures';
import { pTwoSided, tTestRel } from '../../../lib/dsp/stats';
import { Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { CMP_TIMES, simulateAverage, type CmpSimParams } from './cmpSim';
import { MEASURES, finite, mean, sd, type MeasureId } from './cmpMeasures';
import { jackknifeCode } from './code/compareErp';

const N_EXP = 200;
const WIN = { t0: 0.2, t1: 0.7 };
const KINDS: MeasureId[] = ['peakLat', 'fpl', 'fal'];

interface Cell {
  meanEst: number;
  sdEst: number;
  pctSig: number;
}

export default function CMJackknife() {
  const [ready, setReady] = useState(false);
  const [nSub, setNSub] = useState(16);
  const [nTrials, setNTrials] = useState(30);
  const [noise, setNoise] = useState(15);
  const [delta, setDelta] = useState(20);
  const [spread, setSpread] = useState(30);
  useEffect(() => setReady(true), []);

  const sim = useDeferredValue(useMemo(() => ({ nSub, nTrials, noise, delta, spread }), [nSub, nTrials, noise, delta, spread]));

  const res = useMemo(() => {
    if (!ready) return null;
    const { nSub: n, nTrials: nt, noise: ns, delta: dl, spread: sp } = sim;
    const randn = gaussian(rng(4242));
    const est: Record<string, { single: number[]; jack: number[]; sigS: number; sigJ: number }> = Object.fromEntries(
      KINDS.map((k) => [k, { single: [], jack: [], sigS: 0, sigJ: 0 }]),
    );
    const base: CmpSimParams = { amp: 10, lat: 0.4, width: 0.07, slow: 0, jitter: 0, nTrials: nt, noise: ns, lowpass: 0 };
    for (let e = 0; e < N_EXP; e++) {
      const lats = Array.from({ length: n }, () => 0.4 + (sp / 1000) * randn());
      const A = lats.map((l) => simulateAverage({ ...base, lat: l }, randn));
      const B = lats.map((l) => simulateAverage({ ...base, lat: l + dl / 1000 }, randn));
      const looA = leaveOneOut(A);
      const looB = leaveOneOut(B);
      for (const k of KINDS) {
        const f = MEASURES[k].f;
        const sa: number[] = [];
        const sb: number[] = [];
        for (let i = 0; i < n; i++) {
          const a = f(A[i], CMP_TIMES, WIN);
          const b = f(B[i], CMP_TIMES, WIN);
          if (Number.isFinite(a) && Number.isFinite(b)) (sa.push(a), sb.push(b));
        }
        const r = est[k];
        if (sa.length > 2) {
          r.single.push(mean(sb) - mean(sa));
          if (tTestRel(sb, sa).p < 0.05) r.sigS++;
        }
        const J = finite(Array.from({ length: n }, (_, i) => f(looB[i], CMP_TIMES, WIN) - f(looA[i], CMP_TIMES, WIN)));
        if (J.length > 2) {
          const jt = jackknifeT(J);
          r.jack.push(jt.mean);
          if (Number.isFinite(jt.t) && pTwoSided(jt.t, jt.df) < 0.05) r.sigJ++;
          else if (!Number.isFinite(jt.t) && jt.mean !== 0) r.sigJ++; // zero spread across leave-one-out scores
        }
      }
    }
    const cells = Object.fromEntries(
      KINDS.map((k) => {
        const r = est[k];
        const single: Cell = { meanEst: mean(r.single), sdEst: sd(r.single), pctSig: (100 * r.sigS) / N_EXP };
        const jack: Cell = { meanEst: mean(r.jack), sdEst: sd(r.jack), pctSig: (100 * r.sigJ) / N_EXP };
        return [k, { single, jack }];
      }),
    ) as Record<MeasureId, { single: Cell; jack: Cell }>;
    return cells;
  }, [ready, sim]);

  const sigLabel = delta === 0 ? 'False positives (p < .05)' : 'Power (p < .05)';

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True latency difference" value={delta} min={0} max={40} step={5} unit="ms" onChange={setDelta} />
        <Slider label="Participants" value={nSub} min={8} max={40} step={4} onChange={setNSub} />
        <Slider label="Trials per condition" value={nTrials} min={10} max={80} step={10} onChange={setNTrials} />
        <Slider label="Single-trial noise (SD)" value={noise} min={5} max={30} step={5} unit="µV" onChange={setNoise} />
        <Slider label="Latency spread across participants (SD)" value={spread} min={0} max={60} step={10} unit="ms" onChange={setSpread} />
      </div>
      {res ? (
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th>Latency measure</th>
                <th>Scoring</th>
                <th>Mean estimated difference</th>
                <th>SD across experiments</th>
                <th>{sigLabel}</th>
              </tr>
            </thead>
            <tbody>
              {KINDS.flatMap((k) =>
                (['single', 'jack'] as const).map((m) => {
                  const c = res[k][m];
                  return (
                    <tr key={`${k}${m}`}>
                      {m === 'single' && <td rowSpan={2}>{MEASURES[k].label}</td>}
                      <td>{m === 'single' ? 'Each participant' : 'Jackknife'}</td>
                      <td>{c.meanEst.toFixed(1)} ms</td>
                      <td>{c.sdEst.toFixed(1)} ms</td>
                      <td>
                        <b>{c.pctSig.toFixed(0)}%</b>
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="demo-note">Computing…</p>
      )}
      <p className="demo-note">
        Simulated: {N_EXP} experiments. In each, every participant has a P3 (10 µV, at a latency drawn around 400 ms) in conditions A and B, later in B
        by the true difference; latencies are measured from 200 to 700 ms. Each participant: a paired t test on single-participant latencies. Jackknife:
        latencies of the {nSub} leave-one-out grand averages, t divided by n − 1 (Ulrich &amp; Miller, 2001).
      </p>
      <CodeBlock
        code={jackknifeCode({ nExp: N_EXP, nSubjects: nSub, nTrials, noise, deltaMs: delta, subjLatSdMs: spread })}
        note="The random numbers differ from the demo's; with 200 simulated experiments, percentages vary by several points from run to run."
      />
    </div>
  );
}
