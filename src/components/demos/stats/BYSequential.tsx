/**
 * Sequential testing. Top: real ERP CORE effects, the JZS Bayes factor and the p-value recomputed
 * as participants are added one at a time (in a shuffled order). Bottom: simulated studies that
 * stop at the first p < 0.05 or at the first BF₁₀ ≥ 10 / ≤ 1/10, with a true effect δ (0 = H₀).
 */
import { useMemo, useState } from 'react';
import { fmt, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { jzsLogBf10 } from '../../../lib/dsp/bayesStats';
import { tCdf } from '../../../lib/dsp/effectSize';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Legend, WrapSeg } from '../glm/glmShared';
import { diffOf, HBars, loadEffects, useLoaded } from './statsYShared';
import { effectShort } from './BYRealBF';
import { bayesSeqCode } from './code/bayesian';

const N_MIN = 10;
const N_SIM = 1000;
const LOG10 = Math.log(10);

function shuffle(n: number, seed: number): number[] {
  const r = rng(seed);
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx;
}

/** Running t statistic for prefixes of x (n ≥ 3). */
function runningT(x: number[]): number[] {
  let s = 0;
  let s2 = 0;
  return x.map((v, i) => {
    s += v;
    s2 += v * v;
    const n = i + 1;
    if (n < 3) return NaN;
    const m = s / n;
    const varr = (s2 - n * m * m) / (n - 1);
    return m / Math.sqrt(varr / n);
  });
}

export interface SeqSimResult {
  pStop: number;
  bfH1: number;
  bfH0: number;
  bfNone: number;
  meanNBf: number;
}

/**
 * |t| thresholds per n: BF₁₀ is increasing in |t| for fixed n, so BF₁₀ ≥ 10 ⇔ |t| ≥ hi[n] and
 * BF₁₀ ≤ 1/10 ⇔ |t| ≤ lo[n] (lo = −1 when even t = 0 gives BF₁₀ > 1/10); crit[n] is the two-sided
 * 5% critical value.
 */
export function seqThresholds(nMax: number, r: number): { hi: Float64Array; lo: Float64Array; crit: Float64Array } {
  const hi = new Float64Array(nMax + 1);
  const lo = new Float64Array(nMax + 1);
  const crit = new Float64Array(nMax + 1);
  const opt = { step: 0.05, uMin: -9, uMax: 24 };
  const solve = (n: number, target: number) => {
    let a = 0;
    let b = 20;
    for (let i = 0; i < 30; i++) {
      const m = (a + b) / 2;
      if (jzsLogBf10(m, n, r, opt) < target) a = m;
      else b = m;
    }
    return (a + b) / 2;
  };
  for (let n = 3; n <= nMax; n++) {
    hi[n] = solve(n, Math.log(10));
    lo[n] = jzsLogBf10(0, n, r, opt) > Math.log(0.1) ? -1 : solve(n, Math.log(0.1));
    let a = 0;
    let b = 50;
    for (let i = 0; i < 60; i++) {
      const m = (a + b) / 2;
      if (2 * (1 - tCdf(m, n - 1)) > 0.05) a = m;
      else b = m;
    }
    crit[n] = (a + b) / 2;
  }
  return { hi, lo, crit };
}

/** Simulated sequential studies: n from N_MIN to nMax, one participant at a time. */
export function simulateSequential(delta: number, nMax: number, r: number, seed: number, nSim = N_SIM): SeqSimResult {
  const g = gaussian(rng(seed));
  const th = seqThresholds(nMax, r);
  let pStop = 0;
  let bfH1 = 0;
  let bfH0 = 0;
  let nSum = 0;
  for (let k = 0; k < nSim; k++) {
    const x = Array.from({ length: nMax }, () => delta + g());
    const t = runningT(x);
    let pDone = false;
    let bfDone = false;
    for (let n = N_MIN; n <= nMax; n++) {
      const at = Math.abs(t[n - 1]);
      if (!pDone && at > th.crit[n]) {
        pStop++;
        pDone = true;
      }
      if (!bfDone) {
        if (at >= th.hi[n]) {
          bfH1++;
          bfDone = true;
          nSum += n;
        } else if (at <= th.lo[n]) {
          bfH0++;
          bfDone = true;
          nSum += n;
        }
      }
      if (pDone && bfDone) break;
    }
    if (!bfDone) nSum += nMax;
  }
  return {
    pStop: pStop / nSim,
    bfH1: bfH1 / nSim,
    bfH0: bfH0 / nSim,
    bfNone: (nSim - bfH1 - bfH0) / nSim,
    meanNBf: nSum / nSim,
  };
}

export default function BYSequential() {
  const { data, error } = useLoaded(loadEffects);
  const [id, setId] = useState('n400_100_200');
  const [seed, setSeed] = useState(1);
  const [delta, setDelta] = useState(0);
  const [nMax, setNMax] = useState(150);
  const [simSeed, setSimSeed] = useState(1);
  const eff = data?.find((e) => e.id === id) ?? null;

  const real = useMemo(() => {
    if (!eff) return null;
    const d = diffOf(eff);
    const order = seed === 1 ? d.map((_, i) => i) : shuffle(d.length, seed);
    const x = order.map((i) => d[i]);
    const t = runningT(x);
    const ns: number[] = [];
    const lbf: number[] = [];
    const lp: number[] = [];
    for (let n = 3; n <= x.length; n++) {
      ns.push(n);
      lbf.push(Math.max(-3, Math.min(8, jzsLogBf10(t[n - 1], n) / LOG10)));
      lp.push(-Math.log10(2 * (1 - tCdf(Math.abs(t[n - 1]), n - 1))));
    }
    const firstAbove = ns.find((_, i) => lbf[i] >= 1);
    const firstBelow = ns.find((_, i) => lbf[i] <= -1);
    const firstP = ns.find((_, i) => lp[i] >= -Math.log10(0.05));
    return {
      ns,
      lbf,
      lp,
      firstAbove,
      firstBelow,
      firstP,
      finalLbf: jzsLogBf10(t[x.length - 1], x.length) / LOG10,
    };
  }, [eff, seed]);

  const sim = useMemo(() => simulateSequential(delta, nMax, Math.SQRT1_2, 500 + simSeed), [delta, nMax, simSeed]);

  const code = (
    <CodeBlock
      title="pingouin / SciPy equivalent"
      code={bayesSeqCode({
        id,
        label: eff ? effectShort(eff) : id,
        delta,
        nMax,
      })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  return (
    <div>
      {data && eff && real ? (
        <>
          <div className="demo-controls">
            <WrapSeg<string>
              label="Effect (ERP CORE)"
              options={data.map((e) => ({
                value: e.id,
                label: effectShort(e),
              }))}
              value={id}
              onChange={setId}
            />
            <div>
              <div className="demo-sub">Order of participants</div>
              <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
                Shuffle
              </button>{' '}
              <button type="button" className="demo-button" onClick={() => setSeed(1)} disabled={seed === 1}>
                File order
              </button>
            </div>
          </div>
          <div className="demo-panel-title">Evidence as participants are added (log₁₀ BF₁₀ clipped to [−3, 8]; −log₁₀ p)</div>
          <LinePlot
            x={real.ns}
            series={[
              { y: real.lbf, label: 'log₁₀ BF₁₀', color: 'var(--accent)' },
              { y: real.lp, label: '−log₁₀ p', color: 'var(--c-pitfall)' },
              {
                y: real.ns.map(() => 1),
                color: 'var(--c-decide)',
                dashed: true,
              },
              {
                y: real.ns.map(() => -1),
                color: 'var(--c-decide)',
                dashed: true,
              },
              {
                y: real.ns.map(() => -Math.log10(0.05)),
                color: 'var(--c-pitfall)',
                dashed: true,
              },
            ]}
            xLabel="participants so far"
            yLabel="evidence"
            height={250}
          />
          <Legend
            items={[
              { label: 'log₁₀ BF₁₀ (r = 0.707)', color: 'var(--accent)' },
              {
                label: 'BF₁₀ = 10 or 1/10',
                color: 'var(--c-decide)',
                dashed: true,
              },
              { label: '−log₁₀ p', color: 'var(--c-pitfall)' },
              { label: 'p = 0.05', color: 'var(--c-pitfall)', dashed: true },
            ]}
          />
          <div className="demo-readout">
            <span>
              {seed === 1 ? 'file order' : `shuffle ${seed - 1}`}: BF₁₀ first ≥ 10 at n = <b>{real.firstAbove ?? '–'}</b>, first ≤ 1/10 at n = <b>{real.firstBelow ?? '–'}</b>; p
              first &lt; 0.05 at n = <b>{real.firstP ?? '–'}</b>; with all {real.ns[real.ns.length - 1]} participants log₁₀ BF₁₀ = {fmt(real.finalLbf, 2)}
            </span>
          </div>
        </>
      ) : (
        <p className="demo-readout">Loading ERP CORE effects…</p>
      )}
      <div className="demo-panel-title" style={{ marginTop: '1rem' }}>
        Simulated sequential studies: look after every participant from n = {N_MIN} to {nMax}, stop at the first decision ({N_SIM} studies)
      </div>
      <div className="demo-controls">
        <Slider label="True effect δ (0 = H₀ true)" value={delta} min={0} max={0.8} step={0.05} format={(v) => v.toFixed(2)} onChange={setDelta} />
        <Slider label="Maximum participants" value={nMax} min={20} max={200} step={10} onChange={setNMax} />
        <div>
          <div className="demo-sub">&nbsp;</div>
          <button type="button" className="demo-button" onClick={() => setSimSeed((s) => s + 1)}>
            New studies
          </button>
        </div>
      </div>
      <HBars
        label="Outcome of simulated sequential studies"
        rows={[
          {
            label: 'p < 0.05 at some look',
            value: sim.pStop,
            color: 'var(--c-pitfall)',
          },
          {
            label: 'BF₁₀ ≥ 10 at some look (H₁)',
            value: sim.bfH1,
            color: 'var(--accent)',
          },
          {
            label: 'BF₁₀ ≤ 1/10 first (H₀)',
            value: sim.bfH0,
            color: 'var(--c-decide)',
          },
          {
            label: `undecided at n = ${nMax}`,
            value: sim.bfNone,
            color: 'var(--text-muted)',
          },
        ]}
        domain={[0, 1]}
        ref={delta === 0 ? { x: 0.05, label: 'α' } : undefined}
        xLabel="proportion of studies"
        format={(v) => `${Math.round(v * 100)}%`}
        labelWidth={230}
      />
      <div className="demo-readout">
        <span>
          {delta === 0 ? 'H₀ is true: ' : `true δ = ${delta.toFixed(2)}: `}
          stopping at the first p &lt; 0.05 ends <b>{fmt(sim.pStop * 100, 2)}%</b> of studies with a ‘significant’ result; the Bayes-factor design ends{' '}
          <b>{fmt(sim.bfH1 * 100, 2)}%</b> at BF₁₀ ≥ 10 and <b>{fmt(sim.bfH0 * 100, 2)}%</b> at BF₁₀ ≤ 1/10, after {fmt(sim.meanNBf, 3)} participants on average
        </span>
      </div>
      <p className="demo-note">
        Each simulated participant contributes one standardized difference score drawn from N(δ, 1). The p-value rule keeps testing until p &lt; 0.05 or the maximum; the
        Bayes-factor rule (JZS, r = 0.707) stops at whichever threshold comes first. The Bayes factor is computed once per n to find the |t| at which it crosses each threshold.
      </p>
      {code}
    </div>
  );
}
