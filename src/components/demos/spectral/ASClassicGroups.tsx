/**
 * Simulated replications of a small depressed-vs-control comparison of frontal alpha asymmetry, in
 * the spirit of Henriques & Davidson (1991). Not the original recordings: each simulated study draws
 * n participants per group from populations whose true difference and score reliability are set by
 * the reader, and the demo shows how often such studies reach p < .05, in which direction, and how
 * large the significant effects look.
 */
import { useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { asymmetryGroupsCode } from './code/asymmetry';

const N_STUDIES = 200;
const D_MAX = 2.5; // histogram range of observed d: ±D_MAX
const BIN = 0.1;

/* ---- Student t distribution (regularized incomplete beta, Numerical Recipes style) ---- */
function lgamma(x: number): number {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x;
  const tmp = x + 5.5 - (x + 0.5) * Math.log(x + 5.5);
  let ser = 1.000000000190015;
  for (const ci of c) ser += ci / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}
function betacf(a: number, b: number, x: number): number {
  const TINY = 1e-30;
  let c = 1;
  let d = 1 - ((a + b) * x) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 200; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-12) break;
  }
  return h;
}
function ibeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (bt * betacf(a, b, x)) / a : 1 - (bt * betacf(b, a, 1 - x)) / b;
}
/** Two-sided p-value of a t statistic with df degrees of freedom. */
export const pTwoSided = (t: number, df: number) => ibeta(df / 2, 0.5, df / (df + t * t));
/** Critical |t| for a two-sided test at alpha = .05 (bisection). */
export function tCrit(df: number): number {
  let lo = 0;
  let hi = 50;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (pTwoSided(mid, df) > 0.05) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}
/** Standard normal CDF (Abramowitz & Stegun 7.1.26 via erf). */
function phi(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf);
}

export default function ASClassicGroups() {
  const [ready, setReady] = useState(false);
  const [n, setN] = useState(14);
  const [d, setD] = useState(0.2);
  const [rel, setRel] = useState(0.7);
  const [seed, setSeed] = useState(1);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const randn = gaussian(rng(1000 + seed));
    const df = 2 * n - 2;
    const tc = tCrit(df);
    const k = Math.sqrt(rel);
    const e = Math.sqrt(1 - rel);
    // Observed score = sqrt(rel) * true score + sqrt(1 - rel) * error (unit SD); controls' true mean is d higher.
    const ds: number[] = [];
    let sigPos = 0;
    let sigNeg = 0;
    let sumSig = 0;
    for (let s = 0; s < N_STUDIES; s++) {
      const ctl = Array.from({ length: n }, () => k * (d + randn()) + e * randn());
      const dep = Array.from({ length: n }, () => k * randn() + e * randn());
      const m1 = ctl.reduce((a, v) => a + v, 0) / n;
      const m2 = dep.reduce((a, v) => a + v, 0) / n;
      const v1 = ctl.reduce((a, v) => a + (v - m1) ** 2, 0) / (n - 1);
      const v2 = dep.reduce((a, v) => a + (v - m2) ** 2, 0) / (n - 1);
      const sp = Math.sqrt((v1 + v2) / 2);
      const dObs = (m1 - m2) / sp;
      const t = dObs * Math.sqrt(n / 2);
      ds.push(dObs);
      if (Math.abs(t) > tc) {
        if (t > 0) sigPos++;
        else sigNeg++;
        sumSig += Math.abs(dObs);
      }
    }
    const nb = Math.round((2 * D_MAX) / BIN);
    const counts = new Array(nb).fill(0);
    for (const v of ds) counts[Math.min(nb - 1, Math.max(0, Math.floor((v + D_MAX) / BIN)))]++;
    // Step outline of the histogram.
    const hx: number[] = [];
    const hy: number[] = [];
    counts.forEach((c, i) => {
      hx.push(-D_MAX + i * BIN, -D_MAX + (i + 1) * BIN);
      hy.push(c, c);
    });
    const dCrit = tc * Math.sqrt(2 / n);
    const dExp = d * k;
    const ns = Array.from({ length: 96 }, (_, i) => 10 + 2 * i);
    const power = ns.map((m) => {
      const tcm = tCrit(2 * m - 2);
      const delta = dExp * Math.sqrt(m / 2);
      return 1 - phi(tcm - delta) + phi(-tcm - delta);
    });
    const mean = ds.reduce((a, v) => a + v, 0) / ds.length;
    return { hx, hy, dCrit, dExp, sigPos, sigNeg, meanSig: sigPos + sigNeg ? sumSig / (sigPos + sigNeg) : NaN, ns, power, mean };
  }, [ready, n, d, rel, seed]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Participants per group" value={n} min={8} max={200} step={2} onChange={setN} />
      <Slider label="True difference, controls − depressed (d)" value={d} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setD} />
      <Slider label="Reliability of the score" value={rel} min={0.3} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setRel} />
      <div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>Run 200 new studies</button>
      </div>
    </div>
  );
  const code = <CodeBlock code={asymmetryGroupsCode({ n, d, rel })} />;
  if (!res) return <div>{controls}<p className="demo-readout">Simulating…</p>{code}</div>;

  const ymax = Math.max(5, ...res.hy) * 1.1;
  const pct = (v: number) => `${Math.round((100 * v) / N_STUDIES)}%`;
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Observed d in {N_STUDIES} simulated studies</div>
          <LinePlot
            x={res.hx}
            width={400}
            height={250}
            xDomain={[-D_MAX, D_MAX]}
            yDomain={[0, ymax]}
            xLabel="observed d (controls − depressed)"
            yLabel="studies"
            spans={[
              { x0: -D_MAX, x1: -res.dCrit, label: 'p < .05', color: 'var(--c-pitfall)' },
              { x0: res.dCrit, x1: D_MAX, label: 'p < .05', color: 'var(--c-choose)' },
            ]}
            series={[{ y: res.hy, color: 'var(--accent)' }]}
            vlines={[{ x: res.dExp, label: 'expected' }]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Power at this true effect and reliability</div>
          <LinePlot
            x={res.ns}
            width={400}
            height={250}
            yDomain={[0, 1]}
            xLabel="participants per group"
            yLabel="power (p < .05)"
            series={[{ y: res.power, color: 'var(--c-choose)' }]}
            vlines={[{ x: n, label: `n = ${n}` }]}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>expected d = d × √reliability = <b>{res.dExp.toFixed(2)}</b>; mean observed d = <b>{res.mean.toFixed(2)}</b></span>
        <span>significant in the expected direction: <b>{pct(res.sigPos)}</b>; in the opposite direction: <b>{pct(res.sigNeg)}</b></span>
        <span>mean |d| among significant studies: <b>{Number.isFinite(res.meanSig) ? res.meanSig.toFixed(2) : '–'}</b></span>
      </div>
      {code}
    </div>
  );
}
