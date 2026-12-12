/**
 * Real data: TFCE along time at one electrode. ERP CORE difference waves (one per participant), the
 * one-sample t at each sample, its TFCE transform with adjustable E, H and step, and pointwise
 * p-values from the permutation distribution of the maximum TFCE score (sign flips). A second plot
 * shows how the score of one sample is built from cluster extent and height across thresholds.
 */
import { useEffect, useMemo, useState } from 'react';
import { signFlips, tfceProfile, tfceScores, timeAdjacency, toGraph, ttest1samp, pFromNull, clusterTest, Workspace } from '../../../lib/dsp/tfce';
import { tQuantile } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { tfceCurveCode } from './code/tfce';
import { ERPCORE_CREDIT, ST_PARADIGMS, loadDiff, type StDiff, type StParadigm } from './tfShared';

const N_PERM = 1000;

/** Contiguous runs of true values as [first, last] index pairs. */
export function runs(mask: ArrayLike<boolean>): [number, number][] {
  const out: [number, number][] = [];
  let s = -1;
  for (let i = 0; i <= mask.length; i++) {
    if (i < mask.length && mask[i]) {
      if (s < 0) s = i;
    } else if (s >= 0) {
      out.push([s, i - 1]);
      s = -1;
    }
  }
  return out;
}

export interface CurveResult {
  times: number[];
  t: Float64Array;
  score: Float64Array;
  p: Float64Array;
  crit: number;
  nThr: number;
  clusterSig: boolean[];
  peak: number;
}

/** Power of ten to divide an axis by so that its ticks have at most four digits (0 below 10⁴). */
function axisExp(maxAbs: number): number {
  return maxAbs >= 1e4 ? Math.floor(Math.log10(maxAbs)) : 0;
}
const unitSuffix = (e: number) => (e ? ` (×10${String(e).replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)])})` : '');

/** TFCE (and, for comparison, a cluster-mass test at p < .05) along time at one channel. */
export function curveTest(d: StDiff, channel: string, E: number, H: number, step: number, nPerm = N_PERM, seed = 1): CurveResult {
  const c = d.channels.indexOf(channel);
  const X = d.diff.map((s) => s[c]);
  const n = X[0].length;
  const G = toGraph(timeAdjacency(n));
  const ws = new Workspace(n);
  const opts = { E, H, step, start: 0, tail: 0 as const };
  const t = ttest1samp(X);
  const raw = tfceScores(t, G, opts, ws);
  const flips = signFlips(X.length, nPerm, 0, seed);
  const H0 = new Float64Array(flips.length + 1);
  H0[0] = Math.max(...raw);
  flips.forEach((s, k) => {
    const sc = tfceScores(ttest1samp(X, s), G, opts, ws);
    let m = 0;
    for (const v of sc) if (v > m) m = v;
    H0[k + 1] = m;
  });
  const p = pFromNull(raw, H0, 1);
  const sorted = Float64Array.from(H0).sort();
  const crit = sorted[Math.ceil(0.95 * sorted.length) - 1];
  const score = Float64Array.from(raw, (v, i) => v * Math.sign(t[i]));
  const thr = tQuantile(0.05, X.length - 1);
  const ct = clusterTest(X, G, thr, { tail: 0, nPermutations: nPerm, seed });
  const clusterSig = new Array<boolean>(n).fill(false);
  ct.clusters.forEach((cl, i) => {
    if (ct.p[i] < 0.05) for (const k of cl.indices) clusterSig[k] = true;
  });
  let peak = 0;
  for (let i = 0; i < n; i++) if (Math.abs(t[i]) > Math.abs(t[peak])) peak = i;
  const nThr = Math.ceil(Math.max(...Array.from(t, Math.abs)) / step);
  return { times: Array.from(d.times, (v) => v * 1000), t, score, p, crit, nThr, clusterSig, peak };
}

export default function TFCurve() {
  const [paradigm, setParadigm] = useState<StParadigm>('n170');
  const [data, setData] = useState<StDiff | null>(null);
  const [E, setE] = useState(0.5);
  const [H, setH] = useState(2);
  const [step, setStep] = useState(0.1);
  const [probeMs, setProbeMs] = useState<number | null>(null);
  const cfg = ST_PARADIGMS.find((p) => p.value === paradigm)!;

  useEffect(() => {
    let live = true;
    setData(null);
    loadDiff(paradigm).then((d) => live && setData(d));
    return () => {
      live = false;
    };
  }, [paradigm]);

  const res = useMemo(() => (data ? curveTest(data, cfg.channel, E, H, step) : null), [data, cfg.channel, E, H, step]);
  const probe = useMemo(() => {
    if (!res || !data) return null;
    const i = probeMs === null ? res.peak : res.times.reduce((b, v, k) => (Math.abs(v - probeMs) < Math.abs(res.times[b] - probeMs) ? k : b), 0);
    const prof = tfceProfile(res.t, timeAdjacency(res.t.length), i, { E, H, step, tail: 0 });
    return { i, ...prof };
  }, [res, data, probeMs, E, H, step]);

  // TFCE scores grow fast with H and E (up to ~10⁸): plot them in units of a power of ten so the axis
  // ticks stay short.
  const scoreExp = res ? axisExp(Math.max(res.crit, ...Array.from(res.score, Math.abs))) : 0;
  const contrib = probe ? probe.contribution.map((v) => v / Math.max(step, 1e-9)) : [];
  const contribExp = axisExp(Math.max(0, ...contrib));

  const sigRuns = res ? runs(Array.from(res.p, (v) => v < 0.05)) : [];
  const cluRuns = res ? runs(res.clusterSig) : [];
  const fmtRun = (r: [number, number]) => `${Math.round(res!.times[r[0]])}–${Math.round(res!.times[r[1]])} ms`;
  const tc = data ? tQuantile(0.05, data.diff.length - 1) : 2;

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Effect (ERP CORE)" options={ST_PARADIGMS.map((p) => ({ value: p.value, label: `${p.label} ${p.channel}` }))} value={paradigm} onChange={(v) => { setParadigm(v); setProbeMs(null); }} />
        <Slider label="Extent exponent E" value={E} min={0} max={2} step={0.05} onChange={setE} />
        <Slider label="Height exponent H" value={H} min={0} max={4} step={0.25} onChange={setH} />
        <Slider label="Step dh" value={step} min={0.02} max={1} step={0.02} onChange={setStep} />
      </div>
      {res && probe ? (
        <>
          <LinePlot
            x={res.times}
            series={[{ y: Array.from(res.t), label: 't', color: 'var(--text-muted)' }]}
            yLabel="t"
            height={170}
            title={`t (${data!.diff.length} participants), ${cfg.contrast} at ${cfg.channel}`}
            spans={cluRuns.map((r) => ({ x0: res.times[r[0]], x1: res.times[r[1]], color: 'var(--c-decide)' }))}
            vlines={[{ x: res.times[probe.i], label: 'probe' }]}
            dots={[{ x: res.times[probe.i], y: res.t[probe.i] }]}
          />
          <LinePlot
            x={res.times}
            series={[
              { y: Array.from(res.score, (v) => v / 10 ** scoreExp), label: 'TFCE', color: 'var(--accent)' },
              { y: res.times.map(() => res.crit / 10 ** scoreExp), dashed: true, color: 'var(--c-pitfall)' },
              { y: res.times.map(() => -res.crit / 10 ** scoreExp), dashed: true, color: 'var(--c-pitfall)' },
            ]}
            xLabel="Time (ms)"
            yLabel={`TFCE score${unitSuffix(scoreExp)}`}
            height={190}
            title="TFCE score; dashed: 95th percentile of the maximum under sign flips"
            spans={sigRuns.map((r) => ({ x0: res.times[r[0]], x1: res.times[r[1]], color: 'var(--accent)' }))}
          />
          <div className="demo-controls">
            <Slider
              label="Probe time"
              value={Math.round(res.times[probe.i])}
              min={Math.round(res.times[0])}
              max={Math.round(res.times[res.times.length - 1])}
              step={4}
              unit="ms"
              onChange={setProbeMs}
            />
          </div>
          <LinePlot
            x={probe.h}
            series={[{ y: contrib.map((v) => v / 10 ** contribExp), label: 'contribution per unit h', color: 'var(--accent)' }]}
            xLabel="Threshold h (t units)"
            yLabel={`e(h)^E · h^H${unitSuffix(contribExp)}`}
            height={170}
            title={`How the score at ${Math.round(res.times[probe.i])} ms is built (t = ${res.t[probe.i].toFixed(2)}, score ${Math.abs(res.score[probe.i]).toFixed(0)})`}
            xDomain={[0, Math.max(1, Math.abs(res.t[probe.i]) * 1.05)]}
          />
          <div className="demo-readout">
            <span>
              TFCE p &lt; .05: <b>{sigRuns.length ? sigRuns.map(fmtRun).join(', ') : 'none'}</b>
            </span>
            <span>
              cluster mass (|t| &gt; {tc.toFixed(2)}), p &lt; .05: <b>{cluRuns.length ? cluRuns.map(fmtRun).join(', ') : 'none'}</b>
            </span>
            <span>
              critical score <b>{fmt(res.crit, 3)}</b>, {res.nThr} thresholds
            </span>
            <span>
              probe: extent at h = 0 <b>{probe.extent[0] ?? 0}</b> samples, p = <b>{res.p[probe.i] < 0.001 ? '< .001' : res.p[probe.i].toFixed(3)}</b>
            </span>
          </div>
          <p className="demo-note">
            Real data: ERP CORE {cfg.label}, {data!.diff.length} participants, {cfg.contrast} at {cfg.channel}, 256 Hz, −200 to 797 ms. One-sample t at each sample,
            neighbours = adjacent samples, TFCE with the settings above (start 0), {N_PERM} sign flips (the observed data included) for the maximum TFCE score; the
            shaded spans in the lower plot are the samples with p &lt; .05, those in the upper plot the significant clusters of a cluster-mass test with the same
            flips. The lowest plot shows, for the probe sample, the extent of its cluster raised to E times the height raised to H at each threshold: its area is
            the score. {ERPCORE_CREDIT}
          </p>
        </>
      ) : (
        <p className="demo-note">Loading ERP CORE…</p>
      )}
      <CodeBlock code={tfceCurveCode(cfg, E, H, step)} title="MNE-Python: the same test" />
    </div>
  );
}
