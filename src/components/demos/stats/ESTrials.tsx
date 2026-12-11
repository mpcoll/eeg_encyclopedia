/**
 * Real data: how the number of trials changes the standardized N170 effect (d_z) but not the
 * effect in microvolts. For k trials per condition and participant (random subsets, averaged over
 * draws), participant means → faces − cars difference → mean (µV), SD and d_z. The dashed curve is
 * the prediction from two variance components: d_z(k) = Δ / √(σ²_between + 2σ²_trial / k).
 */
import { useMemo, useState } from 'react';
import { fmt, LinePlot } from '../ui';
import CodeBlock from '../CodeBlock';
import { rng } from '../../../lib/dsp/random';
import { Legend } from '../glm/glmShared';
import type { N170Items } from './mmData';
import { loadN170Items, useLoaded } from './statsYShared';
import { esTrialsCode } from './code/effectSizes';

export const ES_KS = [2, 4, 6, 8, 12, 16, 24, 32, 48];
const N_DRAWS = 40;

/** Trials of each participant and condition (0 faces, 1 cars). */
export function cells(d: N170Items): number[][][] {
  const out = Array.from({ length: d.nS }, () => [[], []] as number[][]);
  for (let i = 0; i < d.n; i++) out[d.s[i]][d.c[i] > 0 ? 1 : 0].push(d.amp[i]);
  return out;
}

function stats(x: number[]) {
  const n = x.length;
  const m = x.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  return { m, sd };
}

/** Faces − cars per participant from k random trials per condition (all trials if k is null). */
export function diffs(c: number[][][], k: number | null, rand: () => number): number[] {
  return c.map((sc) => {
    const means = sc.map((tr) => {
      if (k === null || k >= tr.length) return tr.reduce((a, b) => a + b, 0) / tr.length;
      // partial Fisher–Yates for k distinct trials
      const idx = tr.map((_, i) => i);
      let s = 0;
      for (let i = 0; i < k; i++) {
        const j = i + Math.floor(rand() * (idx.length - i));
        [idx[i], idx[j]] = [idx[j], idx[i]];
        s += tr[idx[i]];
      }
      return s / k;
    });
    return means[0] - means[1];
  });
}

/** Variance components: pooled trial variance within cells, and between-participant variance of the true difference. */
export function components(c: number[][][]) {
  let ss = 0;
  let df = 0;
  let invN = 0;
  for (const sc of c)
    for (const tr of sc) {
      const { m } = stats(tr);
      ss += tr.reduce((a, b) => a + (b - m) ** 2, 0);
      df += tr.length - 1;
      invN += 1 / tr.length;
    }
  const s2w = ss / df;
  const all = diffs(c, null, Math.random);
  const { m, sd } = stats(all);
  // Var(observed difference) = σ²_between + σ²_trial (1/n_faces + 1/n_cars), averaged over participants
  const s2b = Math.max(0, sd * sd - (s2w * invN) / c.length);
  return { s2w, s2b, delta: m, sdAll: sd, dzAll: m / sd };
}

export default function ESTrials() {
  const { data, error } = useLoaded(loadN170Items);
  const [seed, setSeed] = useState(1);
  const res = useMemo(() => {
    if (!data) return null;
    const c = cells(data);
    const comp = components(c);
    const rand = rng(seed);
    const rows = ES_KS.map((k) => {
      let mu = 0;
      let sd = 0;
      let dz = 0;
      for (let r = 0; r < N_DRAWS; r++) {
        const s = stats(diffs(c, k, rand));
        mu += s.m / N_DRAWS;
        sd += s.sd / N_DRAWS;
        dz += s.m / s.sd / N_DRAWS;
      }
      return {
        k,
        mu,
        sd,
        dz,
        pred: comp.delta / Math.sqrt(comp.s2b + (2 * comp.s2w) / k),
      };
    });
    const minTrials = Math.min(...c.flatMap((sc) => sc.map((t) => t.length)));
    return { comp, rows, minTrials };
  }, [data, seed]);

  const code = <CodeBlock title="NumPy equivalent" code={esTrialsCode()} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        <p className="demo-readout">Loading ERP CORE N170 trials…</p>
        {code}
      </div>
    );
  const ks = res.rows.map((r) => r.k);
  const kFine = Array.from({ length: 60 }, (_, i) => 2 * Math.pow(500 / 2, i / 59));
  const predFine = kFine.map((k) => Math.abs(res.comp.delta) / Math.sqrt(res.comp.s2b + (2 * res.comp.s2w) / k));
  const ceiling = Math.abs(res.comp.delta) / Math.sqrt(res.comp.s2b);
  const r8 = res.rows.find((r) => r.k === 8)!;
  const r48 = res.rows.find((r) => r.k === 48)!;
  return (
    <div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Random subsets ({N_DRAWS} draws per point)</div>
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            Draw other trials
          </button>
        </div>
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">|d_z| of faces − cars against trials per condition</div>
          <LinePlot
            x={kFine}
            series={[
              { y: predFine, color: 'var(--text-muted)', dashed: true },
              {
                y: kFine.map(() => ceiling),
                color: 'var(--c-decide)',
                dashed: true,
              },
            ]}
            dots={res.rows.map((r) => ({
              x: r.k,
              y: Math.abs(r.dz),
              color: 'var(--accent)',
            }))}
            xLabel="trials per condition (log scale)"
            yLabel="|d_z|"
            yDomain={[0, Math.ceil(ceiling * 1.15 * 2) / 2]}
            width={400}
            height={250}
            xLog
          />
          <Legend
            items={[
              { label: 'observed (mean of draws)', color: 'var(--accent)' },
              {
                label: 'variance-component prediction',
                color: 'var(--text-muted)',
                dashed: true,
              },
              {
                label: 'infinitely many trials',
                color: 'var(--c-decide)',
                dashed: true,
              },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">The same effect in µV: mean and SD of the participants’ differences</div>
          <LinePlot
            x={ks}
            series={[
              {
                y: res.rows.map((r) => Math.abs(r.mu)),
                color: 'var(--accent)',
              },
              { y: res.rows.map((r) => r.sd), color: 'var(--c-pitfall)' },
            ]}
            xLabel="trials per condition (log scale)"
            yLabel="µV"
            yDomain={[0, Math.ceil(Math.max(...res.rows.map((r) => r.sd)) + 1)]}
            width={400}
            height={250}
            xLog
          />
          <Legend
            items={[
              { label: '|mean difference|', color: 'var(--accent)' },
              { label: 'SD across participants', color: 'var(--c-pitfall)' },
            ]}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          8 trials per condition: mean {fmt(r8.mu, 3)} µV, SD {fmt(r8.sd, 3)}, d_z <b>{fmt(r8.dz, 2)}</b>; 48 trials: mean {fmt(r48.mu, 3)} µV, SD {fmt(r48.sd, 3)}, d_z{' '}
          <b>{fmt(r48.dz, 2)}</b>; all trials ({res.minTrials}+ per condition): d_z {fmt(res.comp.dzAll, 2)}
        </span>
        <span>
          variance components: trial SD <b>{fmt(Math.sqrt(res.comp.s2w), 3)}</b> µV, SD of the participants’ true effects <b>{fmt(Math.sqrt(res.comp.s2b), 3)}</b> µV → ceiling
          |d_z| = {fmt(ceiling, 3)}
        </span>
      </div>
      <p className="demo-note">
        ERP CORE N170, PO8, 110–150 ms: for each participant, k accepted face trials and k car trials are drawn at random, averaged, and the faces − cars differences of the 37
        participants give the mean, SD and d_z (each point averages {N_DRAWS} draws). The trial SD is pooled within participant and condition; the between-participant SD is the SD
        of the all-trial differences with the trial-noise part removed.
      </p>
      {code}
    </div>
  );
}
