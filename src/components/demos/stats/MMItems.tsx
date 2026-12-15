/**
 * Real data: N170 single trials at PO8 with the image shown on each trial (ERP CORE face/car task).
 * Image means within each category against the spread expected from trial noise alone, and the
 * faces − cars effect from a by-participant t-test, a by-image t-test and three mixed models
 * (participant intercept; + participant slope; + image intercept). Estimates and SEs from REML,
 * p-values from likelihood-ratio tests of ML fits.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { chi2df1Upper, fitCrossedLmm, type CrossedLmmFit } from '../../../lib/dsp/crossedLmm';
import { tTestInd, tTestRel } from '../../../lib/dsp/stats';
import { MM_MODEL_LABEL, n170Design, type MmModel, type N170Items } from './mmData';
import { loadN170Items, useLoaded } from './statsYShared';
import { mmItemsCode } from './code/mixedModels';
import { Legend } from '../glm/glmShared';

const MODELS: MmModel[] = ['intercept', 'slope', 'crossed'];

interface ModelResult {
  model: MmModel;
  reml: CrossedLmmFit;
  chi2: number;
  p: number;
}

export function imageStats(d: N170Items) {
  // participant-centred amplitudes (participant mean over both categories removed)
  const sMean = new Float64Array(d.nS);
  const sN = new Float64Array(d.nS);
  for (let i = 0; i < d.n; i++) {
    sMean[d.s[i]] += d.amp[i];
    sN[d.s[i]]++;
  }
  for (let s = 0; s < d.nS; s++) sMean[s] /= sN[s];
  const sum = new Float64Array(d.nI);
  const sum2 = new Float64Array(d.nI);
  const cnt = new Float64Array(d.nI);
  for (let i = 0; i < d.n; i++) {
    const v = d.amp[i] - sMean[d.s[i]];
    sum[d.item[i]] += v;
    sum2[d.item[i]] += v * v;
    cnt[d.item[i]]++;
  }
  const mean = Array.from(sum, (v, k) => v / cnt[k]);
  const catMean = [0, 1].map((c) => {
    const ks = mean.map((_, k) => k).filter((k) => (k >= 40 ? 1 : 0) === c);
    return ks.reduce((a, k) => a + mean[k], 0) / ks.length;
  });
  // within-image SD (pooled) → SE of each image mean from trial noise alone
  let ss = 0;
  let df = 0;
  for (let k = 0; k < d.nI; k++) {
    ss += sum2[k] - (sum[k] * sum[k]) / cnt[k];
    df += cnt[k] - 1;
  }
  const sdW = Math.sqrt(ss / df);
  const se = Array.from(cnt, (c) => sdW / Math.sqrt(c));
  // observed SD of image means within category vs the SD expected from noise alone
  const obsSd = [0, 1].map((c) => {
    const ks = mean.map((_, k) => k).filter((k) => (k >= 40 ? 1 : 0) === c);
    const m = catMean[c];
    return Math.sqrt(ks.reduce((a, k) => a + (mean[k] - m) ** 2, 0) / (ks.length - 1));
  });
  const expSd = Math.sqrt(se.reduce((a, v) => a + v * v, 0) / se.length);
  return { mean, se, catMean, obsSd, expSd, cnt };
}

function ItemPlot({ st }: { st: ReturnType<typeof imageStats> }) {
  const W = 640;
  const H = 250;
  const m = { l: 52, r: 12, t: 14, b: 40 };
  const order = [0, 1].flatMap((c) =>
    st.mean
      .map((_, k) => k)
      .filter((k) => (k >= 40 ? 1 : 0) === c)
      .sort((a, b) => st.mean[a] - st.mean[b]),
  );
  const lo = Math.min(...order.map((k) => st.mean[k] - 1.96 * st.se[k]));
  const hi = Math.max(...order.map((k) => st.mean[k] + 1.96 * st.se[k]));
  const y0 = Math.floor(lo) - 0.5;
  const y1 = Math.ceil(hi) + 0.5;
  const y = (v: number) => m.t + ((y1 - v) / (y1 - y0)) * (H - m.t - m.b);
  const gap = 18;
  const step = (W - m.l - m.r - gap) / 80;
  const x = (j: number) => m.l + (j + 0.5) * step + (j >= 40 ? gap : 0);
  const ticks: number[] = [];
  for (let v = Math.ceil(y0); v <= y1; v += 2) ticks.push(v);
  const colors = ['var(--c-pitfall)', 'var(--accent)'];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Mean amplitude of each of the 80 images, faces and cars, with intervals expected from trial noise">
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />
          <text className="tick" x={m.l - 6} y={y(t) + 4} textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      {[0, 1].map((c) => (
        <line
          key={c}
          x1={x(c * 40) - step / 2}
          x2={x(c * 40 + 39) + step / 2}
          y1={y(st.catMean[c])}
          y2={y(st.catMean[c])}
          stroke={colors[c]}
          strokeWidth={1.5}
          strokeDasharray="5 3"
        />
      ))}
      {order.map((k, j) => {
        const c = k >= 40 ? 1 : 0;
        return (
          <g key={k}>
            <line x1={x(j)} x2={x(j)} y1={y(st.mean[k] - 1.96 * st.se[k])} y2={y(st.mean[k] + 1.96 * st.se[k])} stroke={colors[c]} strokeOpacity={0.45} strokeWidth={2} />
            <circle cx={x(j)} cy={y(st.mean[k])} r={2.6} fill={colors[c]} />
          </g>
        );
      })}
      <text className="label" x={x(20)} y={H - 8} textAnchor="middle">
        40 faces (sorted)
      </text>
      <text className="label" x={x(60)} y={H - 8} textAnchor="middle">
        40 cars (sorted)
      </text>
      <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        µV (participant-centred)
      </text>
    </svg>
  );
}

export default function MMItems() {
  const { data, error } = useLoaded(loadN170Items);
  const [results, setResults] = useState<ModelResult[]>([]);
  useEffect(() => {
    if (!data) return;
    let alive = true;
    setResults([]);
    const run = (i: number) => {
      if (!alive || i >= MODELS.length) return;
      const model = MODELS[i];
      const reml = fitCrossedLmm(n170Design(data, model), { reml: true });
      const start = [Array.from(reml.theta, (t) => Math.max(t, 0.02))];
      const ml1 = fitCrossedLmm(n170Design(data, model), {
        reml: false,
        starts: start,
      });
      const ml0 = fitCrossedLmm(n170Design(data, model, false), {
        reml: false,
        starts: start,
      });
      const chi2 = Math.max(0, ml0.deviance - ml1.deviance);
      setResults((r) => [...r, { model, reml, chi2, p: chi2df1Upper(chi2) }]);
      setTimeout(() => run(i + 1), 20);
    };
    const id = setTimeout(() => run(0), 30);
    return () => {
      alive = false;
      clearTimeout(id);
    };
  }, [data]);

  const simple = useMemo(() => {
    if (!data) return null;
    const cell = Array.from({ length: data.nS }, () => [0, 0, 0, 0]);
    const im = new Float64Array(data.nI);
    const imN = new Float64Array(data.nI);
    for (let i = 0; i < data.n; i++) {
      const c = data.c[i] > 0 ? 1 : 0;
      cell[data.s[i]][c] += data.amp[i];
      cell[data.s[i]][c + 2]++;
      im[data.item[i]] += data.amp[i];
      imN[data.item[i]]++;
    }
    const cars = cell.map((r) => r[1] / r[3]);
    const faces = cell.map((r) => r[0] / r[2]);
    const f1 = tTestRel(cars, faces);
    const diffs = cars.map((v, i) => v - faces[i]);
    const md = diffs.reduce((a, b) => a + b, 0) / diffs.length;
    const imMean = Array.from(im, (v, k) => v / imN[k]);
    const f2 = tTestInd(imMean.slice(40), imMean.slice(0, 40));
    const md2 = imMean.slice(40).reduce((a, b) => a + b, 0) / 40 - imMean.slice(0, 40).reduce((a, b) => a + b, 0) / 40;
    return { f1, md, f2, md2, st: imageStats(data) };
  }, [data]);

  const code = <CodeBlock title="statsmodels equivalent" code={mmItemsCode()} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !simple)
    return (
      <div>
        <p className="demo-readout">Loading ERP CORE N170 trials…</p>
        {code}
      </div>
    );
  const st = simple.st;
  return (
    <div>
      <div className="demo-panel-title">Mean of each image (all participants’ trials), with the 95% interval expected from trial noise alone</div>
      <ItemPlot st={st} />
      <Legend
        items={[
          { label: 'faces', color: 'var(--c-pitfall)' },
          { label: 'cars', color: 'var(--accent)' },
          { label: 'category mean', color: 'var(--text-muted)', dashed: true },
        ]}
      />
      <div className="demo-readout">
        <span>
          SD of the image means: faces <b>{fmt(st.obsSd[0], 2)}</b>, cars <b>{fmt(st.obsSd[1], 2)}</b> µV; expected from trial noise alone{' '}
          <b>{fmt(st.expSd, 2)}</b> µV ({Math.min(...st.cnt)}–{Math.max(...st.cnt)} trials per image)
        </span>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Cars − faces at PO8, 110–150 ms: {data.n} trials, {data.nS} participants, {data.nI} images
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th style={{ textAlign: 'left' }}>Analysis</th>
              <th>Effect (µV)</th>
              <th>SE</th>
              <th>Test</th>
              <th>p</th>
              <th style={{ textAlign: 'left' }}>SD of random effects (µV)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>by participant (F1): paired t on participant means</td>
              <td>{fmt(simple.md, 3)}</td>
              <td>{fmt(simple.md / simple.f1.t, 2)}</td>
              <td>t({simple.f1.df}) = {fmt(simple.f1.t, 3)}</td>
              <td>{simple.f1.p.toExponential(1)}</td>
              <td>–</td>
            </tr>
            <tr>
              <td>by image (F2): t-test on image means</td>
              <td>{fmt(simple.md2, 3)}</td>
              <td>{fmt(simple.md2 / simple.f2.t, 2)}</td>
              <td>t({simple.f2.df}) = {fmt(simple.f2.t, 3)}</td>
              <td>{simple.f2.p.toExponential(1)}</td>
              <td>–</td>
            </tr>
            {MODELS.map((m) => {
              const r = results.find((x) => x.model === m);
              return (
                <tr key={m}>
                  <td>
                    LMM <code>{MM_MODEL_LABEL[m]}</code>
                  </td>
                  {r ? (
                    <>
                      <td>{fmt(r.reml.beta[1], 3)}</td>
                      <td>
                        <b>{fmt(r.reml.se[1], 2)}</b>
                      </td>
                      <td>χ²(1) = {fmt(r.chi2, 3)}</td>
                      <td>{r.p.toExponential(1)}</td>
                      <td style={{ textAlign: 'left' }}>
                        {r.reml.variances.length > 0 &&
                          Array.from(r.reml.variances)
                            .map((v, k) => `${['participant', 'participant × cond', 'image'][k]} ${fmt(Math.sqrt(v), 2)}`)
                            .join(', ')}
                        , residual {fmt(Math.sqrt(r.reml.sigma2), 2)}
                      </td>
                    </>
                  ) : (
                    <td colSpan={5}>fitting…</td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Condition is coded cars +0.5, faces −0.5, so the coefficient is the cars − faces difference. Mixed models (LMM): <code>amp ~ cond</code> plus the random terms shown, with independent variance
        components (lme4’s <code>||</code>), estimates and SEs from REML; p from a likelihood-ratio test of ML fits with and without the condition
        effect (χ² with 1 df). Every participant saw every image twice, so images are crossed with participants and nested in condition.
      </p>
      {code}
    </div>
  );
}
