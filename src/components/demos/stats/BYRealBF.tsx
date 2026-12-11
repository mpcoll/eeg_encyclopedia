/**
 * Real data: JZS Bayes factor, posterior of the standardized effect δ and of the mean difference
 * for ERP CORE contrasts (the authors' mean-amplitude effects and windows without an effect), with
 * the prior width, the ROPE and the number of participants under the reader's control.
 */
import { useMemo, useState } from 'react';
import { fmt, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { deltaPosterior, jzsBf10, meanPosterior } from '../../../lib/dsp/bayesStats';
import { tCdf } from '../../../lib/dsp/effectSize';
import { Legend, WrapSeg } from '../glm/glmShared';
import { bfLabel, diffOf, fmtBf, loadEffects, useLoaded, type StatsEffect } from './statsYShared';
import { bayesRealCode } from './code/bayesian';

export function effectShort(e: StatsEffect): string {
  return e.source === 'authors' ? e.label : `${e.label.split(' ')[0]} ${e.window[0]}–${e.window[1]} ms`;
}

function summary(x: number[]) {
  const n = x.length;
  const m = x.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  const t = m / (sd / Math.sqrt(n));
  return { n, m, sd, t, p: 2 * (1 - tCdf(Math.abs(t), n - 1)) };
}

export default function BYRealBF() {
  const { data, error } = useLoaded(loadEffects);
  const [id, setId] = useState('n400_100_200');
  const [r, setR] = useState(0.707);
  const [rope, setRope] = useState(0.1);
  const [nUse, setNUse] = useState(99);

  const eff = data?.find((e) => e.id === id) ?? null;
  const view = useMemo(() => {
    if (!eff) return null;
    const all = diffOf(eff);
    const n = Math.max(5, Math.min(all.length, nUse));
    const x = all.slice(0, n);
    const s = summary(x);
    const bf = jzsBf10(s.t, n, r);
    const post = deltaPosterior(s.t, n, r, rope);
    const mp = meanPosterior(s.m, s.sd, n, rope * s.sd);
    const rs = Array.from({ length: 60 }, (_, i) => 0.05 * Math.pow(2.5 / 0.05, i / 59));
    const curve = rs.map((rr) => Math.log10(jzsBf10(s.t, n, rr)));
    return { s, n, nAll: all.length, bf, post, mp, rs, curve };
  }, [eff, r, rope, nUse]);

  const code = (
    <CodeBlock
      title="pingouin / SciPy equivalent"
      code={bayesRealCode({
        id,
        label: eff ? effectShort(eff) : id,
        r,
        rope,
        n: view?.n ?? 0,
      })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !eff || !view)
    return (
      <div>
        <p className="demo-readout">Loading ERP CORE effects…</p>
        {code}
      </div>
    );
  const { s, post } = view;
  const dGrid = Array.from(post.delta);
  // show the prior and posterior on a window around the posterior and zero
  const lo = Math.min(-0.6, post.ci[0] - 0.4);
  const hi = Math.max(0.6, post.ci[1] + 0.4);
  const keep = dGrid.map((d) => d >= lo && d <= hi);
  const xs = dGrid.filter((_, i) => keep[i]);
  const yPost = Array.from(post.density).filter((_, i) => keep[i]);
  const yPrior = Array.from(post.prior).filter((_, i) => keep[i]);
  return (
    <div>
      <div className="demo-controls">
        <WrapSeg<string> label="Effect (ERP CORE)" options={data.map((e) => ({ value: e.id, label: effectShort(e) }))} value={id} onChange={setId} />
      </div>
      <div className="demo-controls">
        <Slider label="Prior width r (Cauchy scale on δ)" value={r} min={0.1} max={2} step={0.01} format={(v) => v.toFixed(2)} onChange={setR} />
        <Slider label="ROPE: |δ| below" value={rope} min={0} max={0.5} step={0.05} format={(v) => v.toFixed(2)} onChange={setRope} />
        <Slider label="Participants used (file order)" value={Math.min(nUse, view.nAll)} min={5} max={view.nAll} step={1} onChange={(v) => setNUse(v >= view.nAll ? 99 : v)} />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Prior and posterior of δ (standardized effect, d_z)</div>
          <LinePlot
            x={xs}
            series={[
              {
                y: yPrior,
                label: 'prior',
                color: 'var(--text-muted)',
                dashed: true,
              },
              { y: yPost, label: 'posterior', color: 'var(--accent)' },
            ]}
            spans={
              rope > 0
                ? [
                    {
                      x0: -rope,
                      x1: rope,
                      label: 'ROPE',
                      color: 'var(--c-decide)',
                    },
                  ]
                : []
            }
            xLabel="δ"
            yLabel="density"
            width={400}
            height={250}
          />
          <Legend
            items={[
              {
                label: 'prior Cauchy(0, r)',
                color: 'var(--text-muted)',
                dashed: true,
              },
              { label: 'posterior', color: 'var(--accent)' },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Sensitivity: log₁₀ BF₁₀ against the prior width</div>
          <LinePlot
            x={view.rs}
            series={[
              { y: view.curve, label: 'log₁₀ BF₁₀', color: 'var(--c-math)' },
              {
                y: view.rs.map(() => 1),
                color: 'var(--c-decide)',
                dashed: true,
              },
              {
                y: view.rs.map(() => -1),
                color: 'var(--c-decide)',
                dashed: true,
              },
              {
                y: view.rs.map(() => 0),
                color: 'var(--text-muted)',
                dashed: true,
              },
            ]}
            vlines={[{ x: r, label: `r = ${r.toFixed(2)}` }]}
            xLabel="prior width r"
            yLabel="log₁₀ BF₁₀"
            width={400}
            height={250}
            xLog
          />
          <Legend
            items={[
              {
                label: 'BF₁₀ = 10 and 1/10',
                color: 'var(--c-decide)',
                dashed: true,
              },
              { label: 'BF₁₀ = 1', color: 'var(--text-muted)', dashed: true },
            ]}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          {eff.contrast}, {eff.site}, {eff.window[0]}–{eff.window[1]} ms, {view.n} participants: mean <b>{fmt(s.m, 3)} µV</b>, t({view.n - 1}) = <b>{fmt(s.t, 3)}</b>, p ={' '}
          {s.p < 1e-4 ? s.p.toExponential(1) : fmt(s.p, 2)}, d_z = {fmt(s.t / Math.sqrt(view.n), 2)}
        </span>
        <span>
          BF₁₀ = <b>{fmtBf(view.bf)}</b> ({bfLabel(view.bf)}); BF₀₁ = {fmtBf(1 / view.bf)}
        </span>
        <span>
          posterior δ: median <b>{fmt(post.median, 2)}</b>, 95% credible interval [{fmt(post.ci[0], 2)}, {fmt(post.ci[1], 2)}], P(|δ| &lt; {rope.toFixed(2)}) ={' '}
          <b>{fmt(post.pRope, 2)}</b>
        </span>
        <span>
          mean difference (Jeffreys prior): 95% credible interval [{fmt(view.mp.ci[0], 3)}, {fmt(view.mp.ci[1], 3)}] µV — numerically the 95% confidence interval
        </span>
      </div>
      <p className="demo-note">
        BF₁₀ is the JZS Bayes factor (Cauchy prior of width r on δ under H₁, Jeffreys prior on σ), computed by numerical integration in the browser and checked against pingouin.
        The posterior of δ uses the same Cauchy prior; its credible interval and ROPE probability change with r far less than the Bayes factor does. Verbal labels follow Jeffreys’
        scale (as adapted by Lee and Wagenmakers) and are only orientation.
      </p>
      {code}
    </div>
  );
}
