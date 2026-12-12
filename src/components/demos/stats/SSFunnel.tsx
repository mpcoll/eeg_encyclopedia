/**
 * Simulated literature: many two-group studies of the same true effect with group sizes from 5 to
 * 200. A funnel plot of the observed effects, with the significance boundary; filtering to the
 * significant studies shows the inflation of small significant studies and the bias of a
 * meta-analysis of published results. A second plot gives power and the exaggeration ratio
 * (type M) against group size.
 */
import { useMemo, useState } from 'react';
import { rng } from '../../../lib/dsp/random';
import { criticalD, designErrors, eggerIntercept, fixedEffectMean, seD, simulateLiterature } from '../../../lib/dsp/smallStudies';
import { Checkbox, LinePlot, Slider, px } from '../ui';
import CodeBlock from '../CodeBlock';
import { funnelCode } from './code/smallStudies';

const COUNT = 400;
const N_MIN = 5;
const N_MAX = 200;
const CURVE_N = Array.from({ length: 60 }, (_, i) => Math.round(Math.exp(Math.log(N_MIN) + (i / 59) * (Math.log(N_MAX) - Math.log(N_MIN)))));

export default function SSFunnel() {
  const [d, setD] = useState(0.2);
  const [onlySig, setOnlySig] = useState(false);
  const [seed, setSeed] = useState(1);
  const studies = useMemo(() => simulateLiterature(COUNT, N_MIN, N_MAX, d, 1, rng(seed)), [d, seed]);
  const sig = studies.filter((s) => s.p < 0.05);
  const shown = onlySig ? sig : studies;
  const feAll = fixedEffectMean(studies);
  const feSig = sig.length ? fixedEffectMean(sig) : { mean: NaN, se: NaN };
  const egg = sig.length > 3 ? eggerIntercept(sig) : null;
  const wrong = sig.filter((s) => s.d < 0).length;
  const small = sig.filter((s) => s.n <= 20);
  const smallMean = small.length ? small.reduce((a, s) => a + Math.abs(s.d), 0) / small.length : NaN;

  // Funnel plot: x = observed d, y = n per group on a log axis (large studies at the top)
  const W = 640;
  const H = 300;
  const m = { l: 56, r: 14, t: 10, b: 40 };
  const xd: [number, number] = [-1.6, 2.4];
  const sx = (v: number) => px(m.l + ((Math.max(xd[0], Math.min(xd[1], v)) - xd[0]) / (xd[1] - xd[0])) * (W - m.l - m.r));
  const ly = (n: number) => (Math.log(n) - Math.log(N_MIN)) / (Math.log(N_MAX) - Math.log(N_MIN));
  const sy = (n: number) => px(H - m.b - ly(n) * (H - m.t - m.b));
  const bound = (sign: number) => CURVE_N.map((n, i) => `${i ? 'L' : 'M'}${sx(sign * criticalD(n)).toFixed(1)},${sy(n).toFixed(1)}`).join('');
  const xt = [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2];
  const yt = [5, 10, 20, 50, 100, 200];

  const errs = CURVE_N.map((n) => designErrors(Math.max(d, 1e-6), seD(n)));

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True effect (Cohen’s d)" value={d} min={0} max={0.8} step={0.05} format={(v) => v.toFixed(2)} onChange={setD} />
        <div>
          <Checkbox label="Publish only studies with p < .05" checked={onlySig} onChange={setOnlySig} />
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            New literature
          </button>
        </div>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Funnel plot: each study's observed effect size against its group size, with the boundary beyond which a study is significant">
        {yt.map((n) => (
          <g key={n}>
            <line x1={m.l} x2={W - m.r} y1={sy(n)} y2={sy(n)} className="grid" />
            <text x={m.l - 6} y={sy(n) + 4} className="tick" textAnchor="end">
              {n}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={H - m.b + 16} className="tick" textAnchor="middle">
            {v < 0 ? `−${-v}` : v}
          </text>
        ))}
        <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} className="axis" />
        <path d={bound(1)} fill="none" stroke="var(--text-muted)" strokeDasharray="4 3" />
        <path d={bound(-1)} fill="none" stroke="var(--text-muted)" strokeDasharray="4 3" />
        <line x1={sx(0)} x2={sx(0)} y1={m.t} y2={H - m.b} stroke="var(--text-muted)" />
        {shown.map((s, i) => (
          <circle key={i} cx={sx(s.d)} cy={sy(s.n)} r={2.6} fill={s.p < 0.05 ? (s.d > 0 ? 'var(--accent)' : 'var(--c-pitfall)') : 'none'} stroke={s.p < 0.05 ? 'none' : 'var(--text-muted)'} strokeWidth={1} opacity={0.8} />
        ))}
        <line x1={sx(d)} x2={sx(d)} y1={m.t} y2={H - m.b} stroke="var(--text)" strokeWidth={1.5} />
        <text x={sx(d) + 4} y={m.t + 10} className="tick">
          true d
        </text>
        {Number.isFinite(feSig.mean) && onlySig && (
          <g>
            <line x1={sx(feSig.mean)} x2={sx(feSig.mean)} y1={m.t + 14} y2={H - m.b} stroke="var(--c-pitfall)" strokeWidth={1.5} strokeDasharray="6 3" />
            <text x={sx(feSig.mean) + 4} y={m.t + 24} className="tick" style={{ fill: 'var(--c-pitfall)' }}>
              meta-analysis of published
            </text>
          </g>
        )}
        <text x={(m.l + W - m.r) / 2} y={H - 6} className="label" textAnchor="middle">
          Observed effect (Cohen’s d)
        </text>
        <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Participants per group
        </text>
      </svg>
      <p className="demo-note">
        {COUNT} simulated studies of the same true effect, each comparing two groups of 5 to 200 participants (log-uniform). Filled blue: p &lt; .05 in the right direction; filled red: p &lt; .05 in the wrong direction; open grey: p ≥ .05. Dashed
        curves: the smallest |d| that reaches significance at each group size. Small studies can only be significant with large observed effects.
      </p>
      <div className="demo-readout">
        <span>
          <b>{sig.length}</b> of {COUNT} studies are significant
          {wrong ? `, ${wrong} with the wrong sign` : ''}. The meta-analysis of all studies gives d = <b>{feAll.mean.toFixed(2)}</b>; of the significant studies only, d ={' '}
          <b>{Number.isFinite(feSig.mean) ? feSig.mean.toFixed(2) : '–'}</b> (true {d.toFixed(2)}).{' '}
          {small.length > 0 && (
            <>
              Significant studies with 20 or fewer per group report a mean |d| of <b>{smallMean.toFixed(2)}</b>
              {d > 0 ? ` (${(smallMean / d).toFixed(1)} × the true effect)` : ''}.{' '}
            </>
          )}
          {egg && <>Egger’s intercept on the significant studies: {egg.intercept.toFixed(2)} (0 for a symmetric funnel).</>}
        </span>
      </div>
      {d > 0 ? (
        <LinePlot
          x={CURVE_N}
          xLog
          height={220}
          xLabel="Participants per group"
          yLabel="Power, exaggeration"
          yDomain={[0, Math.min(10, Math.max(2, ...errs.map((e) => e.typeM)))]}
          series={[
            {
              y: errs.map((e) => e.typeM),
              color: 'var(--c-pitfall)',
              label: 'Type M',
            },
            {
              y: errs.map((e) => e.power),
              color: 'var(--accent)',
              label: 'Power',
            },
            { y: errs.map(() => 1), color: 'var(--text-muted)', dashed: true },
          ]}
        />
      ) : null}
      {d > 0 && (
        <p className="demo-note">
          Red: type M, the expected |d| of a significant study divided by the true d (exaggeration ratio, clipped at 10). Blue: power. Both from a normal approximation with standard error √(2/n). At 20 per group and d = {d.toFixed(2)}: power{' '}
          {designErrors(d, seD(20)).power.toFixed(2)}, type M {designErrors(d, seD(20)).typeM.toFixed(1)}, type S {designErrors(d, seD(20)).typeS.toFixed(3)}.
        </p>
      )}
      <CodeBlock code={funnelCode({ d, count: COUNT, nMin: N_MIN, nMax: N_MAX, seed })} note="numpy and scipy; the random draws differ from the demo’s, so the counts differ while the pattern and the design analysis are the same." />
    </div>
  );
}
