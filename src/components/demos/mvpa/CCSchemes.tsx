/**
 * Simulated: how far a cross-validated accuracy is from the true accuracy of the classifier, for
 * k-fold, leave-one-out and repeated random splits, in the spirit of Varoquaux et al. (2017) and
 * Varoquaux (2018). Two Gaussian classes in 20 dimensions (Bayes accuracy 75%); shrinkage LDA; the
 * true accuracy of each fitted classifier is computed exactly.
 */
import { useState } from 'react';
import { Slider, fmt, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from '../glm/glmShared';
import { leaveOneOut, makeLda, stratifiedKFold, type Fold } from '../../../lib/dsp/decoding';
import { crossValScoreAny, fromLinear } from '../../../lib/dsp/classifiers';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Progress, mean, quantile, sd, useSliced } from './ccShared';
import { schemesCode } from './code/compareClassifiers';

export const SCHEME_P = 20;
export const SCHEME_DELTA = 1.349; // Mahalanobis distance between the class means: Bayes accuracy Φ(Δ/2) = 75%
export const SCHEME_EXPERIMENTS = 100;

type SchemeKey = 'k5' | 'k10' | 'loo' | 'rs';
export const SCHEMES: { key: SchemeKey; label: string; color: string }[] = [
  { key: 'k5', label: '5-fold', color: 'var(--accent)' },
  { key: 'k10', label: '10-fold', color: 'var(--c-decide)' },
  { key: 'loo', label: 'Leave-one-out', color: 'var(--c-pitfall)' },
  { key: 'rs', label: '50 random 80/20 splits', color: 'var(--c-math)' },
];

/** Standard normal CDF (Abramowitz & Stegun 7.1.26 for erf, |error| < 1.5e-7). */
export function phi(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return x >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf);
}

/** One simulated data set: n/2 trials per class, means ±δ/2 along the first axis, identity covariance. */
export function simulateGaussian(n: number, seed: number): { X: Float64Array[]; y: number[] } {
  const g = gaussian(rng(seed));
  const y = Array.from({ length: n }, (_, i) => (i < n / 2 ? 0 : 1));
  const X = y.map((c) => {
    const x = Float64Array.from({ length: SCHEME_P }, () => g());
    x[0] += (c ? 0.5 : -0.5) * SCHEME_DELTA;
    return x;
  });
  return { X, y };
}

/** Exact accuracy of the rule x·w + b > 0 on new data from the same two Gaussians (balanced). */
function trueAccuracy(w: ArrayLike<number>, b: number): number {
  let nw = 0;
  for (let j = 0; j < w.length; j++) nw += w[j] * w[j];
  nw = Math.sqrt(nw);
  const m1 = (0.5 * SCHEME_DELTA * w[0] + b) / nw;
  const m0 = (-0.5 * SCHEME_DELTA * w[0] + b) / nw;
  return 0.5 * (phi(m1) + phi(-m0));
}

function folds(key: SchemeKey, y: number[], seed: number): Fold[] {
  if (key === 'k5') return stratifiedKFold(y, 5, { shuffle: true, seed });
  if (key === 'k10') return stratifiedKFold(y, 10, { shuffle: true, seed });
  if (key === 'loo') return leaveOneOut(y.length);
  return Array.from({ length: 50 }, (_, r) => stratifiedKFold(y, 5, { shuffle: true, seed: seed * 100 + r })[0]);
}

export default function CCSchemes() {
  const [n, setN] = useState(100);
  const [show, setShow] = useState<SchemeKey>('k5');
  const [res, progress] = useSliced(
    function* () {
      const lda = makeLda();
      const clf = fromLinear(lda);
      const truth = new Float64Array(SCHEME_EXPERIMENTS);
      const est = SCHEMES.map(() => new Float64Array(SCHEME_EXPERIMENTS));
      const naiveSe = SCHEMES.map(() => new Float64Array(SCHEME_EXPERIMENTS));
      for (let e = 0; e < SCHEME_EXPERIMENTS; e++) {
        const { X, y } = simulateGaussian(n, 7000 + e);
        const m = lda(X, y);
        truth[e] = trueAccuracy(m.coef, m.intercept);
        SCHEMES.forEach((s, k) => {
          const f = folds(s.key, y, e + 1);
          const sc = crossValScoreAny(X, y, clf, f, 'accuracy');
          est[k][e] = mean(sc);
          naiveSe[k][e] = s.key === 'loo' ? NaN : sd(sc) / Math.sqrt(sc.length);
        });
        yield (e + 1) / SCHEME_EXPERIMENTS;
      }
      return {
        truth,
        est,
        stats: SCHEMES.map((_, k) => {
          const err = est[k].map((v, e) => v - truth[e]);
          return { bias: mean(err), sd: sd(err), lo: quantile(err, 0.025), hi: quantile(err, 0.975), se: mean(naiveSe[k]) };
        }),
      };
    },
    [n],
  );

  const controls = (
    <div className="demo-controls">
      <Slider label="Trials in the experiment (half per class)" value={n} min={40} max={200} step={20} onChange={setN} />
      <WrapSeg<SchemeKey> label="Scatter plot for" options={SCHEMES.map((s) => ({ value: s.key, label: s.label }))} value={show} onChange={setShow} />
    </div>
  );
  if (!res)
    return (
      <div>
        {controls}
        <Progress value={progress} label={`Simulating ${SCHEME_EXPERIMENTS} experiments, four cross-validation schemes each…`} />
      </div>
    );
  const k = SCHEMES.findIndex((s) => s.key === show);
  // Error bars: one row per scheme
  const W = 440;
  const rowH = 30;
  const H = 20 + rowH * SCHEMES.length + 30;
  const left = 160;
  const dom: [number, number] = [-0.25, 0.25];
  const sx = linearScale(dom, [left, W - 16]);
  const ticks = niceTicks(dom[0], dom[1], 6);
  // Scatter: estimate vs truth
  const SW = 300;
  const SH = 300;
  const sm = { l: 46, r: 10, t: 10, b: 40 };
  const sdom: [number, number] = [0.35, 1];
  const ssx = linearScale(sdom, [sm.l, SW - sm.r]);
  const ssy = linearScale(sdom, [SH - sm.b, sm.t]);
  const sticks = niceTicks(sdom[0], sdom[1], 5);
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Error of the cross-validated accuracy (estimate − true accuracy), {SCHEME_EXPERIMENTS} simulated experiments of {n} trials
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="error of each cross-validation scheme" style={{ maxWidth: 640 }}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={6} y2={H - 30} className="grid" />
            <text x={sx(v)} y={H - 12} className="tick" textAnchor="middle">
              {v > 0 ? '+' : ''}
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        <line x1={sx(0)} x2={sx(0)} y1={6} y2={H - 30} stroke="var(--text-muted)" />
        {SCHEMES.map((s, i) => {
          const st = res.stats[i];
          const y = 24 + i * rowH;
          return (
            <g key={s.key}>
              <text x={left - 10} y={y + 4} className="label" textAnchor="end">
                {s.label}
              </text>
              <line x1={sx(st.lo)} x2={sx(st.hi)} y1={y} y2={y} stroke={s.color} strokeWidth={1.6} />
              {Number.isFinite(st.se) && <line x1={sx(st.bias - 2 * st.se)} x2={sx(st.bias + 2 * st.se)} y1={y} y2={y} stroke={s.color} strokeWidth={7} opacity={0.45} />}
              <circle cx={sx(st.bias)} cy={y} r={4} fill={s.color} />
            </g>
          );
        })}
      </svg>
      <p className="demo-note" style={{ marginTop: 0 }}>Thin line: 95% of the errors; dot: mean error; thick bar: ±2 × the standard error across folds (its mean over experiments).</p>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">{SCHEMES[k].label}: estimate against the truth, one dot per experiment</div>
          <svg className="demo-plot" viewBox={`0 0 ${SW} ${SH}`} role="img" aria-label="estimated vs true accuracy" style={{ maxWidth: 380 }}>
            {sticks.map((v) => (
              <g key={v}>
                <line x1={ssx(v)} x2={ssx(v)} y1={sm.t} y2={SH - sm.b} className="grid" />
                <line x1={sm.l} x2={SW - sm.r} y1={ssy(v)} y2={ssy(v)} className="grid" />
                <text x={ssx(v)} y={SH - sm.b + 16} className="tick" textAnchor="middle">
                  {Math.round(v * 100)}
                </text>
                <text x={sm.l - 6} y={ssy(v) + 4} className="tick" textAnchor="end">
                  {Math.round(v * 100)}
                </text>
              </g>
            ))}
            <line x1={ssx(sdom[0])} y1={ssy(sdom[0])} x2={ssx(sdom[1])} y2={ssy(sdom[1])} stroke="var(--text-muted)" strokeDasharray="4 3" />
            {Array.from(res.truth, (t, e) => (
              <circle key={e} cx={ssx(t)} cy={ssy(Math.max(sdom[0], res.est[k][e]))} r={3} fill={SCHEMES[k].color} opacity={0.7} />
            ))}
            <text x={(sm.l + SW - sm.r) / 2} y={SH - 6} className="label" textAnchor="middle">
              true accuracy (%)
            </text>
            <text transform={`translate(12 ${(sm.t + SH - sm.b) / 2}) rotate(-90)`} className="label" textAnchor="middle">
              cross-validated (%)
            </text>
          </svg>
        </div>
        <div className="demo-readout" style={{ flexDirection: 'column', alignItems: 'flex-start' }}>
          <span>
            true accuracy of the classifiers: mean <b>{fmt(mean(res.truth) * 100, 3)}%</b> (range {fmt(Math.min(...res.truth) * 100, 3)}–{fmt(Math.max(...res.truth) * 100, 3)}%; Bayes limit 75%)
          </span>
          <span>
            first experiment (the code panel): true <b>{res.truth[0].toFixed(3)}</b>
            {SCHEMES.map((s, i) => (
              <span key={s.key}>
                , {s.label} <b>{res.est[i][0].toFixed(3)}</b>
              </span>
            ))}
          </span>
          {SCHEMES.map((s, i) => (
            <span key={s.key}>
              {s.label}: mean error <b>{fmt(res.stats[i].bias * 100, 2)}</b> points, SD <b>{fmt(res.stats[i].sd * 100, 2)}</b>, 95% of errors within{' '}
              <b>
                {fmt(res.stats[i].lo * 100, 2)} to +{fmt(res.stats[i].hi * 100, 2)}
              </b>
              {Number.isFinite(res.stats[i].se) ? (
                <>
                  ; standard error across folds <b>{fmt(res.stats[i].se * 100, 2)}</b>
                </>
              ) : null}
            </span>
          ))}
        </div>
      </div>
      <p className="demo-note">
        Simulated data, not EEG: two classes of {SCHEME_P} independent unit-variance features whose means differ by {SCHEME_DELTA} standard deviations
        along one feature, so that the best possible classifier is right 75% of the time. Each experiment draws {n} trials, fits shrinkage LDA to all of
        them, and computes that classifier’s exact accuracy on unlimited new data (the truth); each scheme then estimates it from the same {n} trials.
        The standard error across folds is the standard deviation of the fold accuracies divided by √k, the error bar often reported; it is undefined
        for leave-one-out, whose folds score 0 or 1.
      </p>
      <CodeBlock title="scikit-learn: one simulated experiment, four cross-validation schemes" code={schemesCode(n)} />
    </div>
  );
}
