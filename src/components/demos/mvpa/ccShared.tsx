/**
 * Shared pieces of the compare-classifiers demos: the classifier line-up, seeded subsampling,
 * Gaussian noise, a hook that runs a long computation in slices without freezing the page, and a
 * plot of two score distributions.
 */
import { useEffect, useState } from 'react';
import { linearScale, niceTicks } from '../ui';
import { makeLda, makeLogistic, shuffleInPlace, withScaler } from '../../../lib/dsp/decoding';
import { fromLinear, makeCorrelationClassifier, makeGaussianNB, makeLinearSvm, type AnyClassifier } from '../../../lib/dsp/classifiers';
import { gaussian, rng } from '../../../lib/dsp/random';

export type ClfKey = 'slda' | 'lda' | 'logreg' | 'svm' | 'gnb' | 'corr';

export const CLASSIFIERS: { key: ClfKey; label: string; color: string; make: () => AnyClassifier }[] = [
  { key: 'slda', label: 'Shrinkage LDA', color: 'var(--accent)', make: () => fromLinear(withScaler(makeLda())) },
  { key: 'lda', label: 'LDA (no shrinkage)', color: 'var(--c-pitfall)', make: () => fromLinear(withScaler(makeLda({ shrinkage: null }))) },
  { key: 'logreg', label: 'Logistic (L2, α = 1)', color: 'var(--c-decide)', make: () => fromLinear(withScaler(makeLogistic({ alpha: 1, tol: 1e-8 }))) },
  { key: 'svm', label: 'Linear SVM (C = 1)', color: 'var(--c-math)', make: () => fromLinear(withScaler(makeLinearSvm({ C: 1, tol: 1e-6 }))) },
  { key: 'gnb', label: 'Gaussian naive Bayes', color: 'var(--c-choose)', make: () => makeGaussianNB() },
  { key: 'corr', label: 'Correlation (nearest mean)', color: 'var(--text-muted)', make: () => makeCorrelationClassifier() },
];

/** Seeded choice of nPer trials of each class (class 0 first), returned in ascending order. */
export function subsample(y: ArrayLike<number>, nPer: number, seed: number): number[] {
  const rand = rng(seed);
  const out: number[] = [];
  for (const c of [0, 1]) {
    const idx: number[] = [];
    for (let i = 0; i < y.length; i++) if ((y[i] ? 1 : 0) === c) idx.push(i);
    shuffleInPlace(idx, rand);
    out.push(...idx.slice(0, Math.min(nPer, idx.length)));
  }
  return out.sort((a, b) => a - b);
}

/** n × p matrix of independent standard normal values. */
export function noiseMatrix(n: number, p: number, seed: number): Float64Array[] {
  const g = gaussian(rng(seed));
  return Array.from({ length: n }, () => Float64Array.from({ length: p }, () => g()));
}

/**
 * Run `job` in slices: it is a generator that yields a progress fraction in [0, 1] and finally
 * returns its result. Restarts when deps change. Returns [result, progress].
 */
export function useSliced<T>(job: () => Generator<number, T, void>, deps: unknown[]): [T | null, number] {
  const [state, setState] = useState<{ result: T | null; progress: number }>({ result: null, progress: 0 });
  useEffect(() => {
    let cancelled = false;
    setState({ result: null, progress: 0 });
    const gen = job();
    const step = () => {
      if (cancelled) return;
      const t0 = performance.now();
      let r = gen.next();
      while (!r.done && performance.now() - t0 < 40) r = gen.next();
      if (cancelled) return;
      if (r.done) setState({ result: r.value, progress: 1 });
      else {
        setState((s) => ({ result: s.result, progress: r.value as number }));
        setTimeout(step, 0);
      }
    };
    const id = setTimeout(step, 30);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return [state.result, state.progress];
}

export function Progress(props: { value: number; label: string }) {
  return (
    <p className="demo-readout" aria-live="polite">
      {props.label} {Math.round(props.value * 100)}%
    </p>
  );
}

/** Two (or more) score distributions as outlined histograms on a shared axis, with reference lines. */
export function Distributions(props: {
  sets: { values: ArrayLike<number>; color: string; label?: string }[];
  domain: [number, number];
  bins?: number;
  xLabel: string;
  vlines?: { x: number; label?: string; color?: string }[];
  height?: number;
  width?: number;
}) {
  const { sets, domain, bins = 40, xLabel, vlines = [], height = 220, width = 640 } = props;
  const W = width;
  const H = height;
  const m = { top: 14, right: 14, bottom: 42, left: 44 };
  const bw = (domain[1] - domain[0]) / bins;
  const counts = sets.map((s) => {
    const c = new Float64Array(bins);
    for (let i = 0; i < s.values.length; i++) {
      const k = Math.floor((s.values[i] - domain[0]) / bw + 1e-9);
      c[Math.max(0, Math.min(bins - 1, k))] += 1 / s.values.length;
    }
    return c;
  });
  const ymax = Math.max(...counts.flatMap((c) => Array.from(c))) * 1.08 || 1;
  const sx = linearScale(domain, [m.left, W - m.right]);
  const sy = linearScale([0, ymax], [H - m.bottom, m.top]);
  const xt = niceTicks(domain[0], domain[1], 6);
  const yt = niceTicks(0, ymax, 3);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`distributions of ${xLabel}`}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
          {Number(v.toPrecision(3))}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {counts.map((c, s) => {
        let d = `M${sx(domain[0])},${sy(0)}`;
        for (let k = 0; k < bins; k++) d += `L${sx(domain[0] + k * bw)},${sy(c[k])}L${sx(domain[0] + (k + 1) * bw)},${sy(c[k])}`;
        d += `L${sx(domain[1])},${sy(0)}`;
        return <path key={s} d={d} fill={sets[s].color} fillOpacity={0.18} stroke={sets[s].color} strokeWidth={1.6} />;
      })}
      {vlines.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="4 3" />
          {v.label && (
            <text x={sx(v.x) + 4} y={m.top + 10} className="tick">
              {v.label}
            </text>
          )}
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
        {xLabel}
      </text>
    </svg>
  );
}

export function mean(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s / v.length;
}

export function sd(v: ArrayLike<number>): number {
  const m = mean(v);
  let s = 0;
  for (let i = 0; i < v.length; i++) s += (v[i] - m) ** 2;
  return Math.sqrt(s / (v.length - 1));
}

export function quantile(v: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(v).sort();
  const pos = q * (s.length - 1);
  const lo = Math.floor(pos);
  return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (pos - lo);
}
