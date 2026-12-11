/**
 * Classifiers for the analysis/compare-classifiers page that src/lib/dsp/decoding.ts does not
 * provide, and a cross-validation helper for classifiers whose decision function is not linear.
 * Tested against scikit-learn 1.10 (src/lib/dsp/__tests__/classifiers.test.ts, fixture from
 * data/scripts/make_classifier_fixtures.py).
 *
 * - makeLinearSvm: sklearn LinearSVC (squared hinge loss, L2 penalty, intercept_scaling = 1, so
 *   the intercept is penalized like a weight), solved by dual coordinate descent as in liblinear.
 * - makeGaussianNB: sklearn GaussianNB (per-class means and variances, var_smoothing = 1e-9).
 * - makeCorrelationClassifier: nearest class mean by Pearson correlation across features (no
 *   sklearn equivalent; tested against numpy).
 */
import { decision, score, type Classifier, type Fold, type Labels, type LinearModel, type Scoring } from './decoding';
import { rng } from './random';

/** A fitted model reduced to its decision function: positive = class 1. */
export type Scorer = (x: ArrayLike<number>) => number;
/** Any classifier: fit on rows X with labels y (0/1), return the decision function. */
export type AnyClassifier = (X: ArrayLike<number>[], y: Labels) => Scorer;

/** Wrap a linear classifier from decoding.ts. */
export function fromLinear(clf: Classifier): AnyClassifier {
  return (X, y) => {
    const m = clf(X, y);
    return (x) => decision(m, x);
  };
}

/**
 * Linear SVM, sklearn LinearSVC(C=C, loss='squared_hinge', dual=True): minimizes
 * ½‖w̃‖² + C Σ max(0, 1 − ỹᵢ w̃·x̃ᵢ)² with x̃ = [x, 1] (the intercept is the last weight and is
 * penalized). Dual coordinate descent (Hsieh et al., 2008, as liblinear), random order per sweep.
 */
export function makeLinearSvm(opts: { C?: number; tol?: number; maxIter?: number; seed?: number } = {}): Classifier {
  const C = opts.C ?? 1;
  const tol = opts.tol ?? 1e-10;
  const maxIter = opts.maxIter ?? 20000;
  return (X, y) => {
    const n = X.length;
    const p = X[0].length;
    const d = p + 1;
    const Dii = 1 / (2 * C);
    const w = new Float64Array(d);
    const alpha = new Float64Array(n);
    const sgn = Float64Array.from({ length: n }, (_, i) => (y[i] ? 1 : -1));
    const Qii = Float64Array.from({ length: n }, (_, i) => {
      let s = 1; // the bias feature
      const x = X[i];
      for (let j = 0; j < p; j++) s += x[j] * x[j];
      return s + Dii;
    });
    const order = Array.from({ length: n }, (_, i) => i);
    const rand = rng(opts.seed ?? 1);
    for (let it = 0; it < maxIter; it++) {
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      let maxPG = 0;
      for (const i of order) {
        const x = X[i];
        let wx = w[p];
        for (let j = 0; j < p; j++) wx += w[j] * x[j];
        const G = sgn[i] * wx - 1 + Dii * alpha[i];
        const PG = alpha[i] > 0 ? G : Math.min(G, 0);
        maxPG = Math.max(maxPG, Math.abs(PG));
        if (PG !== 0) {
          const old = alpha[i];
          alpha[i] = Math.max(old - G / Qii[i], 0);
          const delta = (alpha[i] - old) * sgn[i];
          if (delta !== 0) {
            for (let j = 0; j < p; j++) w[j] += delta * x[j];
            w[p] += delta;
          }
        }
      }
      if (maxPG < tol) break;
    }
    const coef = w.slice(0, p);
    return { coef, intercept: w[p], coefFitted: coef } satisfies LinearModel;
  };
}

/**
 * Gaussian naive Bayes, sklearn GaussianNB(var_smoothing): per-class means and variances
 * (ddof 0) plus var_smoothing × the largest feature variance; priors = class proportions.
 * Decision value = log P(class 1 | x) − log P(class 0 | x). Quadratic, not linear, in x.
 */
export function makeGaussianNB(opts: { varSmoothing?: number } = {}): AnyClassifier {
  const vs = opts.varSmoothing ?? 1e-9;
  return (X, y) => {
    const n = X.length;
    const p = X[0].length;
    // largest variance over features, all training rows
    let maxVar = 0;
    for (let j = 0; j < p; j++) {
      let m = 0;
      for (let i = 0; i < n; i++) m += X[i][j];
      m /= n;
      let v = 0;
      for (let i = 0; i < n; i++) v += (X[i][j] - m) ** 2;
      maxVar = Math.max(maxVar, v / n);
    }
    const eps = vs * maxVar;
    const stats = [0, 1].map((c) => {
      const rows = X.filter((_, i) => (y[i] ? 1 : 0) === c);
      const mu = new Float64Array(p);
      const v = new Float64Array(p);
      for (const r of rows) for (let j = 0; j < p; j++) mu[j] += r[j] / rows.length;
      for (const r of rows) for (let j = 0; j < p; j++) v[j] += (r[j] - mu[j]) ** 2 / rows.length;
      let logNorm = Math.log(rows.length / n);
      for (let j = 0; j < p; j++) {
        v[j] += eps;
        logNorm -= 0.5 * Math.log(2 * Math.PI * v[j]);
      }
      return { mu, v, logNorm };
    });
    return (x) => {
      const jll = stats.map(({ mu, v, logNorm }) => {
        let s = logNorm;
        for (let j = 0; j < p; j++) s -= (0.5 * (x[j] - mu[j]) ** 2) / v[j];
        return s;
      });
      return jll[1] - jll[0];
    };
  };
}

function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const p = a.length;
  let ma = 0;
  let mb = 0;
  for (let j = 0; j < p; j++) {
    ma += a[j] / p;
    mb += b[j] / p;
  }
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let j = 0; j < p; j++) {
    sab += (a[j] - ma) * (b[j] - mb);
    saa += (a[j] - ma) ** 2;
    sbb += (b[j] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/**
 * Correlation classifier (nearest class mean by correlation): decision value = r(x, mean of
 * class 1) − r(x, mean of class 0), correlations across features. Ignores the overall amplitude
 * and offset of each pattern, and the covariance of the noise.
 */
export function makeCorrelationClassifier(): AnyClassifier {
  return (X, y) => {
    const p = X[0].length;
    const means = [0, 1].map((c) => {
      const m = new Float64Array(p);
      let k = 0;
      X.forEach((r, i) => {
        if ((y[i] ? 1 : 0) === c) {
          k++;
          for (let j = 0; j < p; j++) m[j] += r[j];
        }
      });
      for (let j = 0; j < p; j++) m[j] /= k;
      return m;
    });
    return (x) => pearson(x, means[1]) - pearson(x, means[0]);
  };
}

/** Cross-validated score, one value per fold, for any classifier. */
export function crossValScoreAny(X: ArrayLike<number>[], y: Labels, clf: AnyClassifier, folds: Fold[], scoring: Scoring = 'accuracy'): number[] {
  return folds.map(({ train, test }) => {
    const f = clf(
      train.map((i) => X[i]),
      train.map((i) => y[i]),
    );
    return score(
      scoring,
      test.map((i) => y[i]),
      test.map((i) => f(X[i])),
    );
  });
}

/** Pooled cross-validated predictions: the decision value of every row from the fold that tested it. */
export function crossValDecisions(X: ArrayLike<number>[], y: Labels, clf: AnyClassifier, folds: Fold[]): Float64Array {
  const out = new Float64Array(X.length);
  for (const { train, test } of folds) {
    const f = clf(
      train.map((i) => X[i]),
      train.map((i) => y[i]),
    );
    for (const i of test) out[i] = f(X[i]);
  }
  return out;
}
