/**
 * Linear decoding of EEG patterns (two classes), as scikit-learn / MNE-Python do it.
 *
 * - Classifiers are fitted on a training set and return a linear model in the ORIGINAL feature space:
 *   decision(x) = x·coef + intercept, class 1 when decision > 0 (sklearn's predict for two classes).
 * - makeLda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto' | float | None) — the
 *   Ledoit–Wolf shrinkage is computed on standardized class data, exactly as sklearn's _cov.
 * - makeLogistic: LogisticRegression(alpha = 1/C, L2 penalty, unpenalized intercept), solved by Newton's
 *   method to a tight tolerance (sklearn's lbfgs reaches the same optimum to ~1e-5).
 * - withScaler: StandardScaler fitted on the training fold only (a Pipeline), folded into coef.
 * - stratifiedKFold: sklearn's StratifiedKFold allocation; with shuffle, the per-class fold labels
 *   are shuffled with the site's seeded mulberry32 (src/lib/dsp/random.ts) instead of numpy's
 *   RandomState — the code panels port that shuffle to Python and pass the folds explicitly.
 * - rocAuc: Mann–Whitney with tied ranks averaged = sklearn.metrics.roc_auc_score.
 * - slidingScores / generalizationScores: mne.decoding.SlidingEstimator / GeneralizingEstimator
 *   with cross_val_multiscore (mean over folds).
 *
 * Labels are 0/1. Epoch data are trials × channels × times, row-major.
 */
import { cholesky, eigSym } from './linalg';
import { rng } from './random';

export type Labels = ArrayLike<number>;

export interface LinearModel {
  /** Weights in the original feature space. */
  coef: Float64Array;
  intercept: number;
  /** Weights in the space the classifier saw (standardized features with withScaler). */
  coefFitted?: Float64Array;
}

export type Classifier = (X: ArrayLike<number>[], y: Labels) => LinearModel;

export interface EpochArray {
  data: ArrayLike<number>;
  nTrials: number;
  nChan: number;
  nTimes: number;
}

export interface Fold {
  train: number[];
  test: number[];
}

export type Scoring = 'roc_auc' | 'accuracy' | 'balanced_accuracy';

// ---------------------------------------------------------------- small helpers

function nFeat(X: ArrayLike<number>[]): number {
  return X[0].length;
}

/** x·w + b */
export function decision(model: LinearModel, x: ArrayLike<number>): number {
  let s = model.intercept;
  const w = model.coef;
  for (let i = 0; i < w.length; i++) s += x[i] * w[i];
  return s;
}

/** Column means and population SDs (ddof 0); SD 0 → 1, as sklearn's StandardScaler. */
export function fitScaler(X: ArrayLike<number>[]): { mean: Float64Array; scale: Float64Array } {
  const n = X.length;
  const p = nFeat(X);
  const mean = new Float64Array(p);
  const scale = new Float64Array(p);
  for (const x of X) for (let j = 0; j < p; j++) mean[j] += x[j];
  for (let j = 0; j < p; j++) mean[j] /= n;
  for (const x of X)
    for (let j = 0; j < p; j++) {
      const d = x[j] - mean[j];
      scale[j] += d * d;
    }
  for (let j = 0; j < p; j++) {
    const s = Math.sqrt(scale[j] / n);
    scale[j] = s > 0 ? s : 1;
  }
  return { mean, scale };
}

/** Empirical covariance (ddof 0) of rows of X around their mean, p × p row-major. */
export function empiricalCovariance(X: ArrayLike<number>[]): Float64Array {
  const n = X.length;
  const p = nFeat(X);
  const mean = new Float64Array(p);
  for (const x of X) for (let j = 0; j < p; j++) mean[j] += x[j];
  for (let j = 0; j < p; j++) mean[j] /= n;
  const C = new Float64Array(p * p);
  const d = new Float64Array(p);
  for (const x of X) {
    for (let j = 0; j < p; j++) d[j] = x[j] - mean[j];
    for (let i = 0; i < p; i++) {
      const di = d[i];
      for (let j = i; j < p; j++) C[i * p + j] += di * d[j];
    }
  }
  for (let i = 0; i < p; i++)
    for (let j = i; j < p; j++) {
      C[i * p + j] /= n;
      C[j * p + i] = C[i * p + j];
    }
  return C;
}

/**
 * Ledoit–Wolf shrinkage intensity and shrunk covariance of the rows of X (centred first), the same
 * formula as sklearn.covariance.ledoit_wolf (single block).
 */
export function ledoitWolf(X: ArrayLike<number>[]): { cov: Float64Array; shrinkage: number } {
  const n = X.length;
  const p = nFeat(X);
  const mean = new Float64Array(p);
  for (const x of X) for (let j = 0; j < p; j++) mean[j] += x[j];
  for (let j = 0; j < p; j++) mean[j] /= n;
  const Xc = X.map((x) => {
    const r = new Float64Array(p);
    for (let j = 0; j < p; j++) r[j] = x[j] - mean[j];
    return r;
  });
  const S = new Float64Array(p * p); // XᵀX
  const S2 = new Float64Array(p * p); // (X²)ᵀ X²
  const tr = new Float64Array(p);
  for (const r of Xc) {
    for (let i = 0; i < p; i++) {
      const ri = r[i];
      const ri2 = ri * ri;
      tr[i] += ri2;
      for (let j = 0; j < p; j++) {
        S[i * p + j] += ri * r[j];
        S2[i * p + j] += ri2 * r[j] * r[j];
      }
    }
  }
  let shrinkage = 0;
  let mu = 0;
  for (let j = 0; j < p; j++) mu += tr[j] / n;
  const trSum = mu; // sum of emp_cov_trace
  mu /= p;
  if (p > 1) {
    let beta_ = 0;
    let delta_ = 0;
    for (let k = 0; k < p * p; k++) {
      beta_ += S2[k];
      delta_ += S[k] * S[k];
    }
    delta_ /= n * n;
    let beta = (1 / (p * n)) * (beta_ / n - delta_);
    let delta = delta_ - 2 * mu * trSum + p * mu * mu;
    delta /= p;
    beta = Math.min(beta, delta);
    shrinkage = beta === 0 ? 0 : beta / delta;
  }
  const cov = new Float64Array(p * p);
  let trace = 0;
  for (let i = 0; i < p; i++) trace += S[i * p + i] / n;
  const muE = trace / p;
  for (let k = 0; k < p * p; k++) cov[k] = (1 - shrinkage) * (S[k] / n);
  for (let i = 0; i < p; i++) cov[i * p + i] += shrinkage * muE;
  return { cov, shrinkage };
}

/** sklearn's _cov(X, shrinkage): 'auto' = Ledoit–Wolf on standardized data, rescaled. */
function classCov(X: ArrayLike<number>[], shrinkage: 'auto' | number | null): Float64Array {
  const p = nFeat(X);
  if (shrinkage === 'auto') {
    const { mean, scale } = fitScaler(X);
    const Z = X.map((x) => {
      const r = new Float64Array(p);
      for (let j = 0; j < p; j++) r[j] = (x[j] - mean[j]) / scale[j];
      return r;
    });
    const { cov } = ledoitWolf(Z);
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) cov[i * p + j] *= scale[i] * scale[j];
    return cov;
  }
  const emp = empiricalCovariance(X);
  if (!shrinkage) return emp;
  let mu = 0;
  for (let i = 0; i < p; i++) mu += emp[i * p + i];
  mu /= p;
  for (let k = 0; k < p * p; k++) emp[k] *= 1 - shrinkage;
  for (let i = 0; i < p; i++) emp[i * p + i] += shrinkage * mu;
  return emp;
}

/**
 * Solve the symmetric system C x = b for several right-hand sides. Minimum-norm least squares (as
 * scipy.linalg.lstsq, rank cutoff eps·p·λmax) through one eigendecomposition; when C is known to be
 * well conditioned (shrunk covariance), a Cholesky solve gives the same answer much faster.
 */
function solveSym(C: Float64Array, bs: ArrayLike<number>[], p: number, regularized: boolean): Float64Array[] {
  if (regularized) {
    let L: Float64Array | null = null;
    try {
      L = cholesky(C, p);
    } catch {
      L = null;
    }
    if (L) {
      return bs.map((b) => {
        const z = new Float64Array(p);
        for (let i = 0; i < p; i++) {
          let v = b[i];
          for (let k = 0; k < i; k++) v -= L![i * p + k] * z[k];
          z[i] = v / L![i * p + i];
        }
        const x = new Float64Array(p);
        for (let i = p - 1; i >= 0; i--) {
          let v = z[i];
          for (let k = i + 1; k < p; k++) v -= L![k * p + i] * x[k];
          x[i] = v / L![i * p + i];
        }
        return x;
      });
    }
  }
  const { values, vectors } = eigSym(C, p);
  const cutoff = Math.max(values[0], 0) * p * 2.220446049250313e-16;
  return bs.map((b) => {
    const x = new Float64Array(p);
    for (let k = 0; k < p; k++) {
      const l = values[k];
      if (!(l > cutoff)) continue;
      let proj = 0;
      for (let j = 0; j < p; j++) proj += vectors[j * p + k] * b[j];
      proj /= l;
      for (let i = 0; i < p; i++) x[i] += proj * vectors[i * p + k];
    }
    return x;
  });
}

// ---------------------------------------------------------------- classifiers

/**
 * Two-class LDA, sklearn LinearDiscriminantAnalysis(solver='lsqr', shrinkage=...), priors from
 * the class proportions. shrinkage: 'auto' (Ledoit–Wolf, default), a number in [0, 1], or null.
 */
export function makeLda(opts: { shrinkage?: 'auto' | number | null } = {}): Classifier {
  const shrinkage = opts.shrinkage === undefined ? 'auto' : opts.shrinkage;
  return (X, y) => {
    const p = nFeat(X);
    const groups: ArrayLike<number>[][] = [[], []];
    for (let i = 0; i < X.length; i++) groups[y[i] ? 1 : 0].push(X[i]);
    const n = X.length;
    const priors = [groups[0].length / n, groups[1].length / n];
    const means = groups.map((g) => {
      const m = new Float64Array(p);
      for (const x of g) for (let j = 0; j < p; j++) m[j] += x[j];
      for (let j = 0; j < p; j++) m[j] /= g.length;
      return m;
    });
    const C = new Float64Array(p * p);
    for (let k = 0; k < 2; k++) {
      const ck = classCov(groups[k], shrinkage);
      for (let i = 0; i < p * p; i++) C[i] += priors[k] * ck[i];
    }
    const [w0, w1] = solveSym(C, means, p, shrinkage === 'auto' || (typeof shrinkage === 'number' && shrinkage > 0));
    const coef = new Float64Array(p);
    let m0w0 = 0;
    let m1w1 = 0;
    for (let j = 0; j < p; j++) {
      coef[j] = w1[j] - w0[j];
      m0w0 += means[0][j] * w0[j];
      m1w1 += means[1][j] * w1[j];
    }
    const intercept = -0.5 * m1w1 + Math.log(priors[1]) - (-0.5 * m0w0 + Math.log(priors[0]));
    return { coef, intercept, coefFitted: coef };
  };
}

/**
 * L2-penalized logistic regression, sklearn LogisticRegression(alpha=α) (α = 1/C; sklearn ≥ 1.10
 * deprecates C), intercept not penalized: minimizes ½α‖w‖² + Σ log(1 + exp(−ỹ f)), by Newton's
 * method. Default α = 1 (sklearn's default).
 */
export function makeLogistic(opts: { alpha?: number; C?: number; maxIter?: number; tol?: number } = {}): Classifier {
  const C = opts.alpha !== undefined ? 1 / opts.alpha : (opts.C ?? 1);
  const maxIter = opts.maxIter ?? 100;
  const tol = opts.tol ?? 1e-10;
  return (X, y) => {
    const n = X.length;
    const p = nFeat(X);
    const d = p + 1; // last = intercept
    const beta = new Float64Array(d);
    const f = new Float64Array(n);
    for (let it = 0; it < maxIter; it++) {
      const g = new Float64Array(d);
      const H = new Float64Array(d * d);
      for (let i = 0; i < n; i++) {
        const x = X[i];
        let s = beta[p];
        for (let j = 0; j < p; j++) s += beta[j] * x[j];
        f[i] = s;
        const pr = 1 / (1 + Math.exp(-s));
        const r = C * (pr - (y[i] ? 1 : 0));
        const wgt = C * pr * (1 - pr);
        for (let a = 0; a < p; a++) {
          g[a] += r * x[a];
          const wa = wgt * x[a];
          for (let b = a; b < p; b++) H[a * d + b] += wa * x[b];
          H[a * d + p] += wa;
        }
        g[p] += r;
        H[p * d + p] += wgt;
      }
      for (let a = 0; a < p; a++) {
        g[a] += beta[a];
        H[a * d + a] += 1;
      }
      for (let a = 0; a < d; a++) for (let b = a + 1; b < d; b++) H[b * d + a] = H[a * d + b];
      const step = solveSym(H, [g], d, true)[0];
      let maxStep = 0;
      for (let a = 0; a < d; a++) {
        beta[a] -= step[a];
        maxStep = Math.max(maxStep, Math.abs(step[a]));
      }
      if (maxStep < tol) break;
    }
    const coef = beta.slice(0, p);
    return { coef, intercept: beta[p], coefFitted: coef };
  };
}

/** A Pipeline(StandardScaler(), clf): the scaler is fitted on the training data only. */
export function withScaler(clf: Classifier): Classifier {
  return (X, y) => {
    const p = nFeat(X);
    const { mean, scale } = fitScaler(X);
    const Z = X.map((x) => {
      const r = new Float64Array(p);
      for (let j = 0; j < p; j++) r[j] = (x[j] - mean[j]) / scale[j];
      return r;
    });
    const m = clf(Z, y);
    const coef = new Float64Array(p);
    let b = m.intercept;
    for (let j = 0; j < p; j++) {
      coef[j] = m.coef[j] / scale[j];
      b -= mean[j] * coef[j];
    }
    return { coef, intercept: b, coefFitted: m.coef };
  };
}

// ---------------------------------------------------------------- cross-validation

/**
 * Stratified k-fold, sklearn's allocation (StratifiedKFold._make_test_folds): classes are sorted,
 * fold sizes per class come from np.bincount(y_sorted[i::k]); without shuffle each class's
 * samples (in their original order) fill folds 0, 0, …, 1, 1, …; with shuffle the per-class
 * fold labels are shuffled (Fisher–Yates, mulberry32(seed)), class 0 first.
 */
export function stratifiedKFold(y: Labels, k: number, opts: { shuffle?: boolean; seed?: number } = {}): Fold[] {
  const n = y.length;
  const yb = Array.from({ length: n }, (_, i) => (y[i] ? 1 : 0));
  const sorted = [...yb].sort((a, b) => a - b);
  const alloc = Array.from({ length: k }, (_, i) => {
    const c = [0, 0];
    for (let j = i; j < n; j += k) c[sorted[j]]++;
    return c;
  });
  const testFold = new Int32Array(n);
  const rand = opts.shuffle ? rng(opts.seed ?? 0) : null;
  for (let cls = 0; cls < 2; cls++) {
    const labels: number[] = [];
    for (let f = 0; f < k; f++) for (let r = 0; r < alloc[f][cls]; r++) labels.push(f);
    if (rand) shuffleInPlace(labels, rand);
    let q = 0;
    for (let i = 0; i < n; i++) if (yb[i] === cls) testFold[i] = labels[q++];
  }
  const folds: Fold[] = [];
  for (let f = 0; f < k; f++) {
    const train: number[] = [];
    const test: number[] = [];
    for (let i = 0; i < n; i++) (testFold[i] === f ? test : train).push(i);
    folds.push({ train, test });
  }
  return folds;
}

/** Fisher–Yates from the end, j = floor(rand()·(i+1)). */
export function shuffleInPlace<T>(a: T[], rand: () => number): T[] {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
  return a;
}

export function leaveOneOut(n: number): Fold[] {
  return Array.from({ length: n }, (_, i) => ({
    train: Array.from({ length: n - 1 }, (_, j) => (j < i ? j : j + 1)),
    test: [i],
  }));
}

// ---------------------------------------------------------------- metrics

/** Area under the ROC curve (ties get average ranks), = sklearn roc_auc_score. NaN if one class. */
export function rocAuc(y: Labels, score: ArrayLike<number>): number {
  const n = y.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => score[a] - score[b]);
  const ranks = new Float64Array(n);
  for (let i = 0; i < n; ) {
    let j = i;
    while (j + 1 < n && score[idx[j + 1]] === score[idx[i]]) j++;
    const r = (i + j) / 2 + 1;
    for (let q = i; q <= j; q++) ranks[idx[q]] = r;
    i = j + 1;
  }
  let n1 = 0;
  let sumR = 0;
  for (let i = 0; i < n; i++)
    if (y[i]) {
      n1++;
      sumR += ranks[i];
    }
  const n0 = n - n1;
  if (n1 === 0 || n0 === 0) return NaN;
  return (sumR - (n1 * (n1 + 1)) / 2) / (n1 * n0);
}

export function accuracy(y: Labels, score: ArrayLike<number>): number {
  let c = 0;
  for (let i = 0; i < y.length; i++) if ((score[i] > 0 ? 1 : 0) === (y[i] ? 1 : 0)) c++;
  return c / y.length;
}

/** Mean of the per-class recalls (sklearn balanced_accuracy_score). */
export function balancedAccuracy(y: Labels, score: ArrayLike<number>): number {
  const hit = [0, 0];
  const tot = [0, 0];
  for (let i = 0; i < y.length; i++) {
    const c = y[i] ? 1 : 0;
    tot[c]++;
    if ((score[i] > 0 ? 1 : 0) === c) hit[c]++;
  }
  const r = [0, 1].filter((c) => tot[c] > 0).map((c) => hit[c] / tot[c]);
  return r.reduce((a, b) => a + b, 0) / r.length;
}

export function score(scoring: Scoring, y: Labels, s: ArrayLike<number>): number {
  return scoring === 'roc_auc' ? rocAuc(y, s) : scoring === 'accuracy' ? accuracy(y, s) : balancedAccuracy(y, s);
}

/** Cross-validated score of one feature matrix: one value per fold. */
export function crossValScore(X: ArrayLike<number>[], y: Labels, clf: Classifier, folds: Fold[], scoring: Scoring = 'roc_auc'): number[] {
  return folds.map(({ train, test }) => {
    const m = clf(
      train.map((i) => X[i]),
      train.map((i) => y[i]),
    );
    return score(
      scoring,
      test.map((i) => y[i]),
      test.map((i) => decision(m, X[i])),
    );
  });
}

// ---------------------------------------------------------------- epochs: time-resolved decoding

/** Channel vector of trial `i` at time sample `t`. */
export function featuresAt(ep: EpochArray, i: number, t: number): Float64Array {
  const x = new Float64Array(ep.nChan);
  const base = i * ep.nChan * ep.nTimes + t;
  for (let c = 0; c < ep.nChan; c++) x[c] = ep.data[base + c * ep.nTimes];
  return x;
}

/** All trials' channel vectors at time t. */
export function featuresAtTime(ep: EpochArray, t: number): Float64Array[] {
  return Array.from({ length: ep.nTrials }, (_, i) => featuresAt(ep, i, t));
}

/**
 * Time-resolved decoding (MNE SlidingEstimator + cross_val_multiscore): a classifier per time
 * sample, trained and tested on that sample. Returns per-fold scores [fold][time].
 */
export function slidingScoresByFold(ep: EpochArray, y: Labels, clf: Classifier, folds: Fold[], scoring: Scoring = 'roc_auc'): Float64Array[] {
  const out = folds.map(() => new Float64Array(ep.nTimes));
  for (let t = 0; t < ep.nTimes; t++) {
    const X = featuresAtTime(ep, t);
    const s = crossValScore(X, y, clf, folds, scoring);
    for (let f = 0; f < folds.length; f++) out[f][t] = s[f];
  }
  return out;
}

/** Mean over folds of slidingScoresByFold. */
export function slidingScores(ep: EpochArray, y: Labels, clf: Classifier, folds: Fold[], scoring: Scoring = 'roc_auc'): Float64Array {
  return meanRows(slidingScoresByFold(ep, y, clf, folds, scoring));
}

/**
 * Temporal generalization (MNE GeneralizingEstimator + cross_val_multiscore): train at each time,
 * test at every time. Returns the fold-mean matrix, row-major [train time][test time].
 */
export function generalizationScores(ep: EpochArray, y: Labels, clf: Classifier, folds: Fold[], scoring: Scoring = 'roc_auc'): Float64Array {
  const T = ep.nTimes;
  const out = new Float64Array(T * T);
  const feats = Array.from({ length: T }, (_, t) => featuresAtTime(ep, t));
  for (const { train, test } of folds) {
    const yTest = test.map((i) => y[i]);
    const yTrain = train.map((i) => y[i]);
    for (let t1 = 0; t1 < T; t1++) {
      const m = clf(
        train.map((i) => feats[t1][i]),
        yTrain,
      );
      for (let t2 = 0; t2 < T; t2++) {
        out[t1 * T + t2] += score(
          scoring,
          yTest,
          test.map((i) => decision(m, feats[t2][i])),
        );
      }
    }
  }
  for (let k = 0; k < T * T; k++) out[k] /= folds.length;
  return out;
}

/** Fit on all trials at each time (for weights and patterns): models[t]. */
export function fitPerTime(ep: EpochArray, y: Labels, clf: Classifier): LinearModel[] {
  return Array.from({ length: ep.nTimes }, (_, t) => clf(featuresAtTime(ep, t), y));
}

// ---------------------------------------------------------------- patterns, pseudo-trials, chance

/**
 * Activation pattern of a linear decoder (Haufe et al. 2014): A = Σx w / (wᵀ Σx w), with Σx the
 * covariance of the features (ddof 0). For one decoder this is cov(X, ŷ)/var(ŷ).
 */
export function haufePattern(X: ArrayLike<number>[], w: ArrayLike<number>): Float64Array {
  const p = nFeat(X);
  const C = empiricalCovariance(X);
  const a = new Float64Array(p);
  let s = 0;
  for (let i = 0; i < p; i++) {
    let v = 0;
    for (let j = 0; j < p; j++) v += C[i * p + j] * w[j];
    a[i] = v;
    s += v * w[i];
  }
  if (s > 0) for (let i = 0; i < p; i++) a[i] /= s;
  return a;
}

/**
 * Average random groups of `size` trials within each class into pseudo-trials (leftover trials
 * are dropped). Trial order is shuffled with mulberry32(seed). Returns new epochs and labels.
 */
export function pseudoTrials(ep: EpochArray, y: Labels, size: number, seed = 0): { ep: EpochArray; y: Uint8Array } {
  const rand = rng(seed);
  const per = ep.nChan * ep.nTimes;
  const outRows: Float64Array[] = [];
  const outY: number[] = [];
  for (let cls = 0; cls < 2; cls++) {
    const idx: number[] = [];
    for (let i = 0; i < ep.nTrials; i++) if ((y[i] ? 1 : 0) === cls) idx.push(i);
    shuffleInPlace(idx, rand);
    for (let g = 0; g + size <= idx.length; g += size) {
      const r = new Float64Array(per);
      for (let q = 0; q < size; q++) {
        const base = idx[g + q] * per;
        for (let k = 0; k < per; k++) r[k] += ep.data[base + k];
      }
      for (let k = 0; k < per; k++) r[k] /= size;
      outRows.push(r);
      outY.push(cls);
    }
  }
  const data = new Float64Array(outRows.length * per);
  outRows.forEach((r, i) => data.set(r, i * per));
  return { ep: { data, nTrials: outRows.length, nChan: ep.nChan, nTimes: ep.nTimes }, y: Uint8Array.from(outY) };
}

/** The trials idx of an EpochArray (copied). */
export function subsetEpochs(ep: EpochArray, idx: ArrayLike<number>): EpochArray {
  const per = ep.nChan * ep.nTimes;
  const data = new Float64Array(idx.length * per);
  for (let k = 0; k < idx.length; k++) {
    const src = idx[k] * per;
    for (let j = 0; j < per; j++) data[k * per + j] = ep.data[src + j];
  }
  return { data, nTrials: idx.length, nChan: ep.nChan, nTimes: ep.nTimes };
}

/**
 * Time-resolved decoding on pseudo-trials formed inside each fold: the training and the test
 * trials of fold f are averaged in groups of `size` separately (pseudoTrials with seeds
 * seed + f and seed + 100 + f), so no trial contributes to both. Returns per-fold scores.
 */
export function slidingScoresPseudo(
  ep: EpochArray,
  y: Labels,
  clf: Classifier,
  folds: Fold[],
  size: number,
  scoring: Scoring = 'roc_auc',
  seed = 0,
): Float64Array[] {
  return folds.map(({ train, test }, f) => {
    const tr = pseudoTrials(subsetEpochs(ep, train), train.map((i) => y[i]), size, seed + f);
    const te = pseudoTrials(subsetEpochs(ep, test), test.map((i) => y[i]), size, seed + 100 + f);
    const out = new Float64Array(ep.nTimes);
    for (let t = 0; t < ep.nTimes; t++) {
      const m = clf(featuresAtTime(tr.ep, t), tr.y);
      const Xt = featuresAtTime(te.ep, t);
      out[t] = score(scoring, te.y, Xt.map((x) => decision(m, x)));
    }
    return out;
  });
}

/** Labels shuffled with mulberry32(seed) (Fisher–Yates), for a permutation null. */
export function permutedLabels(y: Labels, seed: number): Uint8Array {
  const a = Array.from({ length: y.length }, (_, i) => (y[i] ? 1 : 0));
  shuffleInPlace(a, rng(seed));
  return Uint8Array.from(a);
}

/** log of the binomial coefficient. */
function logChoose(n: number, k: number): number {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
  return s;
}

/**
 * Accuracy that a classifier guessing at random (p = 1/nClasses) exceeds with probability alpha
 * on n test trials (Combrisson & Jerbi 2015: binoinv(1 − alpha, n, 1/c)/n, scipy's binom.ppf).
 */
export function binomialChanceLevel(n: number, alpha = 0.05, nClasses = 2): number {
  const p = 1 / nClasses;
  let cdf = 0;
  for (let k = 0; k <= n; k++) {
    cdf += Math.exp(logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p));
    if (cdf >= 1 - alpha - 1e-12) return k / n;
  }
  return 1;
}

export function meanRows(rows: ArrayLike<number>[]): Float64Array {
  const m = new Float64Array(rows[0].length);
  for (const r of rows) for (let j = 0; j < m.length; j++) m[j] += r[j];
  for (let j = 0; j < m.length; j++) m[j] /= rows.length;
  return m;
}

/** Time adjacency (a chain) for cluster tests over decoding time courses. */
export function chainAdjacency(n: number): number[][] {
  return Array.from({ length: n }, (_, i) => [i - 1, i + 1].filter((j) => j >= 0 && j < n));
}

/** Time adjacency of a T × T generalization matrix (4-neighbour grid), index = t1·T + t2. */
export function gridAdjacency(T: number): number[][] {
  const adj: number[][] = [];
  for (let a = 0; a < T; a++)
    for (let b = 0; b < T; b++) {
      const nb: number[] = [];
      if (a > 0) nb.push((a - 1) * T + b);
      if (a < T - 1) nb.push((a + 1) * T + b);
      if (b > 0) nb.push(a * T + b - 1);
      if (b < T - 1) nb.push(a * T + b + 1);
      adj.push(nb);
    }
  return adj;
}
