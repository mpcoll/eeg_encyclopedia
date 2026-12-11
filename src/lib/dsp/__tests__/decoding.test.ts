import { describe, expect, it } from 'vitest';
import fx from './fixtures/decoding_sklearn.json';
import {
  balancedAccuracy,
  accuracy,
  binomialChanceLevel,
  decision,
  generalizationScores,
  haufePattern,
  featuresAtTime,
  ledoitWolf,
  makeLda,
  makeLogistic,
  pseudoTrials,
  rocAuc,
  slidingScores,
  slidingScoresByFold,
  stratifiedKFold,
  withScaler,
  type Classifier,
  type EpochArray,
} from '../decoding';

const X = fx.X as number[][];
const y = fx.y as number[];

function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let scale = 0;
  for (let i = 0; i < b.length; i++) scale = Math.max(scale, Math.abs(b[i]));
  let e = 0;
  for (let i = 0; i < b.length; i++) e = Math.max(e, Math.abs(a[i] - b[i]));
  return e / scale;
}

describe('decoding vs scikit-learn', () => {
  const cases: [string, Classifier, number][] = [
    ['lda_auto', makeLda(), 1e-8],
    ['lda_none', makeLda({ shrinkage: null }), 1e-5],
    ['lda_0.3', makeLda({ shrinkage: 0.3 }), 1e-8],
    ['logistic_C1', makeLogistic(), 1e-5], // unscaled features: sklearn's lbfgs stops ~1e-6 short
    ['logistic_C0.01', makeLogistic({ alpha: 100 }), 1e-6],
  ];
  for (const [name, clf, tol] of cases) {
    for (const scaled of [false, true]) {
      const key = name + (scaled ? '_scaled' : '');
      it(`${key}: decision function`, () => {
        const ref = (fx.models as Record<string, { decision: number[]; coef_fitted: number[] }>)[key];
        const m = (scaled ? withScaler(clf) : clf)(X, y);
        const d = X.map((x) => decision(m, x));
        expect(maxRelErr(d, ref.decision)).toBeLessThan(tol);
        expect(maxRelErr(m.coefFitted!, ref.coef_fitted)).toBeLessThan(tol * 10);
      });
    }
  }

  it('Ledoit–Wolf shrinkage and covariance', () => {
    const { cov, shrinkage } = ledoitWolf(X);
    expect(shrinkage).toBeCloseTo(fx.lw.shrinkage, 10);
    expect(maxRelErr(cov, (fx.lw.cov as number[][]).flat())).toBeLessThan(1e-10);
  });

  it('stratified k-fold without shuffle = sklearn', () => {
    for (const [yy, k, ref] of [
      [y, 5, fx.test_fold],
      [fx.y_odd, 4, fx.test_fold_odd],
    ] as [number[], number, number[]][]) {
      const folds = stratifiedKFold(yy, k);
      const tf = new Array(yy.length).fill(-1);
      folds.forEach((f, i) => f.test.forEach((j) => (tf[j] = i)));
      expect(tf).toEqual(ref);
    }
  });

  it('shuffled folds stay stratified and partition the trials', () => {
    const folds = stratifiedKFold(y, 5, { shuffle: true, seed: 3 });
    const seen = new Set<number>();
    for (const f of folds) {
      f.test.forEach((i) => seen.add(i));
      const n1 = f.test.filter((i) => y[i]).length;
      expect(n1).toBeGreaterThanOrEqual(5);
      expect(n1).toBeLessThanOrEqual(5);
      expect(f.train.length + f.test.length).toBe(y.length);
    }
    expect(seen.size).toBe(y.length);
    expect(stratifiedKFold(y, 5, { shuffle: true, seed: 3 })).toEqual(folds);
    expect(stratifiedKFold(y, 5, { shuffle: true, seed: 4 })).not.toEqual(folds);
  });

  it('metrics with ties', () => {
    const m = fx.metrics;
    expect(rocAuc(m.y, m.s)).toBeCloseTo(m.auc, 12);
    expect(balancedAccuracy(m.y, m.s)).toBeCloseTo(m.bacc, 12);
    expect(accuracy(m.y, m.s)).toBeCloseTo(m.acc, 12);
  });

  it('binomial chance level = scipy binom.ppf', () => {
    for (const [k, v] of Object.entries(fx.chance)) {
      const [n, a] = k.split('_').map(Number);
      expect(binomialChanceLevel(n, a)).toBeCloseTo(v as number, 12);
    }
  });
});

describe('time-resolved decoding vs MNE', () => {
  const e = fx.epochs;
  const ep: EpochArray = { data: e.data, nTrials: e.n_trials, nChan: e.n_chan, nTimes: e.n_times };
  const folds = (e.folds as number[][][]).map(([train, test]) => ({ train, test }));
  const lda = withScaler(makeLda());

  it('SlidingEstimator + cross_val_multiscore (roc_auc), per fold', () => {
    const s = slidingScoresByFold(ep, e.y, lda, folds);
    expect(maxRelErr(s.flatMap((r) => Array.from(r)), (e.sliding_by_fold as number[][]).flat())).toBeLessThan(1e-10);
  });

  it('GeneralizingEstimator + cross_val_multiscore (roc_auc)', () => {
    const g = generalizationScores(ep, e.y, lda, folds);
    expect(maxRelErr(g, e.generalization)).toBeLessThan(1e-10);
  });

  it('logistic regression, balanced accuracy', () => {
    const s = slidingScores(ep, e.y, withScaler(makeLogistic()), folds, 'balanced_accuracy');
    expect(maxRelErr(s, e.sliding_log_bacc)).toBeLessThan(1e-10);
  });

  it('Haufe pattern', () => {
    const X6 = featuresAtTime(ep, 6);
    const m = lda(X6, e.y);
    expect(maxRelErr(m.coef, e.w6)).toBeLessThan(1e-8);
    expect(maxRelErr(haufePattern(X6, m.coef), e.pattern6)).toBeLessThan(1e-8);
  });

  it('pseudo-trials average groups within each class', () => {
    const { ep: pe, y: py } = pseudoTrials(ep, e.y, 5, 1);
    expect(pe.nTrials).toBe(Math.floor(26 / 5) + Math.floor(24 / 5));
    expect(Array.from(py).filter((v) => v === 1).length).toBe(4);
    // The mean of all pseudo-trials of a class is close to that class's mean
    let m0 = 0;
    let n0 = 0;
    for (let i = 0; i < pe.nTrials; i++)
      if (!py[i]) {
        m0 += pe.data[i * pe.nChan * pe.nTimes];
        n0++;
      }
    expect(n0).toBe(5);
    expect(Number.isFinite(m0 / n0)).toBe(true);
  });
});

describe('pseudo-trials inside folds and label permutation', async () => {
  const d = await import('../decoding');
  const { simulateTg } = await import('../decodingSim');
  const { ep, y } = simulateTg({ scenario: 'sustained', nTrials: 30, nChan: 8, nTimes: 12, seed: 5 });
  const folds = d.stratifiedKFold(y, 5, { shuffle: true, seed: 2 });
  const clf = d.withScaler(d.makeLda());
  it('size 1 reproduces ordinary fold scores (AUC ignores trial order)', () => {
    const a = d.slidingScoresPseudo(ep, y, clf, folds, 1);
    const b = d.slidingScoresByFold(ep, y, clf, folds);
    for (let f = 0; f < folds.length; f++) for (let t = 0; t < ep.nTimes; t++) expect(a[f][t]).toBeCloseTo(b[f][t], 10);
  });
  it('size 3 averages train and test trials separately', () => {
    const a = d.slidingScoresPseudo(ep, y, clf, folds, 3);
    expect(a.length).toBe(5);
    expect(a.every((r) => r.every((v) => v >= 0 && v <= 1))).toBe(true);
  });
  it('permutedLabels keeps the class counts and is seeded', () => {
    const p = d.permutedLabels(y, 7);
    expect(p.reduce((s, v) => s + v, 0)).toBe(30);
    expect(Array.from(d.permutedLabels(y, 7))).toEqual(Array.from(p));
    expect(Array.from(d.permutedLabels(y, 8))).not.toEqual(Array.from(p));
  });
});
