import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { decision, stratifiedKFold, makeLda } from '../decoding';
import { crossValDecisions, crossValScoreAny, fromLinear, makeCorrelationClassifier, makeGaussianNB, makeLinearSvm } from '../classifiers';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/classifiers_sklearn.json'), 'utf8'));
const X: number[][] = fx.X;
const y: number[] = fx.y;
const Xt: number[][] = fx.Xtest;
const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number) => {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(tol);
};

describe('classifiers match scikit-learn', () => {
  for (const C of [0.5, 0.02]) {
    it(`LinearSVC(C=${C}) weights, intercept and decision values`, () => {
      const m = makeLinearSvm({ C })(X, y);
      const ref = fx[`svm_C${C}`];
      close(m.coef, ref.coef, 1e-7);
      expect(Math.abs(m.intercept - ref.intercept)).toBeLessThan(1e-7);
      close(
        Xt.map((x) => decision(m, x)),
        ref.decision,
        1e-6,
      );
    });
  }
  it('GaussianNB log-posterior difference', () => {
    const f = makeGaussianNB()(X, y);
    close(
      Xt.map((x) => f(x)),
      fx.gnb_decision,
      1e-8,
    );
  });
  it('correlation classifier (numpy)', () => {
    const f = makeCorrelationClassifier()(X, y);
    close(
      Xt.map((x) => f(x)),
      fx.corr_decision,
      1e-12,
    );
  });
  it('crossValScoreAny agrees with pooled decisions for a linear classifier', () => {
    const folds = stratifiedKFold(y, 5);
    const clf = fromLinear(makeLda());
    const per = crossValScoreAny(X, y, clf, folds, 'accuracy');
    const pooled = crossValDecisions(X, y, clf, folds);
    const acc = y.reduce((s, v, i) => s + ((pooled[i] > 0 ? 1 : 0) === v ? 1 : 0), 0) / y.length;
    const weighted = folds.reduce((s, f, k) => s + per[k] * f.test.length, 0) / y.length;
    expect(Math.abs(acc - weighted)).toBeLessThan(1e-12);
  });
});
