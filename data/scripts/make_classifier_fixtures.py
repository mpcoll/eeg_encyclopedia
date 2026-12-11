"""Test fixtures for src/lib/dsp/classifiers.ts, computed with scikit-learn 1.10 and numpy.

    pip install scikit-learn
    python data/scripts/make_classifier_fixtures.py --out src/lib/dsp/__tests__/fixtures/classifiers_sklearn.json
"""

import argparse
import json

import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="src/lib/dsp/__tests__/fixtures/classifiers_sklearn.json")
    args = ap.parse_args()
    rng = np.random.default_rng(3)
    n, p = 60, 8
    y = (rng.random(n) < 0.4).astype(int)  # imbalanced
    X = rng.normal(size=(n, p)) * rng.uniform(0.5, 1.5, p) + 0.8 * y[:, None] * rng.normal(size=p) + 0.3
    Xtest = rng.normal(size=(15, p)) * 2 + 1.5
    out = {"sklearn": sklearn.__version__, "X": X.tolist(), "y": y.tolist(), "Xtest": Xtest.tolist()}
    for C in (0.5, 0.02):
        svm = LinearSVC(C=C, loss="squared_hinge", dual=True, tol=1e-10, max_iter=1_000_000).fit(X, y)
        out[f"svm_C{C}"] = {"coef": svm.coef_[0].tolist(), "intercept": float(svm.intercept_[0]),
                            "decision": svm.decision_function(Xtest).tolist()}
    nb = GaussianNB().fit(X, y)
    lp = nb.predict_log_proba(Xtest)
    out["gnb_decision"] = (lp[:, 1] - lp[:, 0]).tolist()
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    corr = lambda a, b: np.corrcoef(a, b)[0, 1]
    out["corr_decision"] = [corr(x, m1) - corr(x, m0) for x in Xtest]
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
