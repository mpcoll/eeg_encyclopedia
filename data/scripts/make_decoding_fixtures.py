"""Fixtures for src/lib/dsp/decoding.ts: scikit-learn and MNE-Python results on small simulated data.

Run from the repository root with scikit-learn and MNE-Python installed:
    python data/scripts/make_decoding_fixtures.py
Writes src/lib/dsp/__tests__/fixtures/decoding_sklearn.json.
"""

import json
from pathlib import Path

import mne
import numpy as np
import sklearn
from scipy.stats import binom
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("src/lib/dsp/__tests__/fixtures/decoding_sklearn.json")
rng = np.random.default_rng(7)


def r(a, d=12):
    return np.round(np.asarray(a, float), d).tolist()


# --- 1. Feature matrix: 60 trials (35 class 0, 25 class 1), 8 correlated features, unequal scales
n, p = 60, 8
y = np.r_[np.zeros(35, int), np.ones(25, int)]
rng.shuffle(y)
mix = rng.standard_normal((p, p))
X = rng.standard_normal((n, p)) @ mix * np.linspace(0.5, 30, p)
X[y == 1] += np.linspace(-1, 2, p) * 3
# A near-collinear extra feature (to exercise shrinkage)
X = np.c_[X, X[:, 0] * 0.999 + 1e-3 * rng.standard_normal(n)]
p = X.shape[1]

models = {}
for name, est in {
    "lda_auto": LDA(solver="lsqr", shrinkage="auto"),
    "lda_none": LDA(solver="lsqr", shrinkage=None),
    "lda_0.3": LDA(solver="lsqr", shrinkage=0.3),
    "logistic_C1": LogisticRegression(alpha=1.0, tol=1e-12, max_iter=100000),
    "logistic_C0.01": LogisticRegression(alpha=100.0, tol=1e-12, max_iter=100000),
}.items():
    for scaled in (False, True):
        pipe = make_pipeline(StandardScaler(), est) if scaled else est
        pipe.fit(X, y)
        clf = pipe[-1] if scaled else pipe
        key = name + ("_scaled" if scaled else "")
        models[key] = dict(decision=r(pipe.decision_function(X)), coef_fitted=r(clf.coef_.ravel()),
                           intercept_fitted=float(clf.intercept_[0]))

# Ledoit–Wolf on the raw features
from sklearn.covariance import ledoit_wolf  # noqa: E402

lw_cov, lw_shrink = ledoit_wolf(X)

# --- 2. Stratified k-fold without shuffle: test folds
skf = StratifiedKFold(5)
test_fold = np.zeros(n, int)
for f, (_, te) in enumerate(skf.split(X, y)):
    test_fold[te] = f
y_odd = np.r_[np.zeros(13, int), np.ones(8, int)]
rng.shuffle(y_odd)
test_fold_odd = np.zeros(len(y_odd), int)
for f, (_, te) in enumerate(StratifiedKFold(4).split(np.zeros(len(y_odd)), y_odd)):
    test_fold_odd[te] = f

# --- 3. Metrics with ties
y_m = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1])
s_m = np.array([0.2, 0.2, 0.9, -1.0, 0.0, 0.5, 0.2, 3.0, -0.4, 0.0, 0.5])
metrics = dict(y=y_m.tolist(), s=s_m.tolist(), auc=roc_auc_score(y_m, s_m),
               bacc=balanced_accuracy_score(y_m, (s_m > 0).astype(int)), acc=float(np.mean((s_m > 0) == y_m)))

# --- 4. Epochs: 50 trials × 6 channels × 12 times; class effect grows then fades; explicit folds
n_tr, n_ch, n_t = 50, 6, 12
ye = np.r_[np.zeros(26, int), np.ones(24, int)]
rng.shuffle(ye)
pat = rng.standard_normal(n_ch)
mix_e = rng.standard_normal((n_ch, n_ch)) * 0.6 + np.eye(n_ch)
ep = np.einsum("ij,njt->nit", mix_e, rng.standard_normal((n_tr, n_ch, n_t)))
gain = np.sin(np.linspace(0, np.pi, n_t)) * 1.2
ep += ye[:, None, None] * pat[None, :, None] * gain[None, None, :]
folds = []
for tr, te in StratifiedKFold(5).split(np.zeros(n_tr), ye):
    folds.append((tr, te))
clf = make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
sl = mne.decoding.SlidingEstimator(clf, scoring="roc_auc", verbose="error")
sliding = mne.decoding.cross_val_multiscore(sl, ep, ye, cv=folds, verbose="error")
ge = mne.decoding.GeneralizingEstimator(clf, scoring="roc_auc", verbose="error")
general = mne.decoding.cross_val_multiscore(ge, ep, ye, cv=folds, verbose="error").mean(0)
clf_log = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, tol=1e-12, max_iter=100000))
sl_log = mne.decoding.SlidingEstimator(clf_log, scoring="balanced_accuracy", verbose="error")
sliding_log = mne.decoding.cross_val_multiscore(sl_log, ep, ye, cv=folds, verbose="error").mean(0)

# Haufe pattern at time 6 of an LDA fitted on all trials: A = cov(X) w / (wᵀ cov(X) w), ddof 0
X6 = ep[:, :, 6]
m6 = make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")).fit(X6, ye)
w6 = m6[-1].coef_.ravel() / m6[0].scale_
C6 = np.cov(X6.T, bias=True)
A6 = C6 @ w6 / (w6 @ C6 @ w6)

chance = {f"{nn}_{a}": float(binom.ppf(1 - a, nn, 0.5) / nn) for nn in (20, 40, 100, 160) for a in (0.05, 0.01, 0.001)}

OUT.write_text(json.dumps(dict(
    versions=dict(sklearn=sklearn.__version__, mne=mne.__version__, numpy=np.__version__),
    X=r(X), y=y.tolist(), models=models, lw=dict(cov=r(lw_cov), shrinkage=float(lw_shrink)),
    test_fold=test_fold.tolist(), y_odd=y_odd.tolist(), test_fold_odd=test_fold_odd.tolist(),
    metrics=metrics,
    epochs=dict(data=r(ep.ravel()), n_trials=n_tr, n_chan=n_ch, n_times=n_t, y=ye.tolist(),
                folds=[[tr.tolist(), te.tolist()] for tr, te in folds],
                sliding_by_fold=r(sliding), generalization=r(general.ravel()), sliding_log_bacc=r(sliding_log),
                w6=r(w6), pattern6=r(A6)),
    chance=chance,
), indent=None))
print("wrote", OUT, OUT.stat().st_size, "bytes")
