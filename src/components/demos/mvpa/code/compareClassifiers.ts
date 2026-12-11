/**
 * Python (scikit-learn, MNE-Python) code panels for the analysis/compare-classifiers page. The
 * simulations and the subsampling use a port of the browser's seeded generator, so the numbers
 * printed match the demos' readouts.
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { N170_CHANNELS, RNG_PY, pyList } from '../../source/code/sourceAnalysisPy';
import type { FeatKey } from '../CCArena';
import type { LeakKey } from '../CCLeakage';

const FOLDS_PY = `

def shuffle(a, rand):
    """Fisher-Yates from the end, as the browser."""
    for i in range(len(a) - 1, 0, -1):
        j = int(rand() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def stratified_folds(y, k, seed):
    """StratifiedKFold(k, shuffle=True) with scikit-learn's fold sizes, each class's fold labels
    shuffled by the browser's generator. Returns a list of (train, test) index arrays."""
    y = np.asarray(y)
    ys = np.sort(y)
    alloc = [np.bincount(ys[i::k], minlength=2) for i in range(k)]
    rand = mulberry32(seed)
    test_fold = np.empty(len(y), int)
    for c in (0, 1):
        test_fold[y == c] = shuffle([f for f in range(k) for _ in range(alloc[f][c])], rand)
    return [(np.flatnonzero(test_fold != f), np.flatnonzero(test_fold == f)) for f in range(k)]
`;

const CORR_CLF = `

class CorrelationClassifier(ClassifierMixin, BaseEstimator):
    """Nearest class mean by Pearson correlation across features."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == c].mean(0) for c in self.classes_])
        return self

    def decision_function(self, X):
        r = [[np.corrcoef(x, m)[0, 1] for m in self.means_] for x in X]
        return np.array(r) @ np.array([-1.0, 1.0])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
`;

/** CCArena: six classifiers, learning curve for one participant and feature set. */
export function arenaCode(o: { subject: number; feat: FeatKey; scoring: 'accuracy' | 'roc_auc' }): string {
  const ch8 = ['P7', 'P8', 'PO7', 'PO8', 'O1', 'O2', 'P3', 'P4'];
  const ch16 = [...ch8, 'PO3', 'PO4', 'Oz', 'Pz', 'C5', 'C6', 'CPz', 'Cz'];
  const chans = o.feat === '8' ? ch8 : o.feat === '16' ? ch16 : N170_CHANNELS;
  const times = o.feat === '84' ? '[0.14, 0.16, 0.18]' : '[0.16]';
  return `${erpcoreLoader('N170', [o.subject])}${RNG_PY}${FOLDS_PY}
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
${CORR_CLF}
CHANNELS = ${pyList(N170_CHANNELS)}

# Faces (ERPLAB bin 1, y = 1) and cars (bin 2, y = 0), as on the decoding page
epochs, bins, flagged = load_erpcore("N170", ${o.subject})
in1 = np.array([1 in b for b in bins])
keep = (in1 | np.array([2 in b for b in bins])) & ~flagged
ep = epochs[np.flatnonzero(keep)].pick(CHANNELS)
ep.apply_baseline((-0.2, 0.0))
ep.resample(50, method="polyphase")
ep.crop(-0.1, 0.6)
y = in1[keep].astype(int)

# Features: the chosen channels at the samples nearest the chosen times
picks = [ep.ch_names.index(c) for c in ${pyList(chans)}]
t_idx = [int(np.argmin(np.abs(ep.times - t))) for t in ${times}]
X = (ep.get_data() * 1e6)[:, picks][:, :, t_idx].transpose(0, 2, 1).reshape(len(y), -1)

CLASSIFIERS = {
    "Shrinkage LDA": make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
    "LDA (no shrinkage)": make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage=None)),
    "Logistic (L2)": make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, tol=1e-8)),
    "Linear SVM": make_pipeline(StandardScaler(), LinearSVC(C=1.0, tol=1e-8, max_iter=100_000)),
    "Gaussian naive Bayes": GaussianNB(),
    "Correlation": CorrelationClassifier(),
}


def subsample(y, n_per, seed):
    """n_per trials of each class (class 0 first) chosen with the browser's generator."""
    rand = mulberry32(seed)
    idx = []
    for c in (0, 1):
        idx += shuffle(list(np.flatnonzero(y == c)), rand)[:n_per]
    return np.sort(idx)


n_max = min(np.bincount(y))
for n_per in [n for n in [10, 15, 20, 30, 40, 50, 60] if n < n_max] + [n_max]:
    scores = {name: 0.0 for name in CLASSIFIERS}
    for r in range(${6}):
        idx = subsample(y, n_per, 1000 * r + n_per)
        folds = stratified_folds(y[idx], 5, seed=r)
        for name, clf in CLASSIFIERS.items():
            s = cross_val_score(clf, X[idx], y[idx], cv=folds, scoring="${o.scoring}")
            scores[name] += s.mean() / 6
    print(n_per, {k: round(v, 2) for k, v in scores.items()})
`;
}

/** CCSchemes: one simulated experiment, four cross-validation schemes. */
export function schemesCode(n: number): string {
  return `import numpy as np
from scipy.stats import norm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import LeaveOneOut, cross_val_score
${RNG_PY}${FOLDS_PY}
P, DELTA, N = 20, 1.349, ${n}  # features, distance between the class means (Bayes accuracy 75%), trials


def simulate(seed):
    """N/2 trials per class; means -DELTA/2 and +DELTA/2 on the first feature, unit variance."""
    g = gaussian(mulberry32(seed))
    y = (np.arange(N) >= N // 2).astype(int)
    X = np.array([[g() for _ in range(P)] for _ in range(N)])
    X[:, 0] += np.where(y == 1, 0.5, -0.5) * DELTA
    return X, y


def true_accuracy(clf):
    """Exact accuracy of the fitted rule on unlimited new data from the same distributions."""
    w, b = clf.coef_[0], clf.intercept_[0]
    m1 = (0.5 * DELTA * w[0] + b) / np.linalg.norm(w)
    m0 = (-0.5 * DELTA * w[0] + b) / np.linalg.norm(w)
    return 0.5 * (norm.cdf(m1) + norm.cdf(-m0))


e = 0  # the demo runs e = 0..99
X, y = simulate(7000 + e)
lda = LDA(solver="lsqr", shrinkage="auto")
print(f"true accuracy {true_accuracy(lda.fit(X, y)):.3f}")
schemes = {
    "5-fold": stratified_folds(y, 5, seed=e + 1),
    "10-fold": stratified_folds(y, 10, seed=e + 1),
    "leave-one-out": list(LeaveOneOut().split(X)),
    "50 random 80/20 splits": [stratified_folds(y, 5, seed=(e + 1) * 100 + r)[0] for r in range(50)],
}
for name, folds in schemes.items():
    s = cross_val_score(lda, X, y, cv=folds, scoring="accuracy")
    se = s.std(ddof=1) / np.sqrt(len(s)) if name != "leave-one-out" else np.nan
    print(f"{name}: {s.mean():.3f} (standard error across folds {se:.3f})")
`;
}

const LEAK_BODY: Record<LeakKey, string> = {
  select: `X = noise(N, 500, seed)
y = labels(N)
folds = stratified_folds(y, 5, seed=e)


def top_k(X, y, k=10):
    t = np.abs(scipy.stats.ttest_ind(X[y == 1], X[y == 0]).statistic)
    return np.argsort(-t, kind="stable")[:k]


# Leaky: features chosen on all trials, then cross-validated
leaky = cross_val_score(lda, X[:, top_k(X, y)], y, cv=folds).mean()
# Correct: selection is part of the model, refitted in every training fold
selector = SelectKBest(f_classif, k=10)  # same ranking as |t| for two classes
correct = cross_val_score(make_pipeline(selector, lda), X, y, cv=folds).mean()`,
  scale: `g = gaussian(mulberry32(seed + 7))
offsets = np.array([5 * g() for _ in range(20)])
scales = np.array([np.exp(g()) for _ in range(20)])
X = offsets + scales * noise(N, 20, seed)
y = labels(N)
folds = stratified_folds(y, 5, seed=e)
leaky = cross_val_score(lda, StandardScaler().fit_transform(X), y, cv=folds).mean()
correct = cross_val_score(make_pipeline(StandardScaler(), lda), X, y, cv=folds).mean()`,
  blocked: `per = N // 10  # 10 blocks, alternating classes
y = (np.arange(per * 10) // per) % 2
g = gaussian(mulberry32(seed))
drift = np.array([g() for _ in range(20)])
X = []
for _ in range(per * 10):  # slow drift (AR(1), rho = 0.95) plus white noise, drawn as in the browser
    drift = np.array([0.95 * d + np.sqrt(1 - 0.95 ** 2) * g() for d in drift])
    X.append([d + 0.5 * g() for d in drift])
X = np.array(X)
leaky = cross_val_score(lda, X, y, cv=stratified_folds(y, 5, seed=e)).mean()
blocks = np.arange(len(y)) // per // 2  # two neighbouring blocks (one per class) per fold
correct = cross_val_score(lda, X, y, cv=GroupKFold(5), groups=blocks).mean()`,
  peak: `T, C = 40, 10
y = labels(N)
g = gaussian(mulberry32(seed))
data = np.zeros((N, T, C))
for i in range(N):  # noise smoothed over time (AR(1), rho = 0.8)
    prev = np.array([g() for _ in range(C)])
    for t in range(T):
        prev = np.array([0.8 * v + 0.6 * g() for v in prev])
        data[i, t] = prev
folds = stratified_folds(y, 5, seed=e)
scores = [cross_val_score(lda, data[:, t], y, cv=folds).mean() for t in range(T)]
leaky = max(scores)     # the best time point, chosen after seeing the scores
correct = scores[20]    # the time point chosen in advance`,
  tune: `X = noise(N, 40, seed)
y = labels(N)
folds = stratified_folds(y, 5, seed=e)
grid = [0.001, 0.01, 0.1, 0.3, 0.6, 0.9]
cv_score = lambda s, X, y, f: cross_val_score(LDA(solver="lsqr", shrinkage=s), X, y, cv=f).mean()
leaky = max(cv_score(s, X, y, folds) for s in grid)  # best score over the grid, reported as is
correct = []
for train, test in folds:  # nested: the shrinkage is chosen on the training trials only
    inner = stratified_folds(y[train], 4, seed=e + 17)
    best = max(grid, key=lambda s: cv_score(s, X[train], y[train], inner))  # first best on ties
    clf = LDA(solver="lsqr", shrinkage=best).fit(X[train], y[train])
    correct.append(clf.score(X[test], y[test]))
correct = np.mean(correct)`,
  imbalance: `X = noise(N, 20, seed)
y = labels(N, 0.2)  # 80% class 0
folds = stratified_folds(y, 5, seed=e)
d = np.zeros(N)
for train, test in folds:  # pooled cross-validated decision values
    d[test] = lda.fit(X[train], y[train]).decision_function(X[test])
leaky = accuracy_score(y, d > 0)             # rewards always guessing the majority class
correct = balanced_accuracy_score(y, d > 0)  # chance = 0.5 whatever the class proportions
print(f"ROC AUC {roc_auc_score(y, d):.3f}")`,
};

const LEAK_INDEX: LeakKey[] = ['select', 'scale', 'blocked', 'peak', 'tune', 'imbalance'];

/** CCLeakage: experiment 1 of the demo, leaky and correct. */
export function leakageCode(key: LeakKey, n: number): string {
  return `import numpy as np
import scipy.stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
${RNG_PY}${FOLDS_PY}

def noise(n, p, seed):
    """n x p standard normal values, drawn row by row as in the browser."""
    g = gaussian(mulberry32(seed))
    return np.array([[g() for _ in range(p)] for _ in range(n)])


def labels(n, frac1=0.5):
    n1 = round(n * frac1)
    return (np.arange(n) >= n - n1).astype(int)


N = ${n}
e = 0  # experiment number: the demo runs e = 0..99
seed = 50000 + 1000 * ${LEAK_INDEX.indexOf(key)} + e
lda = LDA(solver="lsqr", shrinkage="auto")

${LEAK_BODY[key]}
print(f"leaky {leaky:.3f}, correct {correct:.3f}")
`;
}
