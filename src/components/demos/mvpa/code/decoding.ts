/**
 * MNE-Python code panels for the decoding and temporal-generalization pages. The preparation is
 * the one of data/scripts/make_decoding_data.py; folds, pseudo-trials and label shuffles use the
 * browser's seeded generator, ported, so the numbers match the demos.
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { N170_CHANNELS, pyList } from '../../source/code/sourceAnalysisPy';

export type ClfKey = 'lda' | 'lda0' | 'logreg';
export type CvKey = '5' | '10' | '2' | 'none';
export type ScoringKey = 'roc_auc' | 'accuracy';

export const CLF_PY: Record<ClfKey, string> = {
  lda: 'make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))',
  lda0: 'make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=None))',
  logreg: 'make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0))',
};
/** A comment for the end of the line that builds the classifier (not inside an expression). */
const clfNote = (k: ClfKey) => (k === 'logreg' ? '  # alpha = 1/C (scikit-learn >= 1.10)' : '');

const IMPORTS = `
import scipy.stats
from mne.decoding import GeneralizingEstimator, SlidingEstimator, cross_val_multiscore
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
`;

const PREP = `
CHANNELS = ${pyList(N170_CHANNELS)}
CROP = {"N170": (-0.1, 0.6), "P3": (-0.1, 0.8)}  # s


def decoding_data(paradigm, subject):
    """Non-flagged trials of the two classes (ERPLAB bin 1 = class 1: faces or rare; bin 2 = class 0:
    cars or frequent), 28 channels, baseline -200..0 ms, resampled to 50 Hz, cropped. X in uV."""
    epochs, bins, flagged = load_erpcore(paradigm, subject)
    in1 = np.array([1 in b for b in bins])
    in0 = np.array([2 in b for b in bins])
    keep = (in1 | in0) & ~flagged
    ep = epochs[np.flatnonzero(keep)].pick(CHANNELS)
    ep.apply_baseline((-0.2, 0.0))
    ep.resample(50, method="polyphase")
    ep.crop(*CROP[paradigm])
    return ep.get_data() * 1e6, in1[keep].astype(int), ep.times
`;

const RNG = `

def mulberry32(seed):
    """The browser's random generator (src/lib/dsp/random.ts), floats in [0, 1)."""
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def shuffle(a, rand):
    """Fisher-Yates from the end, as the browser."""
    for i in range(len(a) - 1, 0, -1):
        j = int(rand() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def stratified_folds(y, k, seed):
    """StratifiedKFold(k, shuffle=True) with scikit-learn's fold sizes, but each class's fold labels
    shuffled by the browser's generator, so the folds are the demo's. Returns (train, test) pairs."""
    ys = np.sort(y)
    alloc = [np.bincount(ys[i::k], minlength=2) for i in range(k)]
    rand = mulberry32(seed)
    test_fold = np.empty(len(y), int)
    for c in (0, 1):
        labels = shuffle([f for f in range(k) for _ in range(alloc[f][c])], rand)
        test_fold[y == c] = labels
    return [(np.flatnonzero(test_fold != f), np.flatnonzero(test_fold == f)) for f in range(k)]
`;

const PSEUDO = `

def pseudo_trials(X, y, size, seed):
    """Average random groups of \`size\` same-class trials (leftovers dropped), as the browser."""
    rand = mulberry32(seed)
    Xp, yp = [], []
    for c in (0, 1):
        idx = shuffle(list(np.flatnonzero(y == c)), rand)
        for g in range(0, len(idx) - size + 1, size):
            Xp.append(X[idx[g:g + size]].mean(axis=0))
            yp.append(c)
    return np.array(Xp), np.array(yp)


def sliding_pseudo(X, y, clf, folds, size, scoring, seed):
    """Pseudo-trials formed inside each fold: training and test trials are averaged separately."""
    scores = []
    for f, (train, test) in enumerate(folds):
        Xtr, ytr = pseudo_trials(X[train], y[train], size, seed + f)
        Xte, yte = pseudo_trials(X[test], y[test], size, seed + 100 + f)
        sl = SlidingEstimator(clf, scoring=scoring).fit(Xtr, ytr)
        scores.append(sl.score(Xte, yte))
    return np.mean(scores, axis=0)
`;

/** Live single-participant demo on the decoding page. */
export function liveCode(o: { subject: number; clf: ClfKey; cv: CvKey; scoring: ScoringKey; pseudo: number; nPerm: number }): string {
  const scoring = o.scoring === 'roc_auc' ? '"roc_auc"' : '"accuracy"';
  const folds =
    o.cv === 'none'
      ? 'folds = [(np.arange(len(y)), np.arange(len(y)))]  # NO cross-validation: tested on the training trials'
      : `folds = stratified_folds(y, ${o.cv}, seed=SUBJECT)`;
  const run =
    o.pseudo > 1
      ? `def run(y):\n    return sliding_pseudo(X, y, CLF, folds, ${o.pseudo}, ${scoring}, seed=SUBJECT)`
      : `def run(y):\n    sl = SlidingEstimator(CLF, scoring=${scoring})\n    return cross_val_multiscore(sl, X, y, cv=folds).mean(axis=0)`;
  return `${erpcoreLoader('N170', [o.subject])}${IMPORTS}${PREP}${RNG}${o.pseudo > 1 ? PSEUDO : ''}

SUBJECT = ${o.subject}
X, y, times = decoding_data("N170", SUBJECT)  # trials x 28 channels x 36 samples; y: 1 = faces, 0 = cars
CLF = ${CLF_PY[o.clf]}${clfNote(o.clf)}
${folds}


${run}


score = run(y)
print(f"{len(y)} trials; peak {score.max():.3f} at {times[score.argmax()] * 1000:.0f} ms")
${
  o.nPerm > 0
    ? `
# Permutation null: the same analysis with shuffled labels (the browser's shuffles; folds kept)
null = np.array([run(np.array(shuffle(list(y), mulberry32(1000 + p)))) for p in range(${o.nPerm})])
lo = np.percentile(null, 2.5, axis=0, method="lower")  # pointwise 95% band (the browser's order statistics)
hi = np.percentile(null, 97.5, axis=0, method="higher")
max_thresh = np.percentile(null.max(axis=1), 95, method="higher")  # 95th percentile of each shuffle's maximum
print(f"maximum-statistic threshold {max_thresh:.3f}")`
    : ''
}${
    o.scoring === 'accuracy'
      ? `

# Combrisson & Jerbi (2015): accuracy that pure guessing exceeds with p = .05 on n trials
from scipy.stats import binom
print("binomial p < .05 threshold", binom.ppf(0.95, len(y), 0.5) / len(y))`
      : ''
  }
`;
}

/** Group demo: every participant, then a cluster test of AUC − 0.5 across participants. */
export function groupCode(o: { paradigm: 'N170' | 'P3'; subjects: number[]; tail: 0 | 1 }): string {
  return `${erpcoreLoader(o.paradigm, o.subjects)}${IMPORTS}${PREP}${RNG}

# Every participant: the same decoder, 5 seeded folds (seed = participant), ROC AUC at each time
auc = []
for s in FILES_SUBJECTS:
    X, y, times = decoding_data("${o.paradigm}", s)
    sl = SlidingEstimator(${CLF_PY.lda}, scoring="roc_auc")
    auc.append(cross_val_multiscore(sl, X, y, cv=stratified_folds(y, 5, seed=s)).mean(axis=0))
auc = np.array(auc)  # participants x times

# Second level: cluster-based permutation test of AUC - 0.5 (sign flips), clusters along time.
# One-sided: true AUC cannot be below chance. The browser draws different random sign flips, so
# the cluster p-values can differ in the second decimal; the clusters themselves are the same.
t_thresh = scipy.stats.t.ppf(${o.tail === 1 ? '0.95' : '0.975'}, len(auc) - 1)  # cluster-forming threshold
t_obs, clusters, p_clusters, _ = mne.stats.permutation_cluster_1samp_test(
    auc - 0.5, threshold=t_thresh, n_permutations=1000, tail=${o.tail}, seed=0)
print(f"group peak {auc.mean(axis=0).max():.3f} at {times[auc.mean(axis=0).argmax()] * 1000:.0f} ms")
for c, p in zip(clusters, p_clusters):
    if p < 0.05:
        print(f"cluster {times[c[0]][0] * 1000:.0f} to {times[c[0]][-1] * 1000:.0f} ms, p = {p:.3f}")
`.replace('FILES_SUBJECTS', `[${o.subjects.join(', ')}]`);
}

/** Weights vs patterns vs ERP difference at one time point for one participant. */
export function patternsCode(o: { subject: number; timeMs: number; clf: ClfKey }): string {
  return `${erpcoreLoader('N170', [o.subject])}${IMPORTS}${PREP}
X, y, times = decoding_data("N170", ${o.subject})
t = np.argmin(np.abs(times - ${o.timeMs / 1000}))
Xt = X[:, :, t]  # trials x channels at ${Math.round(o.timeMs)} ms

# A decoder fitted on all trials (no test here: we only look at what it uses)
clf = ${CLF_PY[o.clf]}.fit(Xt, y)${clfNote(o.clf)}
w = clf[-1].coef_.ravel() / clf[0].scale_  # weights on the uV data
pattern = np.cov(Xt.T, bias=True) @ w / (w @ np.cov(Xt.T, bias=True) @ w)  # Haufe et al. (2014), uV
erp_diff = Xt[y == 1].mean(axis=0) - Xt[y == 0].mean(axis=0)  # faces - cars, uV

info = mne.create_info(CHANNELS, 50.0, "eeg").set_montage("colin27_1005")
for name, v in (("weights", w / np.abs(w).max()), ("pattern", pattern), ("faces - cars", erp_diff)):
    mne.viz.plot_topomap(v, info, show=False)
    print(name, np.round(v[[CHANNELS.index("PO8"), CHANNELS.index("Fz")]], 3))
`;
}

/** Group temporal generalization (real data). */
export function tgRealCode(o: { paradigm: 'N170' | 'P3'; subjects: number[] }): string {
  return `${erpcoreLoader(o.paradigm, o.subjects)}${IMPORTS}${PREP}${RNG}

gen = []
for s in [${o.subjects.join(', ')}]:
    X, y, times = decoding_data("${o.paradigm}", s)
    ge = GeneralizingEstimator(${CLF_PY.lda}, scoring="roc_auc")
    gen.append(cross_val_multiscore(ge, X, y, cv=stratified_folds(y, 5, seed=s)).mean(axis=0))
gen = np.array(gen)  # participants x training time x testing time

# Cluster test over the whole matrix: neighbours share an edge in training or testing time
from mne.stats import combine_adjacency, permutation_cluster_1samp_test
adjacency = combine_adjacency(len(times), len(times))
t_thresh = scipy.stats.t.ppf(0.975, len(gen) - 1)
t_obs, clusters, p, _ = permutation_cluster_1samp_test(
    gen - 0.5, threshold=t_thresh, adjacency=adjacency, n_permutations=500, tail=0, seed=0)
mask = np.zeros(gen.shape[1:], bool)
for c, pc in zip(clusters, p):
    if pc < 0.05:
        mask[c] = True

mean = gen.mean(axis=0)
i, j = np.argmin(np.abs(times - 0.16)), np.argmin(np.abs(times - 0.4))
print(f"train 160 ms -> test 160 ms: {mean[i, i]:.3f}; train 160 -> test 400: {mean[i, j]:.3f}")
`;
}

/** Simulated archetypes (same generator as src/lib/dsp/decodingSim.ts). */
export function tgSimCode(o: { scenario: string; snr: number; jitterMs: number; seed: number }): string {
  return `import math

import numpy as np
from mne.decoding import GeneralizingEstimator, cross_val_multiscore
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
${RNG}

def gaussian(rand):
    """Box-Muller normal samples, as the browser draws them."""
    spare = []

    def draw():
        if spare:
            return spare.pop()
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = math.sqrt(-2 * math.log(u))
        spare.append(r * math.sin(2 * math.pi * v))
        return r * math.cos(2 * math.pi * v)

    return draw


def win(t, a, b, edge=30):
    """1 between a and b (ms), raised-cosine edges."""
    if t <= a - edge or t >= b + edge:
        return 0.0
    if t < a:
        return 0.5 - 0.5 * math.cos(math.pi * (t - a + edge) / edge)
    if t > b:
        return 0.5 + 0.5 * math.cos(math.pi * (t - b) / edge)
    return 1.0


def courses(scenario, t):
    if scenario == "sustained":
        return [win(t, 150, 550)]
    if scenario == "chain":
        return [win(t, 160 + 66 * k, 210 + 66 * k, 16) for k in range(6)]
    if scenario == "reversal":
        return [win(t, 120, 260) - win(t, 340, 480)]
    if scenario == "reactivation":
        return [win(t, 120, 200) + win(t, 420, 500), win(t, 260, 340)]
    return [0.0 if t <= 100 else ((t - 100) / 500 if t < 600 else (1.0 if t < 640 else 0.0))]  # ramp


def simulate(scenario, n_per=60, n_chan=16, n_times=40, snr=0.5, jitter_ms=0.0, seed=1):
    g = gaussian(mulberry32(seed))
    times = -100 + 20 * np.arange(n_times)  # ms, 50 Hz
    patterns = []  # random unit vectors, zero mean over channels, orthogonalized
    for _ in range(len(courses(scenario, 0))):
        v = np.array([g() for _ in range(n_chan)])
        v -= v.mean()
        for q in patterns:
            v -= (v @ q) * q
        patterns.append(v / np.linalg.norm(v))
    X = np.zeros((2 * n_per, n_chan, n_times))
    y = np.repeat([0, 1], n_per)
    for i in range(2 * n_per):
        sign = 0.5 if y[i] else -0.5
        shift = g() * jitter_ms if jitter_ms > 0 else 0.0
        for ti, t in enumerate(times):
            c = courses(scenario, t - shift)
            common = g() * math.sqrt(0.6)  # noise shared by all channels
            for ch in range(n_chan):
                v = common + g() * math.sqrt(0.4)
                v += sum(sign * snr * c[k] * patterns[k][ch] * math.sqrt(n_chan) for k in range(len(c)))
                X[i, ch, ti] = v
    return X, y, times


X, y, times = simulate("${o.scenario}", snr=${o.snr}, jitter_ms=${o.jitterMs}, seed=${o.seed})
ge = GeneralizingEstimator(make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                           scoring="roc_auc")
gen = cross_val_multiscore(ge, X, y, cv=stratified_folds(y, 5, seed=1)).mean(axis=0)  # train x test
i, j = list(times).index(200), list(times).index(400)
print(f"diagonal at 200 ms: {gen[i, i]:.3f}; train 200 -> test 400 ms: {gen[i, j]:.3f}")
`;
}
