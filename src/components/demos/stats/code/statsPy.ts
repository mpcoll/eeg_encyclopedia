/**
 * Python code panels for the statistics demos of fork W (multiple-comparisons, fdr-bonferroni,
 * cluster-permutation). ERP CORE differences come from the authors' epochs through the shared
 * loader (erp/code/erpcore.ts); t-maps, point-wise corrections, clusters and cluster masses then
 * match the browser (to the int16 rounding of the demo files). Permutation p-values use MNE's own
 * random sign flips, so they agree with the browser's in distribution, not digit for digit.
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { pyList } from '../../source/code/sourceAnalysisPy';

export const ERPCORE_CHANNELS = ['Fp1', 'F3', 'F7', 'FC3', 'C3', 'C5', 'P3', 'P7', 'PO7', 'PO3', 'O1', 'Oz', 'Pz', 'CPz', 'Fp2', 'Fz', 'F4', 'F8', 'FC4', 'FCz', 'Cz', 'C4', 'C6', 'P4', 'P8', 'PO8', 'PO4', 'O2'];

const PREP = `
import scipy.stats
from statsmodels.stats.multitest import multipletests

CHANNELS = ${pyList(ERPCORE_CHANNELS, 14)}


def group_difference(paradigm, subjects):
    """ERPLAB bin 1 - bin 2 for each participant: array (participants, 28 channels, times) in µV."""
    X = []
    for s in subjects:
        a = erpcore_average(paradigm, s, 1).reorder_channels(CHANNELS)
        b = erpcore_average(paradigm, s, 2).reorder_channels(CHANNELS)
        X.append((a.data - b.data) * 1e6)
    return np.array(X), a.times, a.info
`;

const MULBERRY = `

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
`;

const num = (v: number) => (Math.round(v * 1e6) / 1e6).toString();

/** MCNoise: label-shuffled (sign-flipped) N400 differences, uncorrected and Bonferroni FWER. */
export function mcNoiseCode(o: { subjects: number[]; channels: string[]; win: [number, number]; nExp: number; exp: number }): string {
  return `${erpcoreLoader('N400', o.subjects)}${PREP}${MULBERRY}

X, times, info = group_difference("N400", ${pyList(o.subjects.map(String), 20).replace(/"/g, '')})
n = len(X)
picks = [CHANNELS.index(ch) for ch in ${pyList(o.channels, 14)}]
window = (times >= ${num(o.win[0])} - 1e-6) & (times <= ${num(o.win[1])} + 1e-6)
m = len(picks) * window.sum()
t_crit = scipy.stats.t.ppf(1 - 0.05 / 2, n - 1)
t_bonf = scipy.stats.t.ppf(1 - 0.05 / m / 2, n - 1)
print(f"{m} tests; uncorrected |t| > {t_crit:.2f}, Bonferroni |t| > {t_bonf:.2f}")

# Null experiments: swap the two conditions in a random half of the participants (= flip the sign
# of their difference), with the browser's random numbers, so there is no true effect left.
any_unc = any_bonf = 0
for e in range(${o.nExp}):
    rand = mulberry32(1000 + e)
    signs = np.array([-1.0 if rand() < 0.5 else 1.0 for _ in range(n)])
    t = scipy.stats.ttest_1samp(signs[:, None, None] * X, 0).statistic
    t_max = np.abs(t[picks][:, window]).max()
    any_unc += t_max > t_crit
    any_bonf += t_max > t_bonf
    if e == ${o.exp - 1}:
        p = 2 * scipy.stats.t.sf(np.abs(t[picks][:, window]), n - 1)
        print(f"experiment {e + 1}: {(p < 0.05).sum()} of {m} tests with p < .05 (expected by chance: {0.05 * m:.1f})")
print(f"experiments with >= 1 'significant' test: uncorrected {any_unc / ${o.nExp}:.0%}, "
      f"Bonferroni {any_bonf / ${o.nExp}:.0%}; if the tests were independent: {1 - 0.95 ** m:.0%}")
`;
}

/** FBMethods: point-wise corrections and maxT on real ERP CORE differences. */
export function fbMethodsCode(o: { paradigm: 'N400' | 'P3'; subjects: number[]; alpha: number; nPerm: number }): string {
  return `${erpcoreLoader(o.paradigm, o.subjects)}${PREP}

X, times, info = group_difference("${o.paradigm}", ${pyList(o.subjects.map(String), 20).replace(/"/g, '')})
n = len(X)
res = scipy.stats.ttest_1samp(X, 0)  # one t-test per channel and time point
t, p = res.statistic, res.pvalue
alpha = ${o.alpha}


def summary(name, reject):
    pre = (reject & (times < 0)).sum()
    post = np.flatnonzero(reject.any(axis=0) & (times >= 0))
    first = f"{times[post[0]] * 1000:.0f} ms" if len(post) else "none"
    print(f"{name:12s} {reject.sum():5d} significant, {pre:4d} before 0 ms, first after 0 ms: {first}")


summary("uncorrected", p < alpha)
for method in ["bonferroni", "holm", "fdr_bh", "fdr_by"]:
    reject = multipletests(p.ravel(), alpha=alpha, method=method)[0].reshape(p.shape)
    summary(method, reject)

# maxT: the distribution of the largest |t| over all channels and time points under sign flips.
# MNE draws its own random flips, so the count can differ from the browser's by a few points.
t_obs, p_maxt, H0 = mne.stats.permutation_t_test(X.reshape(n, -1), n_permutations=${o.nPerm}, rng=1)
summary("maxT", p_maxt.reshape(p.shape) <= alpha)
print(f"maxT critical |t| = {np.percentile(H0, 100 * (1 - alpha)):.2f}, "
      f"Bonferroni critical |t| = {scipy.stats.t.ppf(1 - alpha / p.size / 2, n - 1):.2f}")
`;
}

/** CPSteps: spatio-temporal cluster permutation test on real ERP CORE differences. */
export function cpStepsCode(o: { paradigm: 'N400' | 'P3'; subjects: number[]; pThresh: number; nPerm: number }): string {
  return `${erpcoreLoader(o.paradigm, o.subjects)}${PREP}

X, times, info = group_difference("${o.paradigm}", ${pyList(o.subjects.map(String), 20).replace(/"/g, '')})
n = len(X)
adjacency, names = mne.channels.find_ch_adjacency(info, "eeg")  # Delaunay neighbours, 69 pairs
threshold = scipy.stats.t.ppf(1 - ${o.pThresh} / 2, n - 1)  # cluster-forming threshold, two-sided p < ${o.pThresh}
t_obs, clusters, cluster_p, H0 = mne.stats.spatio_temporal_cluster_1samp_test(
    X.transpose(0, 2, 1),  # (participants, times, channels)
    threshold=threshold, adjacency=adjacency, n_permutations=${o.nPerm}, tail=0, rng=1, out_type="indices")
print(f"|t| > {threshold:.2f} to form clusters; {len(clusters)} clusters")
order = np.argsort([-abs(t_obs[c].sum()) for c in clusters])
for k in order[:5]:
    ti, ci = clusters[k]
    print(f"cluster: {len(ti):4d} points, mass {t_obs[ti, ci].sum():8.1f}, p = {cluster_p[k]:.3f}, "
          f"{times[ti.min()] * 1000:.0f} to {times[ti.max()] * 1000:.0f} ms, {len(set(ci))} channels")
print(f"95th percentile of the largest |mass| under sign flips: {np.percentile(np.abs(H0), 95):.1f}")
`;
}

/** CPExtent: simulated effect of known extent, where do significant clusters start and end? */
export function cpExtentCode(o: { amp: number; nSubj: number; smooth: number; pThresh: number; nExp: number; nPerm: number }): string {
  return `import mne
import numpy as np
import scipy.stats
from scipy.ndimage import gaussian_filter1d

rng = np.random.default_rng(1)
times = np.arange(0, 0.8 + 1e-9, 0.005)  # 0-800 ms, 5 ms steps
effect = np.where((times > 0.3) & (times < 0.5), np.sin(np.pi * (times - 0.3) / 0.2) ** 2, 0) * ${o.amp}  # µV
n, sigma = ${o.nSubj}, ${o.smooth / 5}  # participants; noise smoothness in samples (${o.smooth} ms)
threshold = scipy.stats.t.ppf(1 - ${o.pThresh} / 2, n - 1)

onsets, offsets = [], []
for e in range(${o.nExp}):
    noise = rng.standard_normal((n, len(times)))
    if sigma > 0:
        noise = gaussian_filter1d(noise, sigma, axis=1, mode="reflect")
    noise *= 2.0 / noise.std(axis=1, keepdims=True)  # 2 µV SD per participant
    X = effect + noise
    t, clusters, p, H0 = mne.stats.permutation_cluster_1samp_test(
        X, threshold=threshold, n_permutations=${o.nPerm}, tail=0, rng=e, out_type="indices", verbose=False)
    sig = [c[0] for c, pc in zip(clusters, p) if pc < 0.05]
    if sig:
        idx = np.concatenate(sig)
        onsets.append(times[idx.min()])
        offsets.append(times[idx.max()])

onsets, offsets = np.array(onsets) * 1000, np.array(offsets) * 1000
print(f"significant cluster in {len(onsets)} of ${o.nExp} experiments (true effect: 300-500 ms)")
if len(onsets):
    print(f"onset: median {np.median(onsets):.0f} ms, range {onsets.min():.0f}-{onsets.max():.0f}; "
          f"before 300 ms in {np.mean(onsets <= 300):.0%}")
    print(f"offset: median {np.median(offsets):.0f} ms, range {offsets.min():.0f}-{offsets.max():.0f}; "
          f"after 500 ms in {np.mean(offsets >= 500):.0%}")
`;
}

/** FBStepUp: a toy family of z-tests, the corrections as lines on the sorted p-values, and their error rates. */
export function fbStepUpCode(o: { m: number; k: number; delta: number; alpha: number }): string {
  return `import mne
import numpy as np
import scipy.stats
from statsmodels.stats.multitest import multipletests

m, k, delta, alpha = ${o.m}, ${o.k}, ${o.delta.toFixed(1)}, ${o.alpha}  # tests, tests with a true effect, effect size (z), level
is_true = np.arange(m) < k
rng = np.random.default_rng(1)  # NumPy's generator: the experiments differ from the browser's


def experiment():
    z = rng.standard_normal(m) + delta * is_true
    return 2 * scipy.stats.norm.sf(np.abs(z))  # two-sided p-values


# One experiment: the sorted p-values against the line of each procedure
p = experiment()
ranks = np.arange(1, m + 1)
lines = {
    "bonferroni": np.full(m, alpha / m),
    "holm": alpha / (m - ranks + 1),  # step-down: stop at the first p above the line
    "fdr_bh": ranks * alpha / m,  # step-up: declare up to the last p under the line
    "fdr_by": ranks * alpha / (m * np.sum(1 / ranks)),
}
under = np.sort(p) <= lines["fdr_bh"]
print("BH declares the", ranks[under].max() if under.any() else 0, "smallest p-values")
for method in lines:
    reject = multipletests(p, alpha=alpha, method=method)[0]
    print(f"{method:10s} declared {reject.sum():3d}, false {np.sum(reject & ~is_true):3d}")
# The same in MNE-Python: method="indep" is BH, "negcorr" is BY
reject_bh, p_bh = mne.stats.fdr_correction(p, alpha=alpha, method="indep")
reject_bonf, p_bonf = mne.stats.bonferroni_correction(p, alpha=alpha)

# Many experiments: familywise error rate, false discovery rate and power
n_exp = 1000
for method in lines:
    fwer = fdr = power = 0.0
    for _ in range(n_exp):
        reject = multipletests(experiment(), alpha=alpha, method=method)[0]
        R, V = reject.sum(), np.sum(reject & ~is_true)
        fwer += V > 0
        fdr += V / R if R else 0.0
        power += (R - V) / k if k else 0.0
    print(f"{method:10s} FWER {fwer / n_exp:.3f}  FDR {fdr / n_exp:.3f}  power {power / n_exp:.3f}")
`;
}
