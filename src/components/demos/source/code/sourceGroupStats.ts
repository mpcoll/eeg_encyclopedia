/** MNE-Python code for the demos of the "Group analysis in source space" page. */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { fsaverageForward, N170_CHANNELS, N170_PREP_PY, N170_SUBJECTS, RNG_PY } from './sourceAnalysisPy';

const ICO3_PY = `
# The 1284 ico-3 sources (every ico-3 vertex is also an ico-4 vertex) and their adjacency
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
ico3 = np.concatenate([np.flatnonzero(np.isin(src[h]["vertno"], src3[h]["vertno"])) + h * n_lh for h in (0, 1)])
adjacency = mne.spatial_src_adjacency(src3)
`;

const CLUSTER_PRINT_PY = `
def report(X, p_form, n_permutations, seed=1):
    """Two-sided one-sample cluster permutation test over the ico-3 sources."""
    thr = scipy.stats.t.ppf(1 - p_form / 2, len(X) - 1)
    t, clusters, pvals, H0 = mne.stats.permutation_cluster_1samp_test(
        X, threshold=thr, adjacency=adjacency, n_permutations=n_permutations, tail=0, seed=seed, out_type="indices")
    sig = [(c[0], p) for c, p in zip(clusters, pvals) if p < 0.05]
    print(f"cluster-forming |t| > {thr:.2f}: {len(clusters)} clusters, {len(sig)} significant; largest |t| {np.abs(t).max():.2f}")
    return t, sig
`;

export function groupRealCode(measure: 'signed' | 'magnitude', p: string): string {
  const mapLine =
    measure === 'signed'
      ? `def effect(s):
    """Window mean of faces - cars, then dSPM: one signed value per source."""
    d = (data[s, "faces"] - data[s, "cars"])[:, win].mean(axis=1, keepdims=True)
    return mne.minimum_norm.apply_inverse(evoked_of(d), inv, lambda2=1 / 9, method="dSPM").data[ico3, 0]`
      : `def effect(s):
    """|faces| - |cars|: magnitudes of the dSPM time courses, averaged over the window."""
    m = {c: np.abs(mne.minimum_norm.apply_inverse(evoked_of(data[s, c][:, win]), inv, lambda2=1 / 9,
                                                  method="dSPM").data[ico3]).mean(axis=1) for c in ("faces", "cars")}
    return m["faces"] - m["cars"]`;
  return `${erpcoreLoader('N170', N170_SUBJECTS)}
${fsaverageForward(N170_CHANNELS, 256)}
import scipy.stats

SUBJECTS = ${JSON.stringify(N170_SUBJECTS)}
${N170_PREP_PY}${ICO3_PY}${CLUSTER_PRINT_PY}
win = (times >= 0.110) & (times <= 0.150)  # the authors' N170 window


${mapLine}


X = np.array([effect(s) for s in SUBJECTS])  # participants x 1284 sources
t, sig = report(X, p_form=${p}, n_permutations=1000)
names = {}
for lab in labels.values():
    for v in label_indices(lab):
        names[v] = lab.name
for idx, pv in sorted(sig, key=lambda c: -np.abs(t[c[0]]).sum()):
    peak = idx[np.argmax(np.abs(t[idx]))]
    spanned = {names.get(v, "medial wall") for v in ico3[idx]}
    print(f"{'+' if t[peak] > 0 else '-'} {len(idx):4d} sources  p = {pv:.3f}  peak in {names.get(ico3[peak], 'medial wall')}, {len(spanned)} labels")
# p-values come from random sign flips: they differ from the browser's by Monte Carlo error.
`;
}

export function groupSpreadCode(source: { name: string; hemi: 0 | 1 }, nSubjects: number, amp: number, jitterMm: number): string {
  return `${erpcoreLoader('N170', N170_SUBJECTS)}
${fsaverageForward(N170_CHANNELS, 256)}${RNG_PY}
import scipy.stats

SUBJECTS = ${JSON.stringify(N170_SUBJECTS)}
${N170_PREP_PY}${ICO3_PY}${CLUSTER_PRINT_PY}
# The true source: the ico-3 source nearest the label vertex closest to the centroid of ${source.name}-${source.hemi ? 'rh' : 'lh'}
verts = label_indices(labels["${source.name}-${source.hemi ? 'rh' : 'lh'}"])
centre = verts[np.argmin(np.linalg.norm(pos[verts] - pos[verts].mean(axis=0), axis=1))]
true = ico3[np.argmin(np.linalg.norm(pos[ico3] - pos[centre], axis=1))]
hemi = int(true >= n_lh)
candidates = [v for v in ico3 if int(v >= n_lh) == hemi and np.linalg.norm(pos[v] - pos[true]) <= ${(jitterMm / 1000).toFixed(3)} + 1e-9]

# Each participant: the source (displaced by up to ${jitterMm} mm), amplitude ${amp} nA.m +- 30%,
# plus noise with the covariance of the real averages. Same random numbers as the browser.
K = mne.minimum_norm.prepare_inverse_operator(inv, nave=1, lambda2=1 / 9, method="dSPM")
L = np.linalg.cholesky(noise_cov.data * 1e12 + 1e-10 * np.trace(noise_cov.data * 1e12) / len(CHANNELS) * np.eye(len(CHANNELS)))
rand, g = mulberry32(5), gaussian(mulberry32(6))
X = []
for s in range(${nSubjects}):
    v = candidates[int(rand() * len(candidates))] if ${jitterMm} > 0 else true
    a = ${amp} * (1 + 0.3 * g())
    x = L @ np.array([g() for _ in CHANNELS])
    x = x - x.mean() + a * G[:, v]
    stc = mne.minimum_norm.apply_inverse(evoked_of(x[:, None]), K, lambda2=1 / 9, method="dSPM", prepared=True)
    X.append(stc.data[ico3, 0])

t, sig = report(np.array(X), p_form=0.01, n_permutations=500)  # p-values: Monte Carlo error vs the browser
inside = np.concatenate([idx for idx, _ in sig]) if sig else np.array([], int)
d = np.linalg.norm(pos[ico3[inside]] - pos[true], axis=1)
print(f"{len(inside)} sources in significant clusters, farthest {d.max() * 100 if len(d) else 0:.1f} cm from the true source;",
      "true source inside" if np.isin(true, ico3[inside]) else "true source not inside")
`;
}

export function fwerCode(nExp: number): string {
  return `${erpcoreLoader('N170', N170_SUBJECTS)}
${fsaverageForward(N170_CHANNELS, 256)}${RNG_PY}
import scipy.stats

SUBJECTS = ${JSON.stringify(N170_SUBJECTS)}
${N170_PREP_PY}${ICO3_PY}
# ${nExp} experiments of 16 participants with no source at all: noise with the covariance of the
# real averages, dSPM, 1284 sources. How often does each correction find something?
K = mne.minimum_norm.prepare_inverse_operator(inv, nave=1, lambda2=1 / 9, method="dSPM")
L = np.linalg.cholesky(noise_cov.data * 1e12 + 1e-10 * np.trace(noise_cov.data * 1e12) / len(CHANNELS) * np.eye(len(CHANNELS)))
df = 15
t_unc, t_bonf, t_form = (scipy.stats.t.ppf(1 - a / 2, df) for a in (0.05, 0.05 / 1284, 0.01))
hits = dict(uncorrected=0, bonferroni=0, max_t=0, cluster=0)
for e in range(${nExp}):
    g = gaussian(mulberry32(1000 + e + 1))
    X = []
    for s in range(16):
        g()  # the amplitude draw (amplitude 0)
        x = L @ np.array([g() for _ in CHANNELS])
        stc = mne.minimum_norm.apply_inverse(evoked_of((x - x.mean())[:, None]), K, lambda2=1 / 9, method="dSPM", prepared=True)
        X.append(stc.data[ico3, 0])
    X = np.array(X)
    t = mne.stats.ttest_1samp_no_p(X)
    hits["uncorrected"] += np.abs(t).max() > t_unc
    hits["bonferroni"] += np.abs(t).max() > t_bonf
    _, _, H0 = mne.stats.permutation_t_test(X, n_permutations=200, seed=e)  # maximum |t| null
    hits["max_t"] += np.abs(t).max() > np.quantile(H0, 0.95)
    _, _, pv, _ = mne.stats.permutation_cluster_1samp_test(X, threshold=t_form, adjacency=adjacency, n_permutations=200, tail=0, seed=e)
    hits["cluster"] += np.any(pv < 0.05)
for k, v in hits.items():
    print(f"{k:12s} familywise error rate {v / ${nExp}:.0%}")
# Permutations use MNE's random numbers, not the browser's: rates agree within sampling error.
`;
}
