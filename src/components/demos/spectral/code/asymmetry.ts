/**
 * MNE-Python code for the frontal asymmetry demos, built from each demo's current controls.
 * Real-data code reproduces the demo from the PhysioNet files; simulated demos get the same
 * analysis applied to the reader's own recordings.
 */

export type Pair = 'F4F3' | 'F8F7';
export type Ref = 'average' | 'Cz';
export type BandMode = 'fixed' | 'iaf';
export type Cond = 'open' | 'closed';

const num = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
const pairChans = (p: Pair) => (p === 'F4F3' ? ['F4', 'F3'] : ['F8', 'F7']);

const EEGBCI = `# PhysioNet EEG Motor Movement/Imagery Dataset (https://physionet.org/content/eegmmidb/1.0.0/):
# run 1 = eyes open, run 2 = eyes closed, one minute each, participants 1-20, prepared as in
# data/scripts/make_eegbci_rest_data.py (average reference over 64 electrodes, 0.5 Hz high-pass)`;

/** ASRealData: asymmetry scores of 20 participants with the demo's settings. */
export function asymmetryRealCode(p: { pair: Pair; ref: Ref; band: BandMode; seg: number; cond: Cond }): string {
  const [right, left] = pairChans(p.pair);
  const refLine = p.ref === 'Cz' ? `raw.set_eeg_reference(["Cz"], verbose="error")  # re-reference to the vertex` : `# (average reference, as loaded)`;
  const bandCode =
    p.band === 'fixed'
      ? `    band = (8.0, 13.0)  # fixed alpha band, 8 to < 13 Hz (COBIDAS MEEG)`
      : `    # Individual alpha band: peak of the eyes-closed posterior spectrum (4 s segments), ± 2 Hz
    iaf = individual_alpha_frequency(load(subject, 2))
    band = (iaf - 2.0, iaf + 2.0)`;
  return `import numpy as np
import mne
from mne.datasets import eegbci

${EEGBCI}
right, left = "${right}", "${left}"
seg = ${num(p.seg)}  # Welch segment length (s): Hamming window, 50% overlap


def load(subject, run):
    (fname,) = eegbci.load_data(subject, [run], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)
    raw.set_eeg_reference("average", verbose="error")
    raw.filter(0.5, None, verbose="error")
    return raw.crop(0, 60, include_tmax=False)


def psd(raw, picks, seg_s):
    n = int(seg_s * raw.info["sfreq"])
    spec = raw.compute_psd(method="welch", picks=picks, fmin=1.0, fmax=30.0,
                           n_fft=n, n_per_seg=n, n_overlap=n // 2, verbose="error")
    return spec.get_data(return_freqs=True)  # (psd in V²/Hz, freqs)
${p.band === 'iaf' ? `

def individual_alpha_frequency(raw):
    p, f = psd(raw, ["O1", "O2", "Pz"], 4.0)
    sel = (f >= 7) & (f <= 14)
    return f[sel][np.argmax(p.mean(axis=0)[sel])]
` : ''}

def score(raw, band, tmin=0.0, tmax=None):
    raw = raw.copy().crop(tmin, tmax, include_tmax=tmax is None)  # 30 s halves: 4800 samples each
    ${refLine}
    p, f = psd(raw, [right, left], seg)
    sel = (f >= band[0]) & (f < band[1])  # lower edge included, upper excluded
    alpha = p[:, sel].mean(axis=1)
    return np.log(alpha[0]) - np.log(alpha[1])  # ln(right) - ln(left): > 0 means more right alpha


scores = {"open": [], "closed": [], "first": [], "second": []}
for subject in range(1, 21):
${bandCode}
    for cond, run in {"open": 1, "closed": 2}.items():
        scores[cond].append(score(load(subject, run), band))
    raw = load(subject, ${p.cond === 'open' ? 1 : 2})  # eyes ${p.cond}: the two halves of the recording
    scores["first"].append(score(raw, band, 0.0, 30.0))
    scores["second"].append(score(raw, band, 30.0, None))

r_states = np.corrcoef(scores["open"], scores["closed"])[0, 1]
r_half = np.corrcoef(scores["first"], scores["second"])[0, 1]
print(f"r(eyes open, eyes closed) = {r_states:.2f}")
print(f"split-half r = {r_half:.2f}, Spearman-Brown reliability = {2 * r_half / (1 + r_half):.2f}")
`;
}

/** ASReferenceDemo: compare references (and check one channel) on your own resting recording. */
export function asymmetryReferenceCode(p: { useCz: boolean }): string {
  return `import numpy as np
import mne

# raw: your resting-state recording (mne.io.Raw) with a standard montage set,
# e.g. raw.set_montage("colin27_1020"); bad channels marked in raw.info["bads"]
right, left = "F4", "F3"


def asymmetry(inst, band=(8.0, 13.0), seg=2.0):
    n = int(seg * inst.info["sfreq"])
    spec = inst.compute_psd(method="welch", picks=[right, left], fmin=1.0, fmax=30.0,
                            n_fft=n, n_per_seg=n, n_overlap=n // 2, verbose="error")
    p, f = spec.get_data(return_freqs=True)
    alpha = p[:, (f >= band[0]) & (f < band[1])].mean(axis=1)  # 8 to < 13 Hz (COBIDAS MEEG)
    return np.log(alpha[0]) - np.log(alpha[1])


versions = {
    "average": raw.copy().set_eeg_reference("average", verbose="error"),${p.useCz ? `
    "Cz": raw.copy().set_eeg_reference(["Cz"], verbose="error"),` : ''}
    # Linked mastoids, if your montage has them (names vary: M1/M2, TP9/TP10, A1/A2):
    # "mastoids": raw.copy().set_eeg_reference(["TP9", "TP10"], verbose="error"),
    # Current source density (surface Laplacian): reference-free, needs electrode positions
    "CSD": mne.preprocessing.compute_current_source_density(
        raw.copy().set_eeg_reference("average", verbose="error")),
}
for name, inst in versions.items():
    print(f"{name:8s} ln(F4) - ln(F3) = {asymmetry(inst):+.3f}")

# A noisy electrode inflates its power at every frequency, alpha included: look at both spectra
spec = raw.compute_psd(method="welch", picks=[right, left], fmin=1.0, fmax=45.0, verbose="error")
spec.plot(dB=True, amplitude=False)
`;
}

/** ASClassicGroups: a group comparison of asymmetry scores, its effect size and power. */
export function asymmetryGroupsCode(p: { n: number; d: number; rel: number }): string {
  return `import numpy as np
from scipy import stats

d_true, reliability, n = ${num(p.d)}, ${num(p.rel)}, ${p.n}  # true difference (SD units), reliability, n per group

# Example data: one simulated study, as in the demo (observed = sqrt(rel) * true score + sqrt(1 - rel) * error)
rng = np.random.default_rng(1)
k, e = np.sqrt(reliability), np.sqrt(1 - reliability)
scores_a = k * (d_true + rng.standard_normal(n)) + e * rng.standard_normal(n)  # controls
scores_b = k * rng.standard_normal(n) + e * rng.standard_normal(n)  # depressed

# With real data, scores_a and scores_b hold one asymmetry score per participant, ln(F4 alpha) - ln(F3 alpha)
t, p = stats.ttest_ind(scores_a, scores_b)
pooled_sd = np.sqrt((np.var(scores_a, ddof=1) + np.var(scores_b, ddof=1)) / 2)
d = (np.mean(scores_a) - np.mean(scores_b)) / pooled_sd
print(f"t = {t:.2f}, p = {p:.3f}, Cohen's d = {d:.2f}")

# Planning: the true difference d_true is attenuated by the reliability of the score
d_obs = d_true * np.sqrt(reliability)
df = 2 * n - 2
nc = d_obs * np.sqrt(n / 2)  # noncentrality of the two-sample t statistic
t_crit = stats.t.ppf(0.975, df)
power = 1 - stats.nct.cdf(t_crit, df, nc) + stats.nct.cdf(-t_crit, df, nc)
print(f"expected d = {d_obs:.2f}, power = {power:.2f} at alpha = 0.05 (two-sided)")
`;
}
