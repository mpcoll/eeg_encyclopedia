/**
 * Python code for the demos of the statistics/compare-corrections page. The arena regenerates the
 * same kind of simulated studies with numpy's generator (not the browser's), so its rates agree with
 * the browser's within Monte Carlo error; the real-data panel reproduces the deterministic
 * corrections exactly and the permutation ones within Monte Carlo error.
 */
import { CC_SCENARIOS, type CcScenario } from '../ccSim';
import { ST_PARADIGMS } from '../tfShared';
import { diffWavesPy } from './tfce';

const SHAPES_PY = `

def hann(t, a, b, ramp=None):
    """Hann taper between a and b (ms), flat between a + ramp and b - ramp if ramp is given."""
    t = np.asarray(t, float)
    w = np.zeros_like(t)
    inside = (t > a) & (t < b)
    if ramp is None:
        w[inside] = 0.5 * (1 - np.cos(2 * np.pi * (t[inside] - a) / (b - a)))
        return w
    w[inside] = 1.0
    up, down = inside & (t < a + ramp), inside & (t > b - ramp)
    w[up] = 0.5 * (1 - np.cos(np.pi * (t[up] - a) / ramp))
    w[down] = 0.5 * (1 - np.cos(np.pi * (b - t[down]) / ramp))
    return w


def effect_shape(scenario, t_ms):
    """Effect size d_z at each time x channel point."""
    shape = np.zeros((len(t_ms), len(CHANNELS)))
    spec = {  # channels with weights, time course, peak d_z
        "brief": ({"PO8": 1, "P8": 0.7, "O2": 0.7, "PO4": 0.7}, hann(t_ms, 130, 210), 1.2),
        "long": (dict.fromkeys(["FCz", "C3", "Cz", "C4", "CPz", "P3", "Pz", "P4", "PO3", "PO4"], 1),
                 hann(t_ms, 100, 500.01, ramp=60), 0.35),
        "focal": ({"Pz": 1}, hann(t_ms, 250, 400), 0.8),
        "wide": (dict.fromkeys(CHANNELS, 1), hann(t_ms, 200, 400), 0.45),
    }
    if scenario in spec:
        chans, w, d = spec[scenario]
        for name, cw in chans.items():
            shape[:, CHANNELS.index(name)] = d * w * cw
    return shape
`;

export function arenaCode(scenario: CcScenario, n: number, amp: number): string {
  const cfg = ST_PARADIGMS[0];
  const text = CC_SCENARIOS.find((s) => s.value === scenario)!.text;
  return `${diffWavesPy(cfg)}
from statsmodels.stats.multitest import multipletests
${SHAPES_PY}
# The arena's grid: 0-500 ms at 64 Hz x 28 channels; noise = random combinations of the real residuals
keep = np.flatnonzero((times >= 0) & (times <= 0.5))[::4]
t_ms = times[keep] * 1e3
X0 = D[:, :, keep].transpose(0, 2, 1)  # participants x times x channels
R = X0 - X0.mean(axis=0)  # residuals: their covariance is the noise covariance
sd = R.std(axis=0, ddof=1)
info = mne.create_info(CHANNELS, 256.0, "eeg")
info.set_montage("colin27_1005")
adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")

SCENARIO, N, AMP, N_EXP, N_PERM = "${scenario}", ${n}, ${amp}, 100, 100  # ${text}
shape = effect_shape(SCENARIO, t_ms) * AMP
truth = shape > 0
onset = np.flatnonzero(truth.any(axis=1))[0] if truth.any() else None
methods = ["none", "bonferroni", "holm", "fdr_bh", "maxT", "clu05", "clu001", "tfce"]
tally = {m: dict(any_false=0, any_true=0, found=0.0, fdp=[], early=0) for m in methods}


def cluster_mask(X, threshold, seed):
    _, clusters, p, _ = mne.stats.spatio_temporal_cluster_1samp_test(
        X, threshold=threshold, adjacency=adjacency, n_permutations=N_PERM, tail=0, seed=seed, out_type="mask")
    if isinstance(threshold, dict):  # TFCE: one p-value per point
        return p.reshape(X.shape[1:]) < 0.05
    mask = np.zeros(X.shape[1:], bool)
    for c, pc in zip(clusters, p):
        if pc < 0.05:
            mask |= c
    return mask


rng = np.random.default_rng(0)
for e in range(N_EXP):
    w = rng.standard_normal((N, len(R))) / np.sqrt(len(R) - 1)
    X = np.einsum("sk,ktc->stc", w, R) + shape * sd  # participants x times x channels
    t, p = stats.ttest_1samp(X, 0, axis=0)
    masks = {"none": p < 0.05}
    for m in ("bonferroni", "holm", "fdr_bh"):
        masks[m] = multipletests(p.ravel(), alpha=0.05, method=m)[0].reshape(p.shape)
    _, p_max, _ = mne.stats.permutation_t_test(X.reshape(N, -1), n_permutations=N_PERM, tail=0, seed=e)
    masks["maxT"] = p_max.reshape(p.shape) < 0.05
    masks["clu05"] = cluster_mask(X, stats.t.ppf(1 - 0.05 / 2, N - 1), e)
    masks["clu001"] = cluster_mask(X, stats.t.ppf(1 - 0.001 / 2, N - 1), e)
    masks["tfce"] = cluster_mask(X, dict(start=0, step=0.2), e)
    for m, mask in masks.items():
        tp, fp = (mask & truth).sum(), (mask & ~truth).sum()
        tally[m]["any_false"] += fp > 0
        tally[m]["any_true"] += tp > 0
        tally[m]["found"] += tp / truth.sum() if truth.any() else 0
        if tp + fp:
            tally[m]["fdp"].append(fp / (tp + fp))
            tally[m]["early"] += onset is not None and np.flatnonzero(mask.any(axis=1))[0] < onset

print(f"{'correction':12s} anything false  detected  found  false share  too early")
for m, x in tally.items():
    nd = max(len(x["fdp"]), 1)
    print(f"{m:12s} {x['any_false'] / N_EXP:13.0%} {x['any_true'] / N_EXP:9.0%} {x['found'] / N_EXP:6.0%}"
          f" {np.mean(x['fdp']) if x['fdp'] else np.nan:11.0%} {x['early'] / nd:9.0%}")
# Rates agree with the browser's within Monte Carlo error (different random numbers), not exactly.
`;
}

export function realCode(paradigm: (typeof ST_PARADIGMS)[number]['value']): string {
  const cfg = ST_PARADIGMS.find((p) => p.value === paradigm)!;
  return `${diffWavesPy(cfg)}
from statsmodels.stats.multitest import multipletests

keep = np.flatnonzero((times >= 0) & (times <= 0.6))[::2]  # 0-600 ms at 128 Hz
X = D[:, :, keep].transpose(0, 2, 1)  # participants x times x channels
info = mne.create_info(CHANNELS, 256.0, "eeg")
info.set_montage("colin27_1005")
adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")
N = len(X)
t, p = stats.ttest_1samp(X, 0, axis=0)
masks = {"uncorrected": p < 0.05}
for m in ("bonferroni", "holm", "fdr_bh", "fdr_by"):
    masks[m] = multipletests(p.ravel(), alpha=0.05, method=m)[0].reshape(p.shape)
_, p_max, _ = mne.stats.permutation_t_test(X.reshape(N, -1), n_permutations=1000, tail=0, seed=1)
masks["maxT"] = p_max.reshape(p.shape) < 0.05
for name, thr in (("cluster p<.05", stats.t.ppf(0.975, N - 1)), ("cluster p<.001", stats.t.ppf(0.9995, N - 1)),
                  ("TFCE", dict(start=0, step=0.2))):
    _, clusters, pc, _ = mne.stats.spatio_temporal_cluster_1samp_test(
        X, threshold=thr, adjacency=adjacency, n_permutations=1000, tail=0, seed=1, out_type="mask")
    masks[name] = (pc.reshape(p.shape) < 0.05 if isinstance(thr, dict)
                   else np.any([c for c, q in zip(clusters, pc) if q < 0.05] or [np.zeros(p.shape, bool)], axis=0))

for name, mask in masks.items():
    if mask.any():
        ti = np.flatnonzero(mask.any(axis=1))
        span = f"{times[keep][ti[0]] * 1e3:.0f}-{times[keep][ti[-1]] * 1e3:.0f} ms"
    else:
        span = "-"
    print(f"{name:15s} {mask.sum():5d} points  {span:12s} {mask.any(axis=0).sum():2d} channels")
# Bonferroni, Holm and FDR match the browser exactly (up to the demo files' int16 coding);
# maxT, clusters and TFCE use other random sign flips and agree within Monte Carlo error.
`;
}
