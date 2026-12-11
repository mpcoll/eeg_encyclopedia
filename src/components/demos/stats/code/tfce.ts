/**
 * MNE-Python code for the demos of the statistics/tfce page, built from each demo's settings.
 * The data step reproduces the demo files (ERP CORE averages, 28 channels, 256 Hz); the tests use
 * mne.stats.permutation_cluster_1samp_test / spatio_temporal_cluster_1samp_test, whose TFCE scores
 * src/lib/dsp/tfce.ts reproduces exactly (src/lib/dsp/__tests__/tfce.test.ts).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { DISPLAY_ORDER, ST_PARADIGMS } from '../tfShared';

type Cfg = (typeof ST_PARADIGMS)[number];

const CHANNELS = ['Fp1', 'F3', 'F7', 'FC3', 'C3', 'C5', 'P3', 'P7', 'PO7', 'PO3', 'O1', 'Oz', 'Pz', 'CPz', 'Fp2', 'Fz', 'F4', 'F8', 'FC4', 'FCz', 'Cz', 'C4', 'C6', 'P4', 'P8', 'PO8', 'PO4', 'O2'];
const pyList = (xs: (string | number)[]) => `[${xs.map((x) => (typeof x === 'string' ? `"${x}"` : x)).join(', ')}]`;

/** Loader + every participant's difference wave, participants × channels × times in µV. */
export function diffWavesPy(cfg: Cfg): string {
  return `${erpcoreLoader(cfg.python, cfg.subjects)}
from scipy import stats

SUBJECTS = ${pyList(cfg.subjects)}
CHANNELS = ${pyList(CHANNELS)}  # the 28 scalp channels of the demo files
D = []
for s in SUBJECTS:  # ${cfg.contrast}: ERPLAB bins ${cfg.bins[0]} and ${cfg.bins[1]}
    a = erpcore_average("${cfg.python}", s, ${cfg.bins[0]})
    b = erpcore_average("${cfg.python}", s, ${cfg.bins[1]})
    d = mne.combine_evoked([a, b], weights=[1, -1]).pick(CHANNELS).resample(256)
    D.append(d.data * 1e6)
D = np.array(D)  # participants x channels x times, µV
times = d.times


def runs(mask, t=times):
    """Contiguous runs of True as 'start-end ms' strings (t: the time of each element)."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [f"{t[a] * 1e3:.0f}-{t[b - 1] * 1e3:.0f} ms" for a, b in zip(edges[::2], edges[1::2])]
`;
}

const num = (v: number) => Number(v.toFixed(4)).toString();

export function tfceCurveCode(cfg: Cfg, E: number, H: number, step: number): string {
  return `${diffWavesPy(cfg)}
X = D[:, CHANNELS.index("${cfg.channel}"), :]  # participants x times; 1-D: neighbours are adjacent samples
tfce = dict(start=0, step=${num(step)}, e_power=${num(E)}, h_power=${num(H)})
scores, _, p_tfce, H0 = mne.stats.permutation_cluster_1samp_test(
    X, threshold=tfce, n_permutations=1000, tail=0, seed=1, out_type="mask")
print("TFCE p < .05:", runs(p_tfce < 0.05))
print("critical score:", np.quantile(H0, 0.95, method="inverted_cdf"))
print("score at the peak |t|:", np.abs(scores).max())

# The same data with a cluster-mass test (cluster-forming threshold: two-sided p < .05)
thr = stats.t.ppf(0.975, len(X) - 1)
t_obs, clusters, p_clu, _ = mne.stats.permutation_cluster_1samp_test(
    X, threshold=thr, n_permutations=1000, tail=0, seed=1, out_type="mask")
sig = np.zeros(len(times), bool)
for c, pc in zip(clusters, p_clu):  # in 1-D each cluster is a tuple holding a slice
    if pc < 0.05:
        sig[c] = True
print("cluster mass p < .05:", runs(sig))
# TFCE scores match the browser's to the precision of the demo files (int16-coded); p-values
# come from different random sign flips and agree only within Monte Carlo error.
`;
}

export function tfceMapCode(cfg: Cfg, step: number, decim: number, tmax: number): string {
  return `${diffWavesPy(cfg)}
keep = np.flatnonzero((times >= 0) & (times <= ${num(tmax)}))[::${decim}]  # 0-${Math.round(tmax * 1000)} ms, every ${decim === 1 ? 'sample' : `${decim}nd sample`}
X = D[:, :, keep].transpose(0, 2, 1)  # participants x times x channels, as MNE expects
info = mne.create_info(CHANNELS, 256.0, "eeg")
info.set_montage("colin27_1005")  # 'standard_1005' before MNE 1.13
adjacency, names = mne.channels.find_ch_adjacency(info, "eeg")  # Delaunay neighbours

scores, _, p, H0 = mne.stats.spatio_temporal_cluster_1samp_test(
    X, threshold=dict(start=0, step=${num(step)}), adjacency=adjacency,
    n_permutations=1000, tail=0, seed=1)
sig = p.reshape(X.shape[1:]) < 0.05  # times x channels
print(f"{sig.sum()} of {sig.size} channel-time points with p < .05")
if sig.any():
    print("time span:", runs(sig.any(axis=1), times[keep]), "channels:", [CHANNELS[c] for c in np.flatnonzero(sig.any(axis=0))])

# Plot: TFCE scores, channels front to back
order = [CHANNELS.index(c) for c in ${pyList(DISPLAY_ORDER)}]
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 5))
v = np.abs(scores).max()
ax.imshow(np.where(sig, scores, scores * 0.25)[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
          extent=[times[keep[0]] * 1e3, times[keep[-1]] * 1e3, len(order) - 0.5, -0.5])
ax.set(yticks=range(len(order)), yticklabels=[CHANNELS[c] for c in order], xlabel="Time (ms)")
plt.show()
`;
}
