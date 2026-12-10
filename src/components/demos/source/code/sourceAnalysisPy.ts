/**
 * Python building blocks shared by the code panels of the ROI, source-connectivity and
 * source-group-statistics pages: the fsaverage forward model the browser uses, and a port of the
 * browser's random numbers (mulberry32 + Box–Muller) so simulations give the same numbers.
 */
import { DEFAULT_MONTAGES, type MontageName } from '../../../../lib/data/sourceModel';

/** Python list literal of channel names. */
export function pyList(names: string[], perLine = 12): string {
  const rows: string[] = [];
  for (let i = 0; i < names.length; i += perLine) rows.push('    ' + names.slice(i, i + perLine).map((n) => `"${n}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
}

/** fsaverage ico-4 source space, 3-layer BEM, fixed orientation: the browser's leadfield. */
export function fsaverageForward(montage: MontageName | string[], sfreq = 250): string {
  const names = Array.isArray(montage) ? montage : DEFAULT_MONTAGES[montage];
  return `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # FreeSurfer's fsaverage template (about 240 MB)
subjects_dir = fs_dir.parent
src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
CHANNELS = ${pyList(names)}
info = mne.create_info(CHANNELS, ${sfreq.toFixed(1)}, "eeg")
info.set_montage("colin27_1005")  # called "standard_1005" before MNE 1.13
fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False)
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)  # normal to the cortex
fwd["sol"]["data"] -= fwd["sol"]["data"].mean(axis=0)  # average reference (also for the depth prior)
G = fwd["sol"]["data"] * 1e-3  # V/(A.m) -> uV per nA.m, channels x 5124 sources (lh first)
labels = {lab.name: lab for lab in mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)}
n_lh = len(src[0]["vertno"])
pos = np.concatenate([s["rr"][s["vertno"]] for s in src])  # source positions (m, MRI coordinates)


def label_indices(label):
    """Indices (0..5123, lh first) of the ico-4 sources in a label."""
    h = 0 if label.hemi == "lh" else 1
    return np.flatnonzero(np.isin(src[h]["vertno"], label.vertices)) + h * n_lh


def inverse_operator(evoked, noise_cov):
    """Fixed-orientation operator with depth weighting, as in the browser."""
    return mne.minimum_norm.make_inverse_operator(
        evoked.info, fwd, noise_cov, loose=0.0, fixed=True, depth=dict(exp=0.8, limit=10, allow_fixed_depth=True))


def white_cov(names, var_uv2=1.0):
    """White sensor noise (var_uv2 uV^2 per channel)."""
    return mne.Covariance(np.eye(len(names)) * var_uv2 * 1e-12, names, [], [], nfree=1)
`;
}

/** The browser's seeded random numbers, so that simulated noise is identical. */
export const RNG_PY = `

import math


def mulberry32(seed):
    """The browser's PRNG (src/lib/dsp/random.ts): floats in [0, 1)."""
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def gaussian(rand):
    """Box-Muller standard normal samples, as the browser draws them."""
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


def white_noise(n_chan, n_times, seed):
    """Average-referenced white noise, drawn time point by time point as in the browser."""
    g = gaussian(mulberry32(seed))
    noise = np.array([[g() for _ in range(n_chan)] for _ in range(n_times)]).T
    return noise - noise.mean(axis=0)
`;

/** ERP CORE N170 participants in the demo files (excluded ones removed, as the authors did). */
export const N170_SUBJECTS = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40];
/** The 28 scalp channels of the ERP CORE demo files (MNE spelling). */
export const N170_CHANNELS = ['Fp1', 'F3', 'F7', 'FC3', 'C3', 'C5', 'P3', 'P7', 'PO7', 'PO3', 'O1', 'Oz', 'Pz', 'CPz', 'Fp2', 'Fz', 'F4', 'F8', 'FC4', 'FCz', 'Cz', 'C4', 'C6', 'P4', 'P8', 'PO8', 'PO4', 'O2'];

/**
 * After erpcoreLoader('N170', N170_SUBJECTS) and fsaverageForward(N170_CHANNELS): every
 * participant's faces and cars averages (average reference over the 28 channels), their grand
 * averages and the noise covariance of the averages, as in the browser.
 */
export const N170_PREP_PY = `
# Every participant's averages of faces (bin 1) and cars (bin 2), 28 channels, average reference (uV)
data = {}
for s in SUBJECTS:
    for cond, erplab_bin in (("faces", 1), ("cars", 2)):
        ev = erpcore_average("N170", s, erplab_bin).pick(CHANNELS)
        x = ev.data * 1e6
        data[s, cond] = x - x.mean(axis=0)
times = ev.times
grand = {c: np.mean([data[s, c] for s in SUBJECTS], axis=0) for c in ("faces", "cars")}

# Noise covariance of the averages: the -200..0 ms baselines of all 74 averages, pooled
base = times < 0
C, n = 0.0, 0
for x in data.values():
    b = x[:, base] - x[:, base].mean(axis=1, keepdims=True)
    C, n = C + b @ b.T, n + base.sum() - 1
noise_cov = mne.Covariance(C / n * 1e-12, CHANNELS, [], [], nfree=n)


def evoked_of(x):
    """An Evoked (nave = 1: the covariance is already that of the averages) with the average reference."""
    return mne.EvokedArray(x * 1e-6, info, tmin=times[0], nave=1).set_eeg_reference(projection=True)


inv = inverse_operator(evoked_of(grand["faces"]), noise_cov)
`;
