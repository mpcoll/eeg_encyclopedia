/**
 * MNE-Python code for the demos of the Beamformers page (source/beamformers). The simulations use
 * the browser's template forward model and covariances written out in full, so the numbers match.
 * Checked with MNE 1.13.
 */
import type { CsdBand, CsdTask } from '../../../../lib/data/eegbciCsd';
import { fsaverageForwardPy } from './sourceModel';
import { toyModel } from './inverseProblem';

/** Forward model on the 64 EEGBCI electrodes, in µV and nA·m, plus the background-noise covariance. */
function preamble(): string {
  return `${fsaverageForwardPy('64')}
n = len(ch_names)
fwd["sol"]["data"] = G  # work in µV and nA·m (the covariances below are in µV²)
info = mne.io.RawArray(np.zeros((n, 1)), info).set_eeg_reference(projection=True).info
rank = dict(eeg=n - 1)  # the average reference removes one dimension
P = np.eye(n) - 1.0 / n

# Background noise: 200 evenly spaced cortical sources of 3 nA·m, uncorrelated, plus 1 µV of white
# sensor noise, average-referenced
bg = (np.arange(200) * G.shape[1]) // 200
N = P @ ((3.0 * G[:, bg]) @ (3.0 * G[:, bg]).T + np.eye(n)) @ P
noise_cov = mne.Covariance(N, ch_names, bads=[], projs=info["projs"], nfree=1)
`;
}

export function correlationCode(rho: number, method: 'lcmv' | 'dspm', srcs: [number, number]): string {
  const inv =
    method === 'lcmv'
      ? `filters = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=0.05, noise_cov=noise_cov,
                                    weight_norm="unit-noise-gain", rank=rank)
power = mne.beamformer.apply_lcmv_cov(data_cov, filters).data[:, 0]
noise = mne.beamformer.apply_lcmv_cov(noise_cov, filters).data[:, 0]`
      : `inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True, rank=rank,
                                             depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
power = mne.minimum_norm.apply_inverse_cov(data_cov, info, inv, lambda2=1 / 9, method="dSPM").data[:, 0]
noise = mne.minimum_norm.apply_inverse_cov(noise_cov, info, inv, lambda2=1 / 9, method="dSPM").data[:, 0]`;
  return `${preamble()}
# Two sources in Heschl's gyri (ico-4 source indices; the browser picks the vertex nearest the centre
# of each transverse temporal label), 20 nA·m RMS each, with correlation rho
src1, src2 = ${srcs[0]}, ${srcs[1]}
rho, amp = ${rho.toFixed(2)}, 20.0
g1, g2 = G[:, src1], G[:, src2]
C = N + amp**2 * (np.outer(g1, g1) + np.outer(g2, g2) + rho * (np.outer(g1, g2) + np.outer(g2, g1)))
data_cov = mne.Covariance(C, ch_names, bads=[], projs=info["projs"], nfree=10000)  # the exact covariance

${inv}
db = 10 * np.log10(power / noise)  # power over noise, dB
print(f"left {db[src1]:.2f} dB, right {db[src2]:.2f} dB, peak {db.max():.2f} dB at source {db.argmax()}")
`;
}

export function settingsCode(src: number, nSamples: number, reg: number, norm: 'unit-noise-gain' | 'unit-gain'): string {
  const cov = nSamples
    ? `rng = np.random.default_rng(5)
s = amp * rng.standard_normal(${nSamples})
X = np.outer(g, s) + np.linalg.cholesky(N + 1e-10 * np.trace(N) / n * np.eye(n)) @ rng.standard_normal((n, ${nSamples}))
data_cov = mne.Covariance(X @ X.T / ${nSamples}, ch_names, bads=[], projs=info["projs"], nfree=${nSamples})  # from ${nSamples} samples`
    : `data_cov = mne.Covariance(N + amp**2 * np.outer(g, g), ch_names, bads=[], projs=info["projs"], nfree=10000)  # exact`;
  const out =
    norm === 'unit-gain'
      ? `vals = power  # nA²·m²: deep sources have small leadfields, hence large weights and large power
print(f"peak {vals.max():.3f} at source {vals.argmax()}, {vals[src]:.3f} at the source")`
      : `vals = 10 * np.log10(power / mne.beamformer.apply_lcmv_cov(noise_cov, filters).data[:, 0])  # dB
print(f"peak {vals.max():.2f} dB at source {vals.argmax()}, {vals[src]:.2f} dB at the source")`;
  return `${preamble()}
src, amp = ${src}, 20.0  # one source (ico-4 index), 20 nA·m RMS
g = G[:, src]
${cov}

filters = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=${reg}, noise_cov=noise_cov,
                                   weight_norm=${norm === 'unit-gain' ? 'None' : '"unit-noise-gain"'}, rank=rank)
power = mne.beamformer.apply_lcmv_cov(data_cov, filters).data[:, 0]
${out}
pos = np.concatenate([s["rr"][s["vertno"]] for s in fwd["src"]])
print(f"peak {100 * np.linalg.norm(pos[vals.argmax()] - pos[src]):.1f} cm from the source")
`;
}

const BAND_PY: Record<CsdBand, string> = { alpha: '8.0, 13.0', beta: '13.0, 30.0' };

export function realDicsCode(subject: number, task: CsdTask, hand: 'left' | 'right', band: CsdBand): string {
  const runs = task === 'execution' ? '[3, 7, 11]' : '[4, 8, 12]';
  return `${fsaverageForwardPy('64')}
from mne.datasets import eegbci

n = len(ch_names)
fwd["sol"]["data"] = G  # average-referenced (the ratio of powers does not depend on units)
FMIN, FMAX = ${BAND_PY[band]}  # ${band === 'alpha' ? 'alpha/mu' : 'beta'} band (COBIDAS MEEG edges)


def csd(raw, events, code):
    """Multitaper CSD over 0.5-3.5 s after each cue, averaged over the frequency bins of the band."""
    ep = mne.Epochs(raw, events, event_id=code, tmin=0.0, tmax=3.5, baseline=None, preload=True)
    return mne.time_frequency.csd_multitaper(ep, fmin=FMIN, fmax=FMAX - 1e-6, tmin=0.5,
                                             tmax=3.5 - 1 / raw.info["sfreq"], bandwidth=2.0).mean()


def average(a, b):
    """The mean of two CSDs, for a common filter."""
    m = (a.get_data() + b.get_data()) / 2
    return mne.time_frequency.CrossSpectralDensity(m[np.triu_indices(len(m))], a.ch_names,
                                                   a.frequencies, a.n_fft)


maps = []
for subject in ${subject ? `[${subject}]` : 'range(1, 11)'}:
    files = eegbci.load_data(subject, ${runs}, update_path=False)  # ${task === 'execution' ? 'open and close the fist' : 'imagine opening and closing the fist'}
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    eegbci.standardize(raw)
    raw.set_montage("colin27_1005").pick(ch_names)
    raw.set_eeg_reference("average", projection=True).apply_proj()
    raw.filter(1.0, 40.0)
    events, ev = mne.events_from_annotations(raw)  # T0 rest, T1 left fist, T2 right fist
    active = csd(raw, events, ev["${hand === 'left' ? 'T1' : 'T2'}"])
    rest = csd(raw, events, ev["T0"])
    # One filter for both conditions; real-valued filters (MNE's default) use the real part of the CSD
    filters = mne.beamformer.make_dics(raw.info, fwd, average(active, rest), reg=0.05, weight_norm="unit-noise-gain",
                                       real_filter=True, depth=None, rank=dict(eeg=n - 1))
    p_active, _ = mne.beamformer.apply_dics_csd(active, filters)
    p_rest, _ = mne.beamformer.apply_dics_csd(rest, filters)
    maps.append(np.log10(p_active.data[:, 0] / p_rest.data[:, 0]))

change = 100 * (10 ** np.mean(maps, axis=0) - 1)  # % change from rest (mean of log ratios)
labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
k = change.argmin()
hemi = 0 if k < len(fwd["src"][0]["vertno"]) else 1
vert = vertices[k]
place = [lb.name for lb in labels if lb.hemi == ("lh", "rh")[hemi] and vert in lb.vertices]
print(f"largest decrease {change[k]:.1f}% in {place}")
for lb in labels:
    if lb.name.startswith("precentral"):
        h = 0 if lb.hemi == "lh" else 1
        idx = np.flatnonzero(np.isin(fwd["src"][h]["vertno"], lb.vertices)) + h * len(fwd["src"][0]["vertno"])
        print(f"{lb.name}: mean {change[idx].mean():.1f}%")
`;
}

export type MultiFilter = 'single' | 'null' | 'dual';

/** NumPy multiple-constraint LCMV (MNE-Python has no nulling or multi-source beamformer). */
export function multiSourceCode(rho: number, filter: MultiFilter, srcs: [number, number]): string {
  const partner = {
    single: `partner = None  # no extra constraint: the ordinary LCMV filter`,
    null: `partner = np.full(len(pos), src2)  # zero gain at the right Heschl's gyrus, for every location`,
    dual: `# Each location is paired with the source of the other hemisphere nearest its mirror image (x -> -x)
mirror = pos * [-1, 1, 1]
nlh = len(src[0]["vertno"])
partner = np.empty(len(pos), int)
partner[:nlh] = nlh + np.argmin(((mirror[:nlh, None] - pos[None, nlh:]) ** 2).sum(-1), axis=1)
partner[nlh:] = np.argmin(((mirror[nlh:, None] - pos[None, :nlh]) ** 2).sum(-1), axis=1)`,
  }[filter];
  return `${preamble()}
# Two sources in Heschl's gyri (ico-4 indices), 20 nA·m RMS each, with correlation rho
src1, src2 = ${srcs[0]}, ${srcs[1]}
rho, amp = ${rho.toFixed(2)}, 20.0
g1, g2 = G[:, src1], G[:, src2]
C = N + amp**2 * (np.outer(g1, g1) + np.outer(g2, g2) + rho * (np.outer(g1, g2) + np.outer(g2, g1)))
pos = np.concatenate([s["rr"][s["vertno"]] for s in src])  # source positions (m, MRI coordinates: x = 0 is the midline)

# MNE-Python (1.13) has no nulling or multi-source beamformer, so build the filters with NumPy,
# with make_lcmv's conventions: whiten with the noise covariance (rank n - 1 after the average
# reference), load the whitened data covariance with 5% of its mean eigenvalue
lam, U = np.linalg.eigh(N)
Wh = (U[:, 1:] / np.sqrt(lam[1:])).T  # whitener, drops the average-reference null direction
Gw, Cw = Wh @ G, Wh @ C @ Wh.T
Cinv = np.linalg.inv(Cw + 0.05 * np.trace(Cw) / n * np.eye(n - 1))
CG = Cinv @ Gw

def filters(idx):
    """Rows of W = (G_i^T C^-1 G_i)^-1 G_i^T C^-1 for the locations idx: unit gain at idx[k], zero at the others."""
    A = Gw[:, idx].T @ CG[:, idx]
    if len(idx) > 1 and np.linalg.det(A) / np.prod(np.diag(A)) <= 1e-9:
        return None  # the constraints coincide (a location paired with itself)
    return np.linalg.solve(A, CG[:, idx].T)

${partner}
db, noise_gain, single_gain = np.full(len(pos), np.nan), np.full(len(pos), np.nan), np.empty(len(pos))
for j in range(len(pos)):
    single_gain[j] = (CG[:, j] @ CG[:, j]) / (Gw[:, j] @ CG[:, j]) ** 2  # noise through the single-source filter
    W = filters([j] if partner is None else [j, partner[j]])
    if W is not None:
        w = W[0]
        noise_gain[j] = w @ w  # whitened noise has identity covariance
        db[j] = 10 * np.log10((w @ Cw @ w) / noise_gain[j])  # power over noise, dB
k = np.nanargmax(db)
print(f"left {db[src1]:.2f} dB, right {db[src2]:.2f} dB, peak {db[k]:.2f} dB at source {k}")
ratio = noise_gain / single_gain
print(f"noise passed vs single-source: median {np.nanmedian(ratio):.2f}x over the cortex")
${filter === 'dual' ? `close = np.linalg.norm(pos - pos[partner], axis=1) < 0.02
print(f"median {np.nanmedian(ratio[close]):.2f}x for mirror pairs closer than 2 cm")

# Both outputs of the dual-source filter for the true pair, and their correlation once the noise
# passed by the filters is subtracted
w1, w2 = filters([src1, src2])
c = np.array([[w1 @ Cw @ w1, w1 @ Cw @ w2], [w2 @ Cw @ w1, w2 @ Cw @ w2]])
s = c - np.array([[w1 @ w1, w1 @ w2], [w2 @ w1, w2 @ w2]])
print(f"estimated correlation {s[0, 1] / np.sqrt(s[0, 0] * s[1, 1]):.2f} (raw outputs {c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):.2f})")` : ''}`;
}

/** NumPy code for the toy beam-pattern demo (src/lib/dsp/bfToy.ts), built from the demo's controls. */
export function beamPatternCode(p: { target: number; second: number; a2: number; rho: number }): string {
  return `${toyModel(32)}

# Two active sources (indices along the arc), their RMS amplitudes (nA.m) and correlation,
# plus white noise at every electrode (uV)
target, second = ${p.target}, ${p.second}          # ${(((p.target - 30) * 2.5 * Math.PI) / 180 * 7).toFixed(1)} and ${(((p.second - 30) * 2.5 * Math.PI) / 180 * 7).toFixed(1)} cm from the vertex
a1, a2, rho, sigma = 10.0, ${p.a2.toFixed(1)}, ${p.rho.toFixed(2)}, 0.5
g1, g2 = L[:, target], L[:, second]
C = (a1**2 * np.outer(g1, g1) + a2**2 * np.outer(g2, g2)
     + rho * a1 * a2 * (np.outer(g1, g2) + np.outer(g2, g1)) + sigma**2 * np.eye(32))

# The spatial filters: one weight per electrode, unit gain at the target
x = np.linalg.solve(C, g1)
filters = {"LCMV": x / (g1 @ x),               # adapts to the data covariance
           "fixed": g1 / (g1 @ g1)}            # the leadfield alone

for name, w in filters.items():
    pattern = w @ L                            # beam pattern: gain for a unit source at every location
    parts = dict(target=(a1 * (w @ g1))**2, second=(a2 * (w @ g2))**2,
                 cross=2 * rho * a1 * a2 * (w @ g1) * (w @ g2), noise=sigma**2 * w @ w)
    print(f"{name}: gain at the target {w @ g1:.2f}, at the second source {w @ g2:.3f}; "
          f"output RMS {np.sqrt(sum(parts.values())):.1f} nA.m (target alone {a1:.0f})")

# With a real forward solution and an mne.Covariance, mne.beamformer.make_lcmv builds this unit-gain
# filter with weight_norm=None; across locations, prefer weight_norm="unit-noise-gain" (see below).

import matplotlib.pyplot as plt
for name, w in filters.items():
    plt.plot(arc_cm, w @ L, label=name)
plt.axvline(arc_cm[target], color="k", lw=0.8)
plt.axvline(arc_cm[second], color="r", lw=0.8)
plt.axhline(0, color="0.6", lw=0.5)
plt.xlabel("position along the cortex (cm)")
plt.ylabel("gain")
plt.legend()
plt.show()`;
}
