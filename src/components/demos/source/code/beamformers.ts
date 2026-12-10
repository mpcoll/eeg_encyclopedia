/**
 * MNE-Python code for the demos of the Beamformers page (source/beamformers). The simulations use
 * the browser's template forward model and covariances written out in full, so the numbers match.
 * Checked with MNE 1.13.
 */
import type { CsdBand, CsdTask } from '../../../../lib/data/eegbciCsd';
import { fsaverageForwardPy } from './sourceModel';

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
