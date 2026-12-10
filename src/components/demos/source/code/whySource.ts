/**
 * MNE-Python code for the demos of the "Why (and when not) to go to source space" page.
 * Both rebuild the browser's fsaverage forward model (see ./sourceModel.ts). Checked with MNE 1.13.
 */
import type { MontageName } from '../../../../lib/data/sourceModel';
import { fsaverageForwardPy, montagePy } from './sourceModel';

const py3 = (p: number[]) => `[${p.map((v) => v.toFixed(3)).join(', ')}]`;
const pyNum = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

/** The inverse settings shared by the browser (src/lib/dsp/inverse.ts) and these snippets. */
const INVERSE_SETUP = `# Inverse operator as the browser builds it: white noise covariance, fixed orientation,
# depth weighting 0.8 computed from the average-referenced fixed forward.
def inverse_kernel(fwd, info, method, lambda2):
    raw = mne.io.RawArray(np.zeros((len(info.ch_names), 1)), info).set_eeg_reference(projection=True)
    fwd = fwd.copy()
    fwd["sol"]["data"] = fwd["sol"]["data"] - fwd["sol"]["data"].mean(axis=0)  # average reference
    noise_cov = mne.make_ad_hoc_cov(raw.info)  # diagonal: white noise
    inv = mne.minimum_norm.make_inverse_operator(
        raw.info, fwd, noise_cov, fixed=True, loose=0.0,
        depth=dict(exp=0.8, limit=10, allow_fixed_depth=True))
    # The imaging kernel K (sources x channels): apply the inverse to an identity "evoked"
    eye = mne.EvokedArray(np.eye(len(info.ch_names)), raw.info)
    return mne.minimum_norm.apply_inverse(eye, inv, lambda2=lambda2, method=method).data
`;

export function mixingCode(pair: { a: number[]; b: number[] }, montage: string, snr: number, rho: number, method: string): string {
  return `${fsaverageForwardPy(montage as MontageName)}
# Sources A and B: the source-space vertices nearest to two MRI positions (metres)
rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # MRI coordinates (fwd["src"] is in head coordinates)
A = np.argmin(np.linalg.norm(rr - ${py3(pair.a)}, axis=1))
B = np.argmin(np.linalg.norm(rr - ${py3(pair.b)}, axis=1))
print(f"sources {100 * np.linalg.norm(rr[A] - rr[B]):.1f} cm apart")
gA, gB = G[:, A], G[:, B]  # their scalp maps (µV per nA·m)
print(f"correlation of the two scalp maps {gA @ gB / np.sqrt((gA @ gA) * (gB @ gB)):.2f}")

# Expected covariance of a long recording: both sources 10 nA·m RMS with correlation rho,
# plus average-referenced white noise whose RMS is the signal RMS / snr.
n = len(ch_names)
snr, rho = ${pyNum(snr)}, ${pyNum(rho)}
P = np.eye(n) - 1 / n  # average-reference projector
C = 100 * (np.outer(gA, gA) + np.outer(gB, gB) + rho * (np.outer(gA, gB) + np.outer(gB, gA)))
C += np.trace(C) / n / snr**2 / (1 - 1 / n) * P


def corr(cov, i, j):
    return cov[i, j] / np.sqrt(cov[i, i] * cov[j, j])


eA, eB = np.argmax(np.abs(gA)), np.argmax(np.abs(gB))  # electrodes where A and B are largest
print(f"electrodes {ch_names[eA]}-{ch_names[eB]}: r = {corr(C, eA, eB):.2f}")

${INVERSE_SETUP}

K = inverse_kernel(fwd, info, "${method}", lambda2=1 / 9)
C_src = K[[A, B]] @ C @ K[[A, B]].T  # covariance of the two source estimates
print(f"source estimates A-B: r = {corr(C_src, 0, 1):.2f}")
`;
}

export function densityCode(snr: number): string {
  const montages: MontageName[] = ['19', '32', '64'];
  return `${fsaverageForwardPy('all')}
G_free = fwd["sol"]["data"] * 1e-3  # leadfield, all 86 electrodes (each montage is re-referenced to its own average below)
montages = {
${montages.map((m) => `    ${m}: ${montagePy(m).replace(/\n/g, '\n    ')},`).join('\n')}
    86: ch_names,
}

# Test sources: every second ico-3 vertex that is not on the medial wall
src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
idx, offset = [], 0
for s3, s4, hemi in zip(src3, src, ("lh", "rh")):
    in_label = np.concatenate([lab.vertices for lab in labels if lab.hemi == hemi and "unknown" not in lab.name])
    keep = s3["vertno"][np.isin(s3["vertno"], in_label)]
    idx.append(np.searchsorted(s4["vertno"], keep) + offset)
    offset += len(s4["vertno"])
test = np.concatenate(idx)[::2]
rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # MRI coordinates (fwd["src"] is in head coordinates)
print(f"{len(test)} test sources")

${INVERSE_SETUP}

snr = ${pyNum(snr)}
rng = np.random.default_rng(5)
for n_el, names in montages.items():
    sel = [ch_names.index(c) for c in names]
    sub_info = mne.pick_info(info, sel)
    sub_fwd = mne.pick_channels_forward(fwd, names, ordered=True)
    K = inverse_kernel(sub_fwd, sub_info, "sLORETA", lambda2=1 / snr**2)
    # One noisy recording of each test source (10 nA·m), average-referenced
    g = G_free[np.ix_(sel, test)] * 10
    g -= g.mean(axis=0)
    z = rng.standard_normal(g.shape)
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    data = g + z * np.sqrt((g**2).mean(axis=0)) / snr
    peak = np.abs(K @ data).argmax(axis=0)
    err = 1000 * np.linalg.norm(rr[peak] - rr[test], axis=1)  # mm
    print(f"{n_el:2d} electrodes: median error {np.median(err):3.0f} mm, "
          f"within 1 cm {np.mean(err <= 10):4.0%}, within 2 cm {np.mean(err <= 20):4.0%}")
`;
}
