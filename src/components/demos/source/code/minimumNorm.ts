/**
 * MNE-Python code for the demo panels of source/minimum-norm and source/noise-covariance.
 * Every snippet was run with MNE 1.13 (see data/scripts/check_minimum_norm_snippets.py), and gives
 * the numbers the demos show.
 */
import type { MinNormMethod } from '../../../../lib/dsp/inverse';

function pyList(xs: string[], indent = '    ', perLine = 12): string {
  const rows: string[] = [];
  for (let i = 0; i < xs.length; i += perLine) rows.push(indent + xs.slice(i, i + perLine).map((x) => `"${x}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
}

/** Forward model on fsaverage with the browser's settings (ico-4, 3-layer BEM, fixed orientation). */
export function templateForward(channels: string[], name = 'CHANNELS'): string {
  return `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # template anatomy (FreeSurfer's fsaverage), ~240 MB once
subjects_dir = fs_dir.parent

${name} = ${pyList(channels)}
info = mne.create_info(${name}, 1000.0, "eeg")
info.set_montage("standard_1005")  # template electrode positions, already on fsaverage
info = mne.io.RawArray(np.zeros((len(${name}), 1)), info).set_eeg_reference(projection=True).info

# 5124 cortical sources (ico-4), oriented normal to the cortex; 3-layer BEM of the template
src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False,
                                mindist=0.0)
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
# The browser computes the depth weights from the average-referenced leadfield; MNE takes them
# from the reference-free one (values then differ by a few per cent). To match it exactly:
fwd["sol"]["data"] -= fwd["sol"]["data"].mean(axis=0)
pos = np.concatenate([s["rr"][s["vertno"]] for s in fwd["src"]])  # source positions (m)
`;
}

function depthArg(depth: number, method: MinNormMethod): string {
  if (method === 'eLORETA') return 'None';
  return depth > 0 ? `dict(exp=${depth}, limit=10.0, allow_fixed_depth=True)` : 'None';
}

export function explorerCode(o: { channels: string[]; vertex: number; vertexName: string; method: MinNormMethod; depth: number; snr: number; noise: Float64Array | null; noiseSd: number }): string {
  const noise = o.noise
    ? `# the white noise the browser drew (${o.noiseSd} µV per channel, then average-referenced), in µV
noise = np.array([
${Array.from({ length: Math.ceil(o.noise.length / 8) }, (_, r) => '    ' + Array.from(o.noise.slice(r * 8, r * 8 + 8), (v) => v.toFixed(5)).join(', ') + ',').join('\n')}
])
x += noise * 1e-6
`
    : '';
  return `${templateForward(o.channels)}
# One source of 20 nA·m at vertex ${o.vertex} (${o.vertexName}); sources are numbered 0-2561 (left
# hemisphere) then 2562-5123 (right), as in fwd["src"]
V = ${o.vertex}
x = fwd["sol"]["data"][:, V] * 20e-9  # volts
${noise}evoked = mne.EvokedArray(x[:, None], info, tmin=0.0, nave=1)

cov = mne.make_ad_hoc_cov(info)  # 0.2 µV white noise per channel
inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.0, fixed=True,
                                             depth=${depthArg(o.depth, o.method)})
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2=1.0 / ${o.snr} ** 2, method="${o.method}")
est = stc.data[:, 0]  # ${o.method === 'MNE' || o.method === 'eLORETA' ? 'A·m' : 'dimensionless'}
peak = np.abs(est).argmax()
ple = np.linalg.norm(pos[peak] - pos[V]) * 1000
sd = np.sqrt(np.sum(np.sum((pos - pos[V]) ** 2, axis=1) * est**2) / np.sum(est**2)) * 1000
print(f"peak at vertex {peak}, {ple:.1f} mm from the source; spatial dispersion {sd:.1f} mm")
`;
}

export function sweepCode(o: { channels: string[]; method: 'MNE0' | MinNormMethod }): string {
  const m = o.method === 'MNE0' ? 'MNE' : o.method;
  return `${templateForward(o.channels)}
# The 1284 ico-3 sources are a subset of the ico-4 ones: keep those columns
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
keep = np.concatenate([np.searchsorted(s4["vertno"], s3["vertno"]) + h * len(fwd["src"][0]["vertno"])
                       for h, (s3, s4) in enumerate(zip(src3, fwd["src"]))])
stc = mne.SourceEstimate(np.zeros((len(keep), 1)),
                         [s["vertno"] for s in src3], tmin=0.0, tstep=1.0)
fwd3 = mne.forward.restrict_forward_to_stc(fwd, stc)
pos3 = pos[keep]

cov = mne.make_ad_hoc_cov(info)
inv = mne.minimum_norm.make_inverse_operator(info, fwd3, cov, loose=0.0, fixed=True,
                                             depth=${o.method === 'MNE0' || o.method === 'eLORETA' ? 'None' : 'dict(exp=0.8, limit=10.0, allow_fixed_depth=True)'})
# Resolution matrix: column j = the estimate of a unit source at j (its point-spread function)
R = mne.minimum_norm.make_inverse_resolution_matrix(fwd3, inv, method="${m}", lambda2=1.0 / 9)
peaks = np.abs(R).argmax(axis=0)
ple = np.linalg.norm(pos3[peaks] - pos3, axis=1) * 1000
d2 = ((pos3[:, None, :] - pos3[None, :, :]) ** 2).sum(-1)  # d2[i, j] = |r_i - r_j|²
sd = np.sqrt((d2 * R**2).sum(0) / (R**2).sum(0)) * 1000
print(f"median peak localization error {np.median(ple):.1f} mm, "
      f"{np.mean(ple < 1e-6):.1%} of sources exactly right; median spatial dispersion {np.median(sd):.1f} mm")
`;
}

/** Loader + per-participant noise covariances + grand average for the ERP CORE N170 (37 participants). */
export function n170Preamble(subjects: number[], loader: string): string {
  return `${loader}

SUBJECTS = [${subjects.join(', ')}]  # the 37 participants the authors included

# Per participant: faces and cars averages, and the single-trial noise covariance of the
# pre-stimulus interval (-199 to 0 ms) of the accepted epochs, average reference over 28 channels
evokeds, covs, counts = {"faces": [], "cars": []}, [], []
for s in SUBJECTS:
    epochs, bins, flagged = load_erpcore("N170", s)
    epochs.pick("eeg").set_eeg_reference("average", projection=True).apply_proj()
    epochs.apply_baseline((-0.2, 0.0))
    keep = {c: np.flatnonzero(np.array([b in bb for bb in bins]) & ~flagged)
            for c, b in (("faces", 1), ("cars", 2))}
    for c in keep:
        evokeds[c].append(epochs[keep[c]].average())
    both = np.sort(np.concatenate(list(keep.values())))
    covs.append(mne.compute_covariance(epochs[both], tmax=0.0, method="empirical"))
    counts.append((len(keep["faces"]), len(keep["cars"])))

ga = {c: mne.combine_evoked(evokeds[c], weights="equal") for c in evokeds}
ga["diff"] = mne.combine_evoked([ga["faces"], ga["cars"]], weights=[1, -1])


def grand_average_noise_cov(contrast, scale=1.0):
    """Noise covariance of the grand average: (1/S²) Σ_s C_s / n_s (both conditions for the difference)."""
    S = len(covs)
    w = [(1 / nf if contrast != "cars" else 0) + (1 / nc if contrast != "faces" else 0) for nf, nc in counts]
    C = sum(wi * c.data for wi, c in zip(w, covs)) / S**2 * scale
    return mne.Covariance(C, covs[0].ch_names, [], covs[0]["projs"], nfree=1)
`;
}

export function n170Code(o: { subjects: number[]; loader: string; channels: string[]; contrast: 'faces' | 'cars' | 'diff'; method: MinNormMethod; tMs: number }): string {
  return `${n170Preamble(o.subjects, o.loader)}
${templateForward(o.channels).replace(/^import mne\nimport numpy as np\n\n/, '')}
evoked = mne.EvokedArray(ga["${o.contrast}"].data, info, tmin=ga["${o.contrast}"].times[0], nave=1)
inv = mne.minimum_norm.make_inverse_operator(info, fwd, grand_average_noise_cov("${o.contrast}"),
                                             loose=0.0, fixed=True,
                                             depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2=1.0 / 9, method="${o.method}")

labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
n_lh = len(stc.vertices[0])


def place(j):
    hemi, v = ("lh", stc.vertices[0][j]) if j < n_lh else ("rh", stc.vertices[1][j - n_lh])
    names = [lab.name for lab in labels if lab.hemi == hemi and v in lab.vertices]
    return names[0] if names else f"medial wall-{hemi}"


t = stc.time_as_index(${(o.tMs / 1000).toFixed(5)})[0]
est = stc.data[:, t]
peak = np.abs(est).argmax()
print(f"{stc.times[t] * 1000:.1f} ms: peak at vertex {peak} ({place(peak)}), value {est[peak]:.3g}")
`;
}
