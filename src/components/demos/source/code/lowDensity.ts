/** MNE-Python code for the demos of the "Low-density EEG and reporting" page. */
import { DEFAULT_MONTAGES, type MontageName } from '../../../../lib/data/sourceModel';
import type { NoiseLevel } from '../ldShared';

const pyList = (names: string[]) => {
  const parts = names.map((n) => `"${n}"`);
  const lines: string[] = [];
  let cur = '';
  for (const p of parts) {
    if ((cur + p).length > 88) {
      lines.push(cur.trimEnd());
      cur = '';
    }
    cur += p + ', ';
  }
  lines.push(cur.replace(/, $/, ''));
  return `[${lines.join('\n         ')}]`;
};

const SETUP = `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # template anatomy (FreeSurfer's fsaverage)
subjects_dir = fs_dir.parent
src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"  # three layers: 0.3/0.006/0.3 S/m
pos = np.concatenate([s["rr"][s["vertno"]] for s in src])  # 5124 sources, m
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
test = np.concatenate([np.searchsorted(src[0]["vertno"], src3[0]["vertno"]),
                       len(src[0]["vertno"]) + np.searchsorted(src[1]["vertno"], src3[1]["vertno"])])

# Desikan-Killiany label of each source (-1 = medial wall)
labels = [lab for lab in mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
          if "unknown" not in lab.name]
label_of = np.full(len(pos), -1)
for k, lab in enumerate(labels):
    h = 0 if lab.hemi == "lh" else 1
    idx = np.flatnonzero(np.isin(src[h]["vertno"], lab.vertices)) + h * len(src[0]["vertno"])
    label_of[idx] = k


def operator(names, method):
    """Forward model (template BEM, fixed orientation) and inverse kernel for some electrodes."""
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage("colin27_1005")  # template 10-10 positions ("standard_1005" before MNE 1.13)
    info = mne.io.RawArray(np.zeros((len(names), 1)), info).set_eeg_reference(projection=True).info
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
    cov = mne.Covariance(np.eye(len(names)), names, [], [], nfree=1)  # white sensor noise
    inv = mne.minimum_norm.make_inverse_operator(
        info, fwd, cov, loose=0.0, fixed=True, rank={"eeg": len(names) - 1},
        depth=None if method == "eLORETA" else dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
    return info, fwd, inv
`;

const NAMES = (m: MontageName, v = 'names') => `${v} = ${pyList(DEFAULT_MONTAGES[m])}`;

/** Resolution of one montage over the 1284 ico-3 test sources. */
export function resolutionCode(montage: MontageName, method: string, noise: NoiseLevel): string {
  const snr = noise === 'none' ? 'None' : noise;
  return `${SETUP}

${NAMES(montage)}
method, lambda2, snr = "${method}", 1.0 / 9.0, ${snr}  # snr: RMS of the source's map / RMS noise per electrode
info, fwd, inv = operator(names, method)

# Noise-free point-spread functions: columns of the resolution matrix K G
R = mne.minimum_norm.make_inverse_resolution_matrix(fwd, inv, method=method, lambda2=lambda2)
psf = R[:, test]
d = np.linalg.norm(pos[:, None, :] - pos[test][None, :, :], axis=2)  # (5124, 1284) distances
spread = np.sqrt((d**2 * psf**2).sum(0) / (psf**2).sum(0))  # spatial dispersion

# Peak of each estimate, with white noise (average-referenced) if snr is set
G = fwd["sol"]["data"][:, test]
data = G - G.mean(0)
if snr is not None:
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(data.shape)
    noise -= noise.mean(0)
    data = data + noise * np.sqrt((data**2).mean(0)) / snr
evoked = mne.EvokedArray(data, info, tmin=0.0, nave=1)
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method)
peak = np.abs(stc.data).argmax(0)
err = np.linalg.norm(pos[peak] - pos[test], axis=1)

hemi = (np.arange(len(pos)) >= len(src[0]["vertno"])).astype(int)
lobe = {"frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                    "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                    "precentral", "paracentral", "frontalpole"],
        "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"],
        "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                     "transversetemporal", "entorhinal", "temporalpole", "parahippocampal"],
        "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
        "cingulate": ["rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                      "isthmuscingulate"],
        "insula": ["insula"]}
lobe_of_label = {name: lb for lb, names_ in lobe.items() for name in names_}
lobe_of = np.array(["" if k < 0 else lobe_of_label[labels[k].name.split("-")[0]] for k in label_of])
inside = label_of[test] >= 0  # leave out the medial wall
same_hemi = hemi[peak] == hemi[test]
same_label = (label_of[peak] == label_of[test]) & same_hemi
same_lobe = (lobe_of[peak] == lobe_of[test]) & same_hemi
print(f"{len(names)} electrodes, {method}: median peak error {np.median(err) * 1e3:.1f} mm, "
      f"median spread {np.median(spread) * 1e3:.1f} mm")
print(f"peak in the right gyrus {same_label[inside].mean():.0%}, lobe {same_lobe[inside].mean():.0%}, "
      f"hemisphere {same_hemi.mean():.0%}")
`;
}

/** One source, two montages, same SNR per electrode. */
export function claimsCode(a: MontageName, b: MontageName, vertex: number, snr: number): string {
  return `${SETUP}
j, snr, lambda2 = ${vertex}, ${snr}, 1.0 / 9.0  # true source (index into the 5124), SNR per electrode
rng = np.random.default_rng(1)

for names in (${pyList(DEFAULT_MONTAGES[a])},
              ${pyList(DEFAULT_MONTAGES[b])}):
    info, fwd, inv = operator(names, "sLORETA")
    g = fwd["sol"]["data"][:, j] * 1e-8  # scalp map of 10 nA.m, V
    g -= g.mean()
    e = rng.standard_normal(len(names))
    x = g + (e - e.mean()) * np.sqrt((g**2).mean()) / snr
    stc = mne.minimum_norm.apply_inverse(mne.EvokedArray(x[:, None], info, tmin=0.0, nave=1),
                                         inv, lambda2, "sLORETA")
    est = np.abs(stc.data[:, 0])
    p = est.argmax()
    above = np.flatnonzero(est >= 0.5 * est[p])
    names_above, counts = np.unique([labels[k].name if k >= 0 else "medial wall"
                                     for k in label_of[above]], return_counts=True)
    order = np.argsort(-counts)[:4]
    print(f"{len(names)} electrodes: peak {np.linalg.norm(pos[p] - pos[j]) * 1e3:.0f} mm from the source, "
          f"in {labels[label_of[p]].name if label_of[p] >= 0 else 'the medial wall'}; above half max: "
          + ", ".join(f"{names_above[k]} {counts[k] / len(above):.0%}" for k in order))
`;
}
