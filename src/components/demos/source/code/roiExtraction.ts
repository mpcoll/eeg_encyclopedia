/** MNE-Python code for the demos of the "ROIs and parcellations" page. */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { fsaverageForward, N170_CHANNELS, N170_PREP_PY, N170_SUBJECTS, RNG_PY } from './sourceAnalysisPy';

export function roiModesCode(label: string, hemi: 0 | 1, area: 'label' | 'patch', centre: number | null): string {
  const lab = `${label}-${hemi ? 'rh' : 'lh'}`;
  const activeLine =
    area === 'label'
      ? 'active = verts  # the whole label'
      : `centre = ${centre ?? 0}  # ico-4 index of the patch centre (the vertex clicked, or the label's most central one)
active = [v for v in verts if np.linalg.norm(pos[v] - pos[centre]) <= 0.01]  # 1 cm patch inside the label`;
  return `${fsaverageForward('64')}${RNG_PY}
label = labels["${lab}"]
verts = label_indices(label)
${activeLine}

# The active area: every vertex current along its normal, 50 nA.m in total, peak at 150 ms
times = -0.1 + np.arange(200) / 250
tc = np.exp(-0.5 * ((times - 0.15) / 0.025) ** 2)
signal = G[:, active].sum(axis=1)[:, None] * (50 / len(active)) * tc[None, :]
noise = white_noise(len(CHANNELS), len(times), seed=2)
noise *= np.sqrt((signal ** 2).sum() / (noise ** 2).sum()) / 3  # amplitude SNR 3
evoked = mne.EvokedArray((signal + noise) * 1e-6, info, tmin=times[0], nave=1)
evoked.set_eeg_reference(projection=True)

inv = inverse_operator(evoked, white_cov(CHANNELS))
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2=1 / 9, method="dSPM")
flip = mne.label_sign_flip(label, inv["src"])
print(f"{len(verts)} vertices, {np.sum(flip < 0)} flipped by the sign flip; {len(active)} active")
i = np.argmin(np.abs(times - 0.148))
for mode in ("mean", "mean_flip", "pca_flip", "max"):
    roi = mne.extract_label_time_course(stc, label, inv["src"], mode=mode)[0]
    r = roi @ tc / np.sqrt((roi @ roi) * (tc @ tc))
    print(f"{mode:9s} at 148 ms {roi[i]:+.2f}   r with the true time course {r:+.2f}")
`;
}

export function leakageCode(label: string, hemi: 0 | 1, montage: string, method: string): string {
  return `${fsaverageForward(montage as '64')}
# Every Desikan-Killiany label in turn is active as a whole (unit current along the normals, no
# noise); its estimate is extracted from all 68 labels with mean_flip.
names = sorted(n for n in labels if not n.startswith("unknown") and len(label_indices(labels[n])))
evoked = mne.EvokedArray(np.zeros((len(CHANNELS), 1)), info, nave=1).set_eeg_reference(projection=True)
inv = inverse_operator(evoked, white_cov(CHANNELS))
inv = mne.minimum_norm.prepare_inverse_operator(inv, nave=1, lambda2=1 / 9, method="${method}")
flips = {n: mne.label_sign_flip(labels[n], inv["src"]) for n in names}


def roi_values(source):
    x = G[:, label_indices(labels[source])].sum(axis=1)
    ev = mne.EvokedArray(x[:, None] * 1e-6, info, nave=1).set_eeg_reference(projection=True)
    stc = mne.minimum_norm.apply_inverse(ev, inv, lambda2=1 / 9, method="${method}", prepared=True)
    est = stc.data[:, 0]
    return {n: abs(np.mean(flips[n] * est[label_indices(labels[n])])) for n in names}


vals = roi_values("${label}-${hemi ? 'rh' : 'lh'}")
self = vals["${label}-${hemi ? 'rh' : 'lh'}"]
ranked = sorted(vals, key=vals.get, reverse=True)
print("largest ROI values:", ", ".join(f"{n} {vals[n] / self:.0%}" for n in ranked[:6]))
print("labels at >= 50% of the true label:", sum(vals[n] >= 0.5 * self for n in names if n != "${label}-${hemi ? 'rh' : 'lh'}"))
correct = 0
for n in names:  # takes a few minutes
    v = roi_values(n)
    correct += max(v, key=v.get) == n
print(f"labels whose own ROI is the largest: {correct} of {len(names)}")
`;
}

export function roiRealCode(label: string, hemi: 0 | 1, mode: string, tMs: number): string {
  return `${erpcoreLoader('N170', N170_SUBJECTS)}
${fsaverageForward(N170_CHANNELS, 256)}
SUBJECTS = ${JSON.stringify(N170_SUBJECTS)}
${N170_PREP_PY}
stc = {c: mne.minimum_norm.apply_inverse(evoked_of(grand[c]), inv, lambda2=1 / 9, method="dSPM") for c in grand}
label = labels["${label}-${hemi ? 'rh' : 'lh'}"]
win = (times >= 0.110) & (times <= 0.150)  # the authors' N170 window
for mode in ("mean", "mean_flip", "pca_flip", "max"):
    roi = {c: mne.extract_label_time_course(stc[c], label, inv["src"], mode=mode)[0] for c in stc}
    d = roi["faces"] - roi["cars"]
    i = np.flatnonzero(win)[np.argmax(np.abs(d[win]))]
    print(f"{mode:9s} face effect {d[i]:+.2f} at {times[i] * 1000:.0f} ms")

# The map of the face effect at ${tMs} ms (as in the demo, on the inflated surface)
diff = stc["faces"] - stc["cars"]
brain = diff.plot("fsaverage", subjects_dir=subjects_dir, surface="inflated", hemi="split",
                  views=["ventral", "lateral"], initial_time=${(tMs / 1000).toFixed(3)}, colormap="RdBu_r")
brain.add_label(label, borders=True, color="k")
`;
}
