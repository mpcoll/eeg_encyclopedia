/**
 * Python code for the demos on the "What EEG can and cannot see" page, built from each demo's current
 * controls. Head model: mne.make_sphere_model(head_radius=0.09); electrodes as in
 * data/scripts/make_neural_origins_data.py; MEG: radial point magnetometers 2 cm above the scalp.
 */

const n = (v: number, d = 4) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s === '-0' ? '0' : s.includes('.') ? s : `${s}.0`;
};

const SETUP = `import numpy as np
import mne
from mne.io.constants import FIFF

mne.set_log_level("error")
# 64 electrodes of a 10-10 cap (BioSemi 64 layout) plus TP9/TP10, projected onto a 9 cm sphere
names = mne.channels.make_standard_montage("biosemi64").ch_names + ["TP9", "TP10"]
std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
pts = np.array([std[ch] for ch in names])
A = np.c_[2 * pts, np.ones(len(pts))]
centre = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)[0][:3]  # best-fitting sphere
u = (pts - centre) / np.linalg.norm(pts - centre, axis=1, keepdims=True)
info_eeg = mne.create_info(names, sfreq=1000.0, ch_types="eeg")
info_eeg.set_montage(mne.channels.make_dig_montage(dict(zip(names, 0.09 * u)), coord_frame="head"))

# Radial point magnetometers 2 cm above each electrode (an idealized MEG helmet)
info_meg = mne.create_info([f"M{ch}" for ch in names], sfreq=1000.0, ch_types="mag")
with info_meg._unlock():
    info_meg["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
for ch, ez in zip(info_meg["chs"], u):
    ex = np.cross([0.0, 1.0, 0.0], ez) if abs(ez[1]) < 0.9 else np.cross([1.0, 0.0, 0.0], ez)
    ex /= np.linalg.norm(ex)
    ch["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
    ch["loc"][:12] = np.r_[0.11 * ez, ex, np.cross(ez, ex), ez]

# Brain, CSF, skull and scalp (MNE's defaults: radii 0.90/0.92/0.97/1.00 x 9 cm,
# conductivities 0.33/1.0/0.004/0.33 S/m)
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)
`;

/** Dipole under the vertex, `depth` cm below the scalp, tilted `ori` degrees from radial towards +x. */
export function depthOriCode(p: { depth: number; ori: number }): string {
  return `${SETUP}
# A 10 nA.m dipole ${n(p.depth, 1)} cm below the scalp, ${p.ori}° from radial
depth, tilt = ${n(p.depth / 100, 3)}, np.deg2rad(${p.ori})
dip = mne.Dipole(times=[0.0], pos=[[0.0, 0.0, 0.09 - depth]], amplitude=[10e-9],
                 ori=[[np.sin(tilt), 0.0, np.cos(tilt)]], gof=[100.0])

for info, unit, scale in [(info_eeg, "uV", 1e6), (info_meg, "fT", 1e15)]:
    fwd, stc = mne.make_forward_dipole(dip, sphere, info)
    evoked = mne.apply_forward(fwd, stc, info)
    if unit == "uV":
        evoked.set_eeg_reference("average")
    v = evoked.data[:, 0] * scale
    print(f"{info.get_channel_types()[0]}: largest |value| at the sensors {np.abs(v).max():.2f} {unit}")
    evoked.plot_topomap(times=0.0, sphere=(0.0, 0.0, 0.0, 0.09), time_format="")
`;
}

/** A deep radial dipole vs the best-fitting uniform patch of radial dipoles 1.4 cm below the scalp. */
export function sameMapCode(p: { depth: number; area: number }): string {
  return `${SETUP}
def forward(dip):
    fwd, stc = mne.make_forward_dipole(dip, sphere, info_eeg)
    ev = mne.apply_forward(fwd, stc, info_eeg).set_eeg_reference("average")
    return ev.data[:, 0]

# A: one radial 10 nA.m dipole ${n(p.depth, 1)} cm below the scalp
deep = forward(mne.Dipole([0.0], [[0.0, 0.0, 0.09 - ${n(p.depth / 100, 3)}]], [10e-9], [[0.0, 0.0, 1.0]], [100.0]))

# B: a ${n(p.area, 1)} cm2 cap of radial dipoles on a sphere 1.4 cm below the scalp (r = 7.6 cm)
rc, area = 0.076, ${n(p.area * 1e-4, 6)}
th0 = np.arccos(1 - area / (2 * np.pi * rc**2))
pos, w = [], []
for th in (np.arange(40) + 0.5) / 40 * th0:
    k = max(6, int(2 * np.pi * np.sin(th) / (th0 / 40)) + 1)
    for ph in np.arange(k) * 2 * np.pi / k:
        pos.append(rc * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
        w.append(rc**2 * np.sin(th) * (th0 / 40) * 2 * np.pi / k)  # area of each element
pos, w = np.array(pos), np.array(w)
times = np.zeros(len(pos))
cap = mne.Dipole(times, pos, w * 1e-3, pos / rc, np.full(len(pos), 100.0))  # 1 nA.m/mm2 for now
fwd, stc = mne.make_forward_dipole(cap, sphere, info_eeg)
patch = (fwd["sol"]["data"] @ (w * 1e-3)).ravel()
patch -= patch.mean()  # average reference

c = deep @ patch / (patch @ patch)  # best scaling of the patch
r = np.corrcoef(deep, patch)[0, 1]
diff = np.sqrt(np.mean((deep - c * patch) ** 2) / np.mean(deep**2))
print(f"patch density {c:.4f} nA.m/mm2, total {c * 1e-3 * area * 1e9:.1f} nA.m")
print(f"correlation between the maps {r:.4f}, difference {100 * diff:.1f}% of the map's RMS")
`;
}

/** Simulate EEG and MEG of one dipole with a given true skull conductivity, then fit with the default model. */
export function localizationCode(p: { skull: number; depth: number; ori: number; noiseEeg: number; noiseMeg: number }): string {
  return `${SETUP}
# The head the data come from: skull conductivity ${p.skull} S/m (brain:skull = 1:${n(0.33 / p.skull, 0)})
true_sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09,
                                    sigmas=(0.33, 1.0, ${p.skull}, 0.33))
depth, tilt = ${n(p.depth / 100, 3)}, np.deg2rad(${p.ori})
true_pos = np.array([0.0, 0.0, 0.09 - depth])
dip = mne.Dipole([0.0], [true_pos], [10e-9], [[np.sin(tilt), 0.0, np.cos(tilt)]], [100.0])

rng = np.random.default_rng(1)
for info, noise in [(info_eeg, ${p.noiseEeg.toExponential(3)}), (info_meg, ${p.noiseMeg.toExponential(3)})]:
    fwd, stc = mne.make_forward_dipole(dip, true_sphere, info)
    evoked = mne.apply_forward(fwd, stc, info)
    evoked.data += noise * rng.standard_normal(evoked.data.shape)
    cov = mne.make_ad_hoc_cov(info, std=dict(eeg=noise, mag=noise))
    if info is info_eeg:
        evoked.set_eeg_reference("average", projection=True)
    # Fit one dipole with the default head model (skull 0.004 S/m)
    fit, _ = mne.fit_dipole(evoked, cov, sphere)
    err = np.linalg.norm(fit.pos[0] - true_pos) * 1000
    print(f"{info.get_channel_types()[0]}: fitted at {np.round(fit.pos[0] * 100, 2)} cm, error {err:.1f} mm")
`;
}
