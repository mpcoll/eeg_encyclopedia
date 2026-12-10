/**
 * Python code for the demos on the Neural origins page, built from each demo's current controls.
 * The head model and electrode layout match data/scripts/make_neural_origins_data.py.
 */
import type { Vec3 } from '../../../../lib/dsp/sphereEEG';

export type RefChoice = 'inf' | 'cz' | 'tp9' | 'avg';

/** Geometry of the simulated patch (Tao et al. demo). */
export const PATCH = {
  /** Radius of the generator layer (m): 1.1 cm below the 9 cm scalp, 2 mm below the brain surface. */
  rc: 0.079,
  /** Spacing of the dipoles on the cap (m). */
  spacing: 0.002,
};

const n = (v: number, d = 4) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s === '-0' ? '0' : s.includes('.') ? s : `${s}.0`;
};
const vec = (v: Vec3, d = 4) => `[${v.map((c) => n(c, d)).join(', ')}]`;

export const MONTAGE_SETUP = `import numpy as np
import mne

# 64 electrodes of a 10-10 cap (BioSemi 64 layout) plus TP9/TP10, projected onto a 9 cm sphere
names = mne.channels.make_standard_montage("biosemi64").ch_names + ["TP9", "TP10"]
std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
pts = np.array([std[ch] for ch in names])
A = np.c_[2 * pts, np.ones(len(pts))]
centre = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)[0][:3]  # best-fitting sphere
u = (pts - centre) / np.linalg.norm(pts - centre, axis=1, keepdims=True)
info = mne.create_info(names, sfreq=1000.0, ch_types="eeg")
info.set_montage(mne.channels.make_dig_montage(dict(zip(names, 0.09 * u)), coord_frame="head"))
`;

const SPHERE = {
  four: `# Brain, CSF, skull and scalp: concentric spheres (MNE's defaults: radii 0.90/0.92/0.97/1.00 x 9 cm,
# conductivities 0.33/1.0/0.004/0.33 S/m)
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)`,
  homog: `# A homogeneous sphere (no skull): two layers with the same conductivity
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09, relative_radii=(0.9, 1.0), sigmas=(0.33, 0.33))`,
};

export function dipoleCode(p: { pos: Vec3; ori: Vec3; model: 'four' | 'homog'; ref: RefChoice }): string {
  const refLine = {
    inf: '# Reference: infinity (the model gives potentials relative to a point infinitely far away)',
    cz: 'evoked.set_eeg_reference(["Cz"])',
    tp9: 'evoked.set_eeg_reference(["TP9"])  # left mastoid',
    avg: 'evoked.set_eeg_reference("average")',
  }[p.ref];
  return `${MONTAGE_SETUP}
${SPHERE[p.model]}

# One 10 nA.m current dipole (head coordinates in m: +x right, +y front, +z up)
dip = mne.Dipole(
    times=[0.0], pos=[${vec(p.pos)}], amplitude=[10e-9], ori=[${vec(p.ori)}], gof=[100.0]
)
fwd, stc = mne.make_forward_dipole(dip, sphere, info)
evoked = mne.apply_forward(fwd, stc, info)
${refLine}

v = evoked.data[:, 0] * 1e6  # microvolts
print(f"most positive {names[v.argmax()]} {v.max():+.2f} uV, most negative {names[v.argmin()]} {v.min():.2f} uV")
evoked.plot_topomap(times=0.0, sphere=(0.0, 0.0, 0.0, 0.09), units="µV", time_format="")
`;
}

export function synchronyCode(nSources: number, frac: number): string {
  return `import numpy as np

rng = np.random.default_rng(0)
N = ${Math.round(nSources)}        # sources (e.g. pyramidal cells), each contributing amplitude 1
frac_in_phase = ${n(frac, 4)}
n_sync = round(frac_in_phase * N)
n_async = N - n_sync

# In phase: amplitudes add
amp_sync = n_sync
# Random phases: the sum of n_async unit phasors varies from draw to draw, with a
# root-mean-square amplitude of sqrt(n_async)
draws = [np.abs(np.exp(1j * rng.uniform(0, 2 * np.pi, n_async)).sum()) for _ in range(10)]
amp_async = np.sqrt(np.mean(np.square(draws)))

print(f"in phase: {amp_sync}, out of phase: {amp_async:.0f} (rms of 10 draws; sqrt(n_async) = {np.sqrt(n_async):.0f})")
if 0 < frac_in_phase < 1:
    print(f"the in-phase part is larger once N > {(1 - frac_in_phase) / frac_in_phase**2:.0f}")
`;
}

export function patchCode(areaCm2: number, density: number): string {
  return `import numpy as np
import mne

area_cm2 = ${n(areaCm2, 2)}   # synchronously active cortex
density = ${n(density, 2)}   # current dipole moment density (nA.m per mm^2)
rc = ${PATCH.rc}        # generator layer: 1.1 cm below the 9 cm scalp
spacing = ${PATCH.spacing}  # 2 mm between dipoles

# A spherical cap of radial dipoles (the crown of a gyrus), centred under the vertex
beta = np.arccos(1 - area_cm2 * 1e-4 / (2 * np.pi * rc**2))
n_ring = max(3, int(np.ceil(rc * beta / spacing)))
pos, ori, w = [], [], []
for i in range(n_ring):
    b0, b1 = i * beta / n_ring, (i + 1) * beta / n_ring
    bm = (b0 + b1) / 2
    n_phi = max(3, round(2 * np.pi * rc * np.sin(bm) / spacing))
    for j in range(n_phi):
        ph = 2 * np.pi * (j + 0.5) / n_phi
        u = [np.sin(bm) * np.cos(ph), np.sin(bm) * np.sin(ph), np.cos(bm)]
        pos.append(rc * np.array(u))
        ori.append(u)
        w.append(2 * np.pi * rc**2 * (np.cos(b0) - np.cos(b1)) / n_phi)  # area (m^2)
amps = density * 1e-3 * np.array(w)  # 1 nA.m/mm^2 = 1e-3 A.m per m^2

# One electrode on the scalp above the centre of the patch, in MNE's four-shell sphere
info = mne.create_info(["top"], sfreq=1000.0, ch_types="eeg")
info.set_montage(mne.channels.make_dig_montage({"top": [0.0, 0.0, 0.09]}, coord_frame="head"))
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)
dip = mne.Dipole(np.zeros(len(pos)), np.array(pos), amps, np.array(ori), np.ones(len(pos)))
fwd, _ = mne.make_forward_dipole(dip, sphere, info)
scalp = fwd["sol"]["data"][0] @ amps  # V, relative to a distant reference

print(f"total moment {area_cm2 * 100 * density:.0f} nA.m, scalp potential above the patch {scalp * 1e6:.1f} uV")
`;
}
