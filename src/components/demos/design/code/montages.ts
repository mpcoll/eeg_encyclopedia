/** MNE-Python code panels for the design-recording/montages page. */

const list = (names: string[]) => {
  const rows: string[] = [];
  for (let i = 0; i < names.length; i += 12) rows.push('    ' + names.slice(i, i + 12).map((n) => `"${n}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
};

/** Spatial sampling: a dipole in a four-shell sphere, sampled by a montage and interpolated (MTSpatialSampling). */
export function spatialSamplingCode(p: {
  montage: string[];
  label: string;
  target: string;
  depthCm: number;
  orientation: 'radial' | 'tangential';
}): string {
  return `import mne
import numpy as np

mne.set_log_level("error")
HEAD_R = 0.09  # a 9 cm four-shell sphere (MNE's defaults for conductivities and shell radii)

# The 10-5 positions on the template head, moved onto the sphere along rays from the centre of the
# sphere that best fits the 86 10-10 positions (as data/scripts/make_montage_data.py does)
mont = mne.channels.make_standard_montage("colin27_1005")  # "standard_1005" before MNE 1.13
pos = mont.get_positions()["ch_pos"]
names = list(pos)
P = np.array([pos[n] for n in names])
A = np.c_[2 * P[:86], np.ones(86)]
x = np.linalg.lstsq(A, (P[:86] ** 2).sum(1), rcond=None)[0]
u = P - x[:3]
u /= np.linalg.norm(u, axis=1, keepdims=True)
cz = u[names.index("Cz")]
ring = ["Fp1", "Fp2", "F7", "F8", "T7", "T8", "P7", "P8", "O1", "O2"]
eval_max = min(np.arccos(u[names.index(n)] @ cz) for n in ring)  # inside the 10-20 ring

# Evaluation points: a 46 x 46 lattice of the top-view map (azimuthal equidistant, 120 deg to the
# edge), kept where it lies inside the 10-20 ring
g = np.linspace(-1, 1, 46)
sx, sy = np.meshgrid(g, -g)
rho = np.hypot(sx, sy)
th = rho * np.radians(120)
with np.errstate(invalid="ignore", divide="ignore"):
    s = np.where(rho > 0, np.sin(th) / rho, 0)
grid = np.c_[(sx * s).ravel(), (sy * s).ravel(), np.cos(th).ravel()][(rho <= 1).ravel()]
grid = grid[np.arccos(np.clip(grid @ cz, -1, 1)) <= eval_max + 1e-9]

# The source: ${p.depthCm} cm below the scalp under ${p.target}, ${p.orientation}, 10 nA·m
d = u[names.index("${p.target}")]
rdip = (HEAD_R - ${p.depthCm / 100}) * d
${
  p.orientation === 'radial'
    ? 'ori = d'
    : `ori = np.array([0.0, 1.0, 0.0]) - d[1] * d  # tangential, pointing forward
ori /= np.linalg.norm(ori)`
}
dip = mne.Dipole([0.0], [rdip], [10e-9], [ori], [100.0])
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=HEAD_R)

# The montage (${p.label}): its electrodes are "good", the evaluation points "bad"
montage = ${list(p.montage)}
ch = montage + [f"G{i}" for i in range(len(grid))]
el = np.r_[u[[names.index(n) for n in montage]], grid] * HEAD_R
info = mne.create_info(ch, 1000.0, "eeg")
info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(ch, el)), coord_frame="head"))
fwd, _ = mne.make_forward_dipole(dip, sphere, info, trans=None)
true = fwd["sol"]["data"][:, 0] * 10e-9 * 1e6  # µV relative to infinity
ev = mne.EvokedArray(true[:, None].copy(), info, tmin=0.0)
ev.info["bads"] = ch[len(montage):]
ev.interpolate_bads(reset_bads=True, origin=(0.0, 0.0, 0.0))  # spherical splines, as MNE always does
est = ev.data[len(montage):, 0]
t = true[len(montage):]
print(f"{len(grid)} points; relative error {100 * np.linalg.norm(est - t) / np.linalg.norm(t):.1f} %")
`;
}
