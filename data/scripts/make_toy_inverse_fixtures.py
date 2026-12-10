"""Reference values for src/lib/dsp/__tests__/toyInverse.test.ts (the toy head of the
"The inverse problem" page).

Leadfields from mne.make_forward_dipole with mne.make_sphere_model(head_radius=0.09): radial dipoles
on an arc 2 cm below the scalp (and three points of the 2D grid), electrodes on the scalp arc through
the vertex, average reference, in uV per nA.m; plus NumPy singular values and a minimum-norm
estimate. Run with MNE-Python 1.13; writes src/lib/dsp/__tests__/fixtures/toy_inverse_mne.json.
"""
import json
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("error")
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)


def toy_leadfield(n_elec, pos, ori):
    deg = np.deg2rad(np.linspace(-80, 80, n_elec))
    el = 0.09 * np.c_[np.sin(deg), np.zeros(n_elec), np.cos(deg)]
    names = [f"E{i}" for i in range(n_elec)]
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, el)), coord_frame="head"))
    n = len(pos)
    dip = mne.Dipole(np.zeros(n), pos, np.full(n, 1e-9), ori, np.ones(n))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    L = fwd["sol"]["data"].astype(float) * 1e-3
    return L - L.mean(axis=0)


src_deg = np.arange(-75, 75.1, 2.5)
u = np.c_[np.sin(np.deg2rad(src_deg)), np.zeros(61), np.cos(np.deg2rad(src_deg))]
L16 = toy_leadfield(16, 0.07 * u, u)
s16 = np.linalg.svd(L16, compute_uv=False)

# Minimum-norm estimate of one source with lambda = 1e-3 x the largest eigenvalue of L L^T
j = np.zeros(61)
j[42] = 10.0
d = L16 @ j
lam = 1e-3 * s16[0] ** 2
mne_est = L16.T @ np.linalg.solve(L16 @ L16.T + lam * np.eye(16), d)

grid_pos = np.array([[0.0, 0.0, 0.06], [0.03, 0.0, 0.045], [-0.05, 0.0, 0.02]])
grid_ori = grid_pos / np.linalg.norm(grid_pos, axis=1, keepdims=True)
Lg = toy_leadfield(32, grid_pos, grid_ori)

out = {
    "L16": L16.tolist(),
    "s16": s16[:15].tolist(),
    "mne_lambda_rel": 1e-3,
    "mne_est": mne_est.tolist(),
    "grid_pos": grid_pos.tolist(),
    "grid_L32": Lg.tolist(),
}
path = Path("src/lib/dsp/__tests__/fixtures/toy_inverse_mne.json")
path.write_text(json.dumps(out))
print(f"wrote {path}")
