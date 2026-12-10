"""Fixtures for src/lib/dsp/__tests__/reference.test.ts (preprocessing/referencing pages).

MNE-Python reference values for:
- compute_current_source_density (spherical-spline surface Laplacian) on the 28 ERP CORE scalp channels,
- set_eeg_reference("REST", forward=...) with a four-shell sphere forward model.

It also prints the unit vector of the nasion (Nz) in the frame of montage64.ts, used as the 'nose'
reference in the simulated demos.

Run: python data/scripts/make_referencing_fixtures.py
"""
import json
import pathlib
import re

import mne
import numpy as np

mne.set_log_level("error")
root = pathlib.Path(__file__).resolve().parents[2]
src = (root / "src/components/demos/foundations/montage64.ts").read_text()
U = {m[0]: [float(m[1]), float(m[2]), float(m[3])]
     for m in re.findall(r"name: '(\w+)', u: \[([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\]", src)}
CHANNELS = ["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
            "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2"]
u = np.array([U[c] for c in CHANNELS])
rng = np.random.default_rng(0)
data = rng.standard_normal((len(CHANNELS), 6)) * 1e-6  # volts

# --- CSD -------------------------------------------------------------------------------------
R_CSD = 0.095
info = mne.create_info(CHANNELS, 256.0, "eeg")
info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(CHANNELS, u * R_CSD)), coord_frame="head"))
evk = mne.EvokedArray(data.copy(), info)
csd = mne.preprocessing.compute_current_source_density(evk, sphere=(0.0, 0.0, 0.0, R_CSD))

# --- REST ------------------------------------------------------------------------------------
R_HEAD = 0.09
info_r = mne.create_info(CHANNELS, 256.0, "eeg")
info_r.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(CHANNELS, u * R_HEAD)), coord_frame="head"))
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=R_HEAD)
vol = mne.setup_volume_source_space(sphere=sphere, pos=25.0, exclude=10.0)
fwd = mne.make_forward_solution(info_r, trans=None, src=vol, bem=sphere, eeg=True, meg=False)
G = fwd["sol"]["data"]
evk_r = mne.EvokedArray(data.copy(), info_r)
rest = evk_r.copy().set_eeg_reference("REST", forward=fwd)

# --- Nasion in the montage64 frame -------------------------------------------------------------
std_pos = mne.channels.make_standard_montage("standard_1005").get_positions()
std = std_pos["ch_pos"]
names64 = mne.channels.make_standard_montage("biosemi64").ch_names + ["TP9", "TP10"]
pts = np.array([std[n] for n in names64])
A = np.c_[2 * pts, np.ones(len(pts))]
centre = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)[0][:3]
nz = std_pos["nasion"] - centre
nz /= np.linalg.norm(nz)
print("Nz unit vector:", np.round(nz, 5).tolist())

out = {
    "channels": CHANNELS,
    "u": u.tolist(),
    "data": data.tolist(),
    "csd": {"radius": R_CSD, "lambda2": 1e-5, "stiffness": 4, "n_legendre_terms": 50, "out": csd.data.tolist()},
    "rest": {"head_radius": R_HEAD, "n_sources": int(vol[0]["nuse"]), "G": G.tolist(), "out": rest.data.tolist()},
    "mne_version": mne.__version__,
}
dst = root / "src/lib/dsp/__tests__/fixtures/reference_mne.json"
dst.write_text(json.dumps(out))
print("wrote", dst, "G", G.shape)
