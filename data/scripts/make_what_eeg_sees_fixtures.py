"""Reference values for src/lib/dsp/__tests__/sphereMEG.test.ts and sphereSeries.test.ts.

MEG: radial point magnetometers 2 cm above a 9 cm sphere, mne.make_forward_dipole with
mne.make_sphere_model(head_radius=0.09). EEG: the same call, electrodes on the scalp.
Run with MNE-Python 1.13; writes src/lib/dsp/__tests__/fixtures/what_eeg_sees_mne.json.
"""
import json
from pathlib import Path

import mne
import numpy as np
from mne.io.constants import FIFF

mne.set_log_level("error")
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)

# Sensors along two great circles and a few off-axis points
th = np.deg2rad([0, 20, 45, 70, 95])
ph = np.deg2rad([0, 90, 200, 300])
units = np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th for p in ph])
units = np.unique(np.round(units, 12), axis=0)
eeg_pos = 0.09 * units
meg_pos = 0.11 * units

names = [f"EEG{i:03d}" for i in range(len(units))] + [f"MEG{i:03d}" for i in range(len(units))]
info = mne.create_info(names, 1000.0, ["eeg"] * len(units) + ["mag"] * len(units))
with info._unlock():
    info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
for i, p in enumerate(eeg_pos):
    info["chs"][i]["loc"][:] = 0.0
    info["chs"][i]["loc"][:3] = p
for j, p in enumerate(meg_pos):
    ch = info["chs"][len(units) + j]
    ch["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
    ez = p / np.linalg.norm(p)
    ex = np.cross([0.0, 1.0, 0.0], ez) if abs(ez[1]) < 0.9 else np.cross([1.0, 0.0, 0.0], ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    ch["loc"][:12] = np.r_[p, ex, ey, ez]

dipoles = [
    dict(pos=[0.0, 0.0, 0.075], ori=[0.0, 0.0, 1.0]),
    dict(pos=[0.0, 0.0, 0.075], ori=[1.0, 0.0, 0.0]),
    dict(pos=[0.01, 0.005, 0.05], ori=[0.6, 0.0, 0.8]),
    dict(pos=[-0.02, 0.01, 0.03], ori=[0.0, 1.0, 0.0]),
    dict(pos=[0.0, 0.0, 0.04], ori=[0.0, 0.70710678, 0.70710678]),
]
out = dict(units=units.tolist(), dipoles=[])
for d in dipoles:
    dip = mne.Dipole(np.array([0.0]), np.array([d["pos"]]), np.array([1e-8]), np.array([d["ori"]]), np.array([1.0]))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    G = fwd["sol"]["data"][:, 0] * 1e-8  # 10 nAm
    order = [fwd["sol"]["row_names"].index(n) for n in names]
    G = G[order]
    assert np.all(np.isfinite(G))
    out["dipoles"].append(dict(pos=d["pos"], ori=d["ori"], amp=1e-8, eeg=G[: len(units)].tolist(), meg=G[len(units) :].tolist()))
    print(d, "EEG max uV", np.abs(G[: len(units)]).max() * 1e6, "MEG max fT", np.abs(G[len(units) :]).max() * 1e15)

dest = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/what_eeg_sees_mne.json"
dest.write_text(json.dumps(out))
print("wrote", dest)
