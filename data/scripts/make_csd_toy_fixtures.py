"""Reference values for the toy surface Laplacian demo on preprocessing/referencing (src/lib/dsp/csdToy.ts).

The toy head of the "The inverse problem" page: MNE's four-shell sphere (mne.make_sphere_model with
head_radius=0.09), electrodes evenly spaced on the scalp arc from -80 to 80 degrees in the plane through
the vertex, radial dipoles at a chosen depth below the scalp. mne.make_forward_dipole gives the
potentials (average reference here, so that the comparison does not depend on how the forward is
referenced); NumPy then takes minus the second difference between neighbouring electrodes, divided by
the squared spacing, in uV/cm^2.

Run with MNE-Python 1.13 from the repository root:
    python data/scripts/make_csd_toy_fixtures.py
Writes src/lib/dsp/__tests__/fixtures/csd_toy.json, checked by csdToy.test.ts.
"""
import json
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("error")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "csd_toy.json"
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)
R_SCALP = 0.09


def potentials(n_elec, sources):
    """Average-referenced potentials (uV) of radial dipoles (deg, depth in m, amp in nA.m)."""
    deg = np.deg2rad(np.linspace(-80, 80, n_elec))
    el = R_SCALP * np.c_[np.sin(deg), np.zeros(n_elec), np.cos(deg)]
    names = [f"E{i}" for i in range(n_elec)]
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, el)), coord_frame="head"))
    th = np.deg2rad([s[0] for s in sources])
    u = np.c_[np.sin(th), np.zeros(len(th)), np.cos(th)]
    pos = u * (R_SCALP - np.array([s[1] for s in sources]))[:, None]
    dip = mne.Dipole(np.zeros(len(th)), pos, np.full(len(th), 1e-9), u, np.ones(len(th)))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    G = fwd["sol"]["data"].astype(float) * 1e-3  # uV per nA.m
    v = G @ np.array([s[2] for s in sources], float)
    return v - v.mean()


def laplacian(v, h_cm):
    out = np.full(len(v), np.nan)
    out[1:-1] = -(v[:-2] - 2 * v[1:-1] + v[2:]) / h_cm**2
    return out


def deg_of(cm):
    return np.rad2deg(cm / 100 / R_SCALP)


cases = []
for n_elec, sources in [
    (17, [(deg_of(-2.5), 0.025, 10.0), (deg_of(2.5), 0.025, 10.0)]),  # the demo's default
    (9, [(deg_of(-2.5), 0.025, 10.0), (deg_of(2.5), 0.025, 10.0)]),
    (33, [(deg_of(-1.0), 0.015, 10.0), (deg_of(4.0), 0.04, -15.0)]),
    (17, [(30.0, 0.05, 20.0)]),
]:
    h = np.deg2rad(160) * R_SCALP * 100 / (n_elec - 1)
    v = potentials(n_elec, sources)
    c = laplacian(v, h)
    cases.append(dict(n_elec=n_elec, sources=[dict(deg=float(d), depth=dep, amp=a) for d, dep, a in sources],
                      spacing_cm=h, v_avg=v.tolist(), csd=[None if np.isnan(x) else float(x) for x in c]))
    print(n_elec, len(sources), "peak uV", round(float(np.abs(v).max()), 3), "peak CSD", round(float(np.nanmax(np.abs(c))), 4))

OUT.write_text(json.dumps(dict(cases=cases)))
print("wrote", OUT)
