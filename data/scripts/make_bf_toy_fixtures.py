"""Reference values for the toy beamformer demo on source/beamformers (src/lib/dsp/bfToy.ts).

The toy head of the "The inverse problem" page: 61 radial dipoles on an arc 2 cm below the scalp and
32 electrodes on the scalp arc, leadfield from mne.make_forward_dipole with
mne.make_sphere_model(head_radius=0.09), average reference, uV per nA.m. Two active sources with
correlation rho plus white electrode noise give the exact data covariance; NumPy computes the
unit-gain LCMV weights C^-1 g / (g' C^-1 g), the fixed weights g / (g' g), their beam patterns and the
parts of the output variance, and the source time courses of the demo.

Run with MNE-Python 1.13 from the repository root:
    python data/scripts/make_bf_toy_fixtures.py
Writes src/lib/dsp/__tests__/fixtures/bf_toy.json, checked by bfToy.test.ts.
"""
import json
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("error")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "bf_toy.json"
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
L = toy_leadfield(32, 0.07 * u, u)


def data_cov(t, s, a1, a2, rho, sigma):
    g1, g2 = L[:, t], L[:, s]
    return (a1**2 * np.outer(g1, g1) + a2**2 * np.outer(g2, g2)
            + rho * a1 * a2 * (np.outer(g1, g2) + np.outer(g2, g1)) + sigma**2 * np.eye(len(g1)))


def parts(w, t, s, a1, a2, rho, sigma):
    gain1, gain2 = w @ L[:, t], w @ L[:, s]
    p = dict(gain1=gain1, gain2=gain2, target=(a1 * gain1) ** 2, second=(a2 * gain2) ** 2,
             cross=2 * rho * a1 * a2 * gain1 * gain2, noise=sigma**2 * w @ w)
    p["total"] = p["target"] + p["second"] + p["cross"] + p["noise"]
    return {k: float(v) for k, v in p.items()}


cases = []
for t, s, a1, a2, rho, sigma in [
    (25, 35, 10.0, 20.0, 0.0, 0.5),   # the demo's default
    (25, 35, 10.0, 20.0, 0.5, 0.5),
    (25, 35, 10.0, 20.0, 0.9, 0.5),
    (25, 35, 10.0, 20.0, 0.99, 0.5),
    (30, 12, 10.0, 40.0, 0.0, 0.5),
    (40, 44, 10.0, 20.0, -0.6, 1.0),
]:
    C = data_cov(t, s, a1, a2, rho, sigma)
    g = L[:, t]
    x = np.linalg.solve(C, g)
    w_lcmv = x / (g @ x)
    w_fixed = g / (g @ g)
    cases.append(dict(
        target=t, second=s, a1=a1, a2=a2, rho=rho, sigma=sigma,
        w_lcmv=w_lcmv.tolist(), w_fixed=w_fixed.tolist(),
        pattern_lcmv=(w_lcmv @ L).tolist(), pattern_fixed=(w_fixed @ L).tolist(),
        out_lcmv=parts(w_lcmv, t, s, a1, a2, rho, sigma), out_fixed=parts(w_fixed, t, s, a1, a2, rho, sigma),
    ))


def time_courses(n, fs, rho):
    t = np.arange(n) / fs
    dur = n / fs
    bump = lambda c, w: np.exp(-0.5 * ((t - c) / w) ** 2)  # noqa: E731
    raw1 = -bump(0.3 * dur, 0.05 * dur) + 0.8 * bump(0.55 * dur, 0.08 * dur)
    raw2 = np.sin(2 * np.pi * 11 * t + 0.4) * (0.6 + 0.4 * np.cos(2 * np.pi * 0.7 * t))
    unit = lambda x: x / np.sqrt(np.mean(x**2))  # noqa: E731
    s1 = unit(raw1 - raw1.mean())
    z0 = raw2 - raw2.mean()
    z = unit(z0 - (z0 @ s1) / (s1 @ s1) * s1)
    return s1, rho * s1 + np.sqrt(1 - rho**2) * z


s1, s2 = time_courses(250, 250.0, 0.7)
fixture = dict(L=L.tolist(), cases=cases, tc=dict(n=250, fs=250.0, rho=0.7, s1=s1.tolist(), s2=s2.tolist()))
OUT.write_text(json.dumps(fixture))
for c in cases:
    print(c["target"], c["second"], c["rho"], "LCMV", {k: round(v, 3) for k, v in c["out_lcmv"].items()})
    print("   fixed", {k: round(v, 3) for k, v in c["out_fixed"].items()})
