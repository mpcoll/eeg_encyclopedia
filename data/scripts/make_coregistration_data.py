"""Electrode-position errors and source localization (page: Electrode positions and coregistration).

The browser demo (src/lib/dsp/coregError.ts) simulates a misplaced electrode cap with a four-shell
sphere fitted to the template's electrodes, used both to simulate and to invert the data, so that
the only error is the electrode positions. This script

  1. checks that model against MNE-Python (mne.make_sphere_model + mne.make_forward_dipole) and
     writes src/lib/dsp/__tests__/fixtures/coreg_mne.json for the vitest suite;
  2. repeats the whole-cortex analysis with MNE's own inverse (apply_inverse) for the sphere and
     with the template's three-layer BEM (fsaverage-5120-5120-5120-bem-sol.fif), electrodes
     moved the same way and re-projected onto the scalp by MNE, and writes the summary to
     public/data/src_coreg_check.json (derived from fsaverage: FreeSurfer licence, see
     public/data/LICENSE-FreeSurfer.txt).

Cap errors: rotations of every electrode about the fitted sphere's centre ('backward': the vertex
electrode moves d mm toward the inion; 'right': toward the right ear; 'twist': the nasion electrode
moves d mm to the left), or independent random displacements along the scalp ('jitter', SD d mm in
each of the two tangent directions, the same pseudo-random numbers as the browser: mulberry32 +
Box-Muller, seed 1). Inverse: fixed orientation, identity noise covariance, average reference,
lambda2 = 1/9, depth weighting exponent 0.8 (limit 10).

Usage:  python data/scripts/make_coregistration_data.py   (MNE >= 1.13; fsaverage is downloaded by
        mne.datasets.fetch_fsaverage if needed)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures"
UNIT = 1e-3  # V/(A·m) -> µV/(nA·m)
MONTAGE = "64"
LAMBDA2 = 1.0 / 9.0
CONDITIONS = [("backward", 5), ("backward", 10), ("backward", 20), ("right", 5), ("right", 10),
              ("right", 20), ("twist", 5), ("twist", 10), ("twist", 20), ("jitter", 5),
              ("jitter", 10)]
METHODS = ("sLORETA", "dSPM")


def load_mesh():
    meta = json.loads((OUT / "src_mesh.json").read_text())
    buf = (OUT / "src_mesh.bin").read_bytes()

    def blk(name):
        s = meta["blocks"][name]
        dt = {"float32": "<f4", "int32": "<i4", "uint8": "u1"}[s["dtype"]]
        n = int(np.prod(s["shape"]))
        return np.frombuffer(buf, dt, n, s["offset"]).reshape(s["shape"]).astype(np.float64)

    return meta, blk


# --- the browser's pseudo-random numbers (src/lib/dsp/random.ts) ---------------------------------
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return nxt


def gaussian(rand):
    spare = [None]

    def g():
        if spare[0] is not None:
            s, spare[0] = spare[0], None
            return s
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = math.sqrt(-2 * math.log(u))
        spare[0] = r * math.sin(2 * math.pi * v)
        return r * math.cos(2 * math.pi * v)

    return g


def cap_rotation(kind, d, R):
    t = d / R
    c, s = math.cos(t), math.sin(t)
    if kind == "backward":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if kind == "right":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def displace(u, kind, d, R, seed=1):
    """Same as displaceElectrodes() in coregError.ts (d in metres)."""
    if kind != "jitter":
        return u @ cap_rotation(kind, d, R).T
    g = gaussian(mulberry32(seed))
    out = []
    for v in u:
        e1 = np.array([-v[1], v[0], 0.0])
        n = np.hypot(e1[0], e1[1])
        e1 = np.array([1.0, 0, 0]) if n < 1e-9 else e1 / n
        e2 = np.cross(v, e1)
        a, b = g() * d, g() * d
        w = v * R + a * e1 + b * e2
        out.append(w / np.linalg.norm(w))
    return np.array(out)


def info_from(names, pos_head):
    info = mne.create_info(names, 1000.0, "eeg")
    mont = mne.channels.make_dig_montage(ch_pos=dict(zip(names, pos_head)), coord_frame="head")
    info.set_montage(mont, verbose=False)
    return mne.io.RawArray(np.zeros((len(names), 1)), info, verbose=False).set_eeg_reference(
        projection=True, verbose=False).info


def fixed(fwd):
    return mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True,
                                        verbose=False)


def whole_cortex(fwd0, fwds, info0, ico3, pos):
    """Peak shift and PLE over the ico-3 sources, for each method and each displaced forward."""
    n = len(info0["ch_names"])
    cov = mne.Covariance(np.eye(n), info0["ch_names"], [], [], 1)
    depth = dict(exp=0.8, limit=10.0, allow_fixed_depth=True)
    inv = mne.minimum_norm.make_inverse_operator(info0, fwd0, cov, loose=0.0, fixed=True, depth=depth,
                                                 rank={"eeg": n - 1}, verbose=False)
    res = {}
    for method in METHODS:
        def peaks(G):
            ev = mne.EvokedArray(G[:, ico3], info0, tmin=0, nave=1, verbose=False)
            stc = mne.minimum_norm.apply_inverse(ev, inv, LAMBDA2, method, verbose=False)
            return np.abs(stc.data).argmax(0)

        p0 = peaks(fwd0["sol"]["data"])
        ple0 = np.linalg.norm(pos[p0] - pos[ico3], axis=1)
        res[method] = {"ple0_mean_mm": round(float(np.mean(ple0)) * 1e3, 2),
                       "ple0_median_mm": round(float(np.median(ple0)) * 1e3, 2)}
        for key, f in fwds.items():
            p = peaks(f["sol"]["data"])
            shift = np.linalg.norm(pos[p] - pos[p0], axis=1)
            ple = np.linalg.norm(pos[p] - pos[ico3], axis=1)
            res[method][key] = {
                "moved_pct": round(float(np.mean(p != p0)) * 100, 1),
                "shift_mean_mm": round(float(np.mean(shift)) * 1e3, 2),
                "shift_p90_mm": round(float(np.percentile(shift, 90)) * 1e3, 2),
                "ple_mean_mm": round(float(np.mean(ple)) * 1e3, 2),
            }
    return res


def main():
    mne.set_log_level("error")
    meta, blk = load_mesh()
    c = np.array(meta["electrodes"]["sphere_centre"])
    R = meta["electrodes"]["sphere_radius"]
    names_all = meta["electrodes"]["names"]
    names = meta["montages"][MONTAGE]
    idx = [names_all.index(nm) for nm in names]
    u = blk("electrodes_u")[idx]
    el_mri = blk("electrodes")[idx]
    pos = blk("pos")
    nrm = blk("normals")
    ico3 = blk("ico3").astype(int)

    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
    mri_to_head = np.linalg.inv(trans["trans"])
    src = mne.setup_source_space("fsaverage", spacing="ico4", subjects_dir=subjects_dir,
                                 add_dist=False, verbose=False)
    sphere = mne.make_sphere_model(r0=c, head_radius=R, verbose=False)

    # 1. Fixture: sphere gains for a few sources, template and displaced positions -------------
    sel = [0, 700, 1500, 2561, 2562, 3300, 4100, 5123]
    fixture = {"montage": MONTAGE, "channels": names, "sources": sel, "centre": c.tolist(),
               "radius": R, "cases": []}
    for kind, d in (("none", 0), ("backward", 10), ("right", 15), ("twist", 10), ("jitter", 5)):
        ud = u if kind == "none" else displace(u, kind, d * 1e-3, R)
        dip = mne.Dipole(np.zeros(len(sel)), pos[sel], np.ones(len(sel)), nrm[sel], np.ones(len(sel)))
        info = info_from(names, c + R * ud)  # trans=None: head = MRI coordinates here
        fwd, _ = mne.make_forward_dipole(dip, sphere, info, trans=None, verbose=False)
        G = fwd["sol"]["data"] * UNIT
        G -= G.mean(0, keepdims=True)
        fixture["cases"].append({"kind": kind, "d_mm": d, "u": ud.round(10).tolist(),
                                 "G": G.round(12).tolist()})
    FIX.mkdir(parents=True, exist_ok=True)

    # 2. Whole cortex: sphere with MNE's inverse, then the BEM -------------------------------
    keys = [f"{k}_{d}" for k, d in CONDITIONS]
    uds = {key: displace(u, k, d * 1e-3, R) for key, (k, d) in zip(keys, CONDITIONS)}
    err_mm = {key: round(float(np.mean(np.arccos(np.clip((u * ud).sum(1), -1, 1)) * R)) * 1e3, 2)
              for key, ud in uds.items()}

    info0 = info_from(names, c + R * u)
    fwd0 = fixed(mne.make_forward_solution(info0, trans=None, src=src, bem=sphere, eeg=True,
                                           meg=False, mindist=0.0, verbose=False))
    assert fwd0["nsource"] == 5124
    fwds = {key: fixed(mne.make_forward_solution(info_from(names, c + R * ud), trans=None, src=src,
                                                 bem=sphere, eeg=True, meg=False, mindist=0.0,
                                                 verbose=False)) for key, ud in uds.items()}
    sph = whole_cortex(fwd0, fwds, info0, ico3, pos)
    print("sphere:", json.dumps(sph, indent=1))
    fixture["whole_cortex_sphere"] = sph
    (FIX / "coreg_mne.json").write_text(json.dumps(fixture) + "\n")

    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

    def bem_fwd(el):
        # Electrodes on the template scalp, rotated about the sphere centre with the cap;
        # MNE projects EEG electrodes onto the outer BEM surface.
        info = info_from(names, mne.transforms.apply_trans(mri_to_head, el))
        f = fixed(mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True,
                                            meg=False, mindist=0.0, verbose=False))
        assert f["nsource"] == 5124
        return info, f

    info_b, fwd_b0 = bem_fwd(el_mri)
    fwd_bs = {}
    for key, ud in uds.items():
        # Move each scalp electrode by the same rotation / displacement as its sphere direction.
        k = key.split("_")[0]
        d = float(key.split("_")[1]) * 1e-3
        if k == "jitter":  # same distance from the centre, new direction
            el = c + ud * np.linalg.norm(el_mri - c, axis=1, keepdims=True)
        else:
            el = c + (el_mri - c) @ cap_rotation(k, d, R).T
        fwd_bs[key] = bem_fwd(el)[1]
    # The BEM forward is in head coordinates: compare peaks with MRI-coordinate source positions
    # (the source order is the same).
    bemres = whole_cortex(fwd_b0, fwd_bs, info_b, ico3, pos)
    print("bem:", json.dumps(bemres, indent=1))

    out = {
        "about": "Localization error caused by misplaced electrodes, fsaverage template, 64 electrodes, "
                 "noise-free single sources at the 1284 ico-3 vertices; see "
                 "data/scripts/make_coregistration_data.py",
        "montage": MONTAGE, "lambda2": LAMBDA2, "depth": 0.8,
        "conditions": [{"key": key, "kind": k, "d_mm": d, "mean_electrode_error_mm": err_mm[key]}
                       for key, (k, d) in zip(keys, CONDITIONS)],
        "sphere": sph, "bem": bemres,
        "licence": "Derived from FreeSurfer's fsaverage (Fischl et al., 1999) under the FreeSurfer "
                   "Software License. See LICENSE-FreeSurfer.txt.",
        "mne_version": mne.__version__,
    }
    (OUT / "src_coreg_check.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print("wrote", OUT / "src_coreg_check.json")


if __name__ == "__main__":
    main()
