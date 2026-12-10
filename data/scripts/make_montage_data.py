"""Electrode positions of the 10-5 system on the fsaverage head, for the design-recording/montages page.

MNE's "colin27_1005" montage (called "standard_1005" before MNE 1.13) holds the 345 positions of the
10-5 system (Oostenveld & Praamstra, 2001) on the template head that the source pages use (fsaverage
MRI coordinates). For each position we store:
  * pos_mm: position (mm, fsaverage MRI coordinates: +x right, +y anterior, +z superior);
  * u:      unit vector from the centre of the sphere fitted to the 86 10-10 positions (the same
            centre as src_mesh.json, data/scripts/make_source_model_data.py), used to place the
            electrodes on the spherical head model of the spatial-sampling demo.
Two denser montages are added, built here because the 10-5 system defines positions, not caps:
  * 'e128', 'e256': the 86 10-10 positions plus 10-5 positions added one at a time, each time the
    one farthest (on the sphere) from all positions already chosen (farthest-point sampling),
    among positions no lower than the lowest 10-10 position. They are evenly spread, like
    geodesic nets, but they are not any manufacturer's layout.

Test fixture (src/lib/dsp/__tests__/fixtures/montage_mne.json): a dipole in a four-shell sphere
(mne.make_sphere_model(r0=(0, 0, 0), head_radius=0.09)), its potential at all 345 positions
(electrodes at 9 cm along u) from mne.make_forward_dipole, and, for the 19- and 32-channel montages,
the potential at the other positions interpolated by Evoked.interpolate_bads (spherical splines,
origin at the sphere centre), which the browser code must reproduce.

Run from the repository root:

    python data/scripts/make_montage_data.py
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_source_model_data import MONTAGES, TEN_TEN, fit_sphere  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data" / "montage_1005.json"
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "montage_mne.json"
HEAD_R = 0.09


def farthest_points(u, start, candidates, n):
    chosen = list(start)
    d = np.min(np.arccos(np.clip(u[candidates] @ u[chosen].T, -1, 1)), axis=1)
    while len(chosen) < n:
        k = int(np.argmax(d))
        chosen.append(int(candidates[k]))
        d = np.minimum(d, np.arccos(np.clip(u[candidates] @ u[candidates[k]], -1, 1)))
    return chosen


def main():
    mne.set_log_level("error")
    mont = mne.channels.make_standard_montage("colin27_1005")
    pos = mont.get_positions()["ch_pos"]
    names = list(pos)
    assert names[:86] == TEN_TEN, "the first 86 positions should be the 10-10 system"
    P = np.array([pos[n] for n in names])
    centre, radius = fit_sphere(P[:86])
    u = P - centre
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    cz = u[names.index("Cz")]
    theta = np.degrees(np.arccos(np.clip(u @ cz, -1, 1)))
    lowest = theta[:86].max()
    cand = np.array([i for i in range(86, len(names)) if theta[i] <= lowest + 1e-9])
    e256 = farthest_points(u, range(86), cand, 256)
    e128 = e256[:128]
    ring = ["Fp1", "Fp2", "F7", "F8", "T7", "T8", "P7", "P8", "O1", "O2"]
    eval_max = float(min(theta[names.index(n)] for n in ring))
    out = {
        "about": "10-5 electrode positions (Oostenveld & Praamstra, 2001) of MNE's colin27_1005 montage, "
                 "fsaverage MRI coordinates; see data/scripts/make_montage_data.py",
        "names": names,
        "pos_mm": [[round(float(v) * 1000, 2) for v in p] for p in P],
        "u": [[round(float(v), 9) for v in p] for p in u],
        "sphere_centre_mm": [round(float(v) * 1000, 3) for v in centre],
        "sphere_radius_mm": round(radius * 1000, 3),
        "theta_from_cz_deg": [round(float(t), 2) for t in theta],
        "eval_max_theta_deg": round(eval_max, 3),
        "eval_note": "positions at most this far from Cz (the lowest electrode of the 10-20 ring Fp1-F7-T7-P7-O1 "
                     "and its mirror) are inside the coverage of every montage; errors are computed there",
        "montages": {"e128": [names[i] for i in e128], "e256": [names[i] for i in e256]},
    }
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} kB); 10-20 ring at >= {eval_max:.1f} deg from Cz, "
          f"lowest 10-10 at {lowest:.1f} deg")

    # ---- fixture: sphere-model potentials and MNE spline interpolation -----------------------
    el = u * HEAD_R
    info = mne.create_info(names, 1000.0, "eeg")
    dig = mne.channels.make_dig_montage(ch_pos=dict(zip(names, el)), coord_frame="head")
    info.set_montage(dig)
    sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=HEAD_R)
    rdip = 0.06 * cz + 0.012 * u[names.index("C3")]
    rdip = 0.065 * rdip / np.linalg.norm(rdip)
    ori = rdip / np.linalg.norm(rdip)
    dip = mne.Dipole([0.0], [rdip], [10e-9], [ori], [100.0])
    fwd, _ = mne.make_forward_dipole(dip, sphere, info, trans=None)
    v = fwd["sol"]["data"][:, 0] * 10e-9  # V for 10 nA·m
    fix = {"dipole_pos_m": rdip.tolist(), "dipole_ori": ori.tolist(), "moment_nAm": 10.0,
           "true_uV": (v * 1e6).tolist(), "interp": {}}
    for m in ("19", "32"):
        ev = mne.EvokedArray(v[:, None].copy(), info.copy(), tmin=0.0)
        ev.info["bads"] = [n for n in names if n not in MONTAGES[m]]
        ev.interpolate_bads(reset_bads=True, origin=(0.0, 0.0, 0.0))
        fix["interp"][m] = (ev.data[:, 0] * 1e6).tolist()
    FIX.write_text(json.dumps(fix, separators=(",", ":"), allow_nan=False))
    print(f"wrote {FIX} ({FIX.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
