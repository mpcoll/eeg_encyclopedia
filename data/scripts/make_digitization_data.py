"""Head geometry for the Electrode digitization page: public/data/src_dig_head.json.

Everything is in MNE's head coordinate frame (millimetres; +x towards the right preauricular point,
+y towards the nasion, +z up), defined by the template's fiducials:

- the 86 10-10 electrodes used across the site (the names of the shared montage in src_mesh.json),
  from MNE-Python's standard 10-05 template ("standard_1005", renamed "colin27_1005" in MNE 1.13:
  the 10-05 positions of Oostenveld & Praamstra (2001) fitted to the Colin27 head, from FieldTrip's
  template/electrode/standard_1005.elc as distributed with MNE-Python);
- the template's fiducials (nasion, LPA, RPA), which are also those of fsaverage;
- the fsaverage scalp (FreeSurfer, Fischl 1999; bem/fsaverage-head-medium.fif), thinned to one vertex
  per 6-mm voxel, above the level 40 mm below the ears; plus the indices of a face patch (forehead,
  eyes, nose, cheeks) and of 40 head-shape points spread over the head (farthest-point sampling).
  This part is derived from fsaverage, hence the src_ prefix (FreeSurfer licence, see
  public/data/LICENSE-FreeSurfer.txt).

The template electrodes sit within a few millimetres of the fsaverage scalp (median 3.8 mm from the thinned scalp), as the
site's other source pages assume (trans='fsaverage').

The browser simulates digitization sessions from these positions (src/lib/dsp/digitization.ts), with
the site's seeded generator (src/lib/dsp/random.ts); the code panels port that generator to Python,
so both give the same numbers.

Run from the repository root (needs mne.datasets.fetch_fsaverage()):
    python data/scripts/make_digitization_data.py
"""
import json
from pathlib import Path

import mne
import numpy as np
from mne.transforms import apply_trans, get_ras_to_neuromag_trans

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data" / "src_dig_head.json"
VOXEL_MM = 6.0
N_HSP = 40


def voxel_thin(points, size):
    """Keep the point nearest each voxel's centre (deterministic)."""
    keys = np.floor(points / size).astype(int)
    centres = (keys + 0.5) * size
    d = np.linalg.norm(points - centres, axis=1)
    order = np.lexsort((d, keys[:, 2], keys[:, 1], keys[:, 0]))
    k = keys[order]
    first = np.ones(len(order), bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return np.sort(order[first])


def farthest_points(points, n, start):
    idx = [start]
    d = np.linalg.norm(points - points[start], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(points - points[j], axis=1))
    return idx


def main():
    names = json.loads((ROOT / "public" / "data" / "src_mesh.json").read_text())["electrodes"]["names"]
    name = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    pos = mne.channels.make_standard_montage(name).get_positions()  # MRI (fsaverage) coordinates, m
    low = {k.lower(): v for k, v in pos["ch_pos"].items()}
    T = get_ras_to_neuromag_trans(pos["nasion"], pos["lpa"], pos["rpa"])
    elec = apply_trans(T, np.array([low[n.lower()] for n in names])) * 1000.0
    fids = apply_trans(T, np.array([pos["nasion"], pos["lpa"], pos["rpa"]])) * 1000.0

    subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    surf = mne.read_bem_surfaces(subjects_dir / "fsaverage" / "bem" / "fsaverage-head-medium.fif", on_defects="ignore", verbose=False)[0]
    scalp = apply_trans(T, surf["rr"]) * 1000.0
    scalp = scalp[scalp[:, 2] > -40.0]
    scalp = scalp[voxel_thin(scalp, VOXEL_MM)]
    face = np.where((scalp[:, 1] > 50) & (scalp[:, 2] > -45) & (scalp[:, 2] < 70) & (np.abs(scalp[:, 0]) < 70))[0]
    upper = np.where(scalp[:, 2] > -20)[0]
    start = int(upper[np.argmax(scalp[upper, 2])])  # the top of the head
    hsp = upper[farthest_points(scalp[upper], N_HSP, int(np.where(upper == start)[0][0]))]

    from scipy.spatial import cKDTree

    d_el, _ = cKDTree(scalp).query(elec)
    meta = {
        "about": "Template electrodes, fiducials and the fsaverage scalp in MNE's head frame (+x towards RPA, "
        "+y towards the nasion, +z up), millimetres.",
        "electrode_source": f"MNE-Python {mne.__version__} make_standard_montage('{name}'): the 10-05 positions "
        "(Oostenveld & Praamstra, 2001) fitted to the Colin27 head, from FieldTrip's "
        "template/electrode/standard_1005.elc as distributed with MNE-Python.",
        "scalp_source": f"fsaverage bem/fsaverage-head-medium.fif (FreeSurfer; Fischl, 1999), vertices above z = -40 mm, "
        f"one per {VOXEL_MM:g}-mm voxel; face = vertices with y > 50, -45 < z < 70, |x| < 70 mm; hsp = {N_HSP} "
        "farthest-point samples of the vertices above z = -20 mm, starting at the top of the head.",
        "licence": "Scalp derived from fsaverage: FreeSurfer Software License (public/data/LICENSE-FreeSurfer.txt).",
        "units": "mm",
        "electrode_to_scalp_mm_median": round(float(np.median(d_el)), 2),
        "names": names,
        "pos": elec.round(2).tolist(),
        "fiducials": {"nasion": fids[0].round(2).tolist(), "lpa": fids[1].round(2).tolist(), "rpa": fids[2].round(2).tolist()},
        "scalp": scalp.round(2).tolist(),
        "face": face.tolist(),
        "hsp": [int(i) for i in hsp],
    }
    OUT.write_text(json.dumps(meta, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} kB): {len(scalp)} scalp points, {len(face)} face, {len(hsp)} hsp; "
          f"electrode-scalp median {np.median(d_el):.2f} mm")


if __name__ == "__main__":
    main()
