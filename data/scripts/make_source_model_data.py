"""Template source model for the Source localization pages.

Builds, from MNE-Python's copy of the FreeSurfer fsaverage template:

  public/data/src_mesh.{json,bin}      ico-4 cortical source space (5124 vertices) for display:
                                       source (white-surface) positions, pial and inflated positions,
                                       normals, triangles, sulcal depth, Desikan-Killiany labels,
                                       the ico-3 subset, a scalp surface and the 10-10 electrodes.
  public/data/src_lf_fixed.{json,bin}  EEG leadfield, 86 electrodes x 5124 sources, orientation fixed
                                       normal to the cortex (3-layer BEM).
  public/data/src_lf_free.{json,bin}   EEG leadfield, 86 electrodes x 1284 ico-3 sources x 3 (x, y, z).
  src/lib/dsp/__tests__/fixtures/inverse_mne.json
                                       MNE-Python results (MNE, dSPM, sLORETA, eLORETA, LCMV) used by
                                       the vitest suite of src/lib/dsp/inverse.ts.

Units: positions in metres, in fsaverage MRI (FreeSurfer surface RAS) coordinates: +x right,
+y anterior, +z superior. Leadfields in µV per nA·m (= 1e-3 V/(A·m)), reference-free (potential
relative to infinity, as MNE computes it); re-reference after choosing the electrodes.

Licence: fsaverage is part of FreeSurfer (Fischl et al., 1999), distributed by MGH under the
FreeSurfer Software License (public/data/LICENSE-FreeSurfer.txt). The files written here are
modified (resampled, decimated) versions of fsaverage surfaces and labels.

Usage:  python data/scripts/make_source_model_data.py   (MNE >= 1.13; downloads fsaverage, ~240 MB)
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures"

# 10-10 positions (Oostenveld & Praamstra, 2001), the first 86 entries of MNE's 10-05 montage.
TEN_TEN = [
    "Fp1", "Fpz", "Fp2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFz", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POz", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "Oz", "O2", "I1", "Iz", "I2",
]
MONTAGES = {
    # International 10-20 system (modern names T7/T8/P7/P8 for T3/T4/T5/T6).
    "19": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
           "P7", "P3", "Pz", "P4", "P8", "O1", "O2"],
    # A common 32-channel cap (actiCAP / easycap standard 32 layout).
    "32": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz",
           "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8",
           "PO9", "O1", "Oz", "O2", "PO10"],
    # The 30 scalp sites of ERP CORE (Kappenman et al., 2021).
    "erpcore": ["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz",
                "Pz", "CPz", "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8",
                "P10", "PO8", "PO4", "O2"],
    # The 64 channels of the EEG Motor Movement/Imagery Dataset (Schalk et al., 2004).
    "64": ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
           "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz",
           "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FT8", "T7",
           "T8", "T9", "T10", "TP7", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
           "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz"],
}
MONTAGES["all"] = list(TEN_TEN)
UNIT = 1e-3  # V/(A·m) -> µV/(nA·m)


def write_f32(name, blocks, meta):
    """Concatenate float32/int32/uint8 blocks into name.bin; record offsets in meta['blocks']."""
    meta["blocks"] = {}
    parts, off = [], 0
    for key, arr in blocks.items():
        a = np.ascontiguousarray(arr)
        if a.dtype.kind == "f":
            a = a.astype("<f4")
            dt = "float32"
        elif a.dtype.kind in "iu" and a.dtype.itemsize == 1:
            a = a.astype("u1")
            dt = "uint8"
        else:
            a = a.astype("<i4")
            dt = "int32"
        pad = (-off) % 4
        if pad:
            parts.append(b"\0" * pad)
            off += pad
        meta["blocks"][key] = {"dtype": dt, "offset": off, "shape": list(a.shape)}
        parts.append(a.tobytes())
        off += a.nbytes
    (OUT / f"{name}.bin").write_bytes(b"".join(parts))
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
    print(f"  {name}.bin {off / 1e6:.2f} MB")


def fit_sphere(pts):
    """Least-squares sphere through points: returns centre, radius."""
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    c = x[:3]
    return c, float(np.sqrt(x[3] + c @ c))


def main():
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")

    src4 = mne.setup_source_space("fsaverage", spacing="ico4", subjects_dir=subjects_dir,
                                  add_dist=False, verbose=False)
    src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir,
                                  add_dist=False, verbose=False)

    # --- electrodes -------------------------------------------------------------------------
    montage = mne.channels.make_standard_montage("colin27_1005")
    info = mne.create_info(TEN_TEN, 1000.0, "eeg")
    info.set_montage(montage)

    fwd4 = mne.make_forward_solution(info, trans=trans, src=src4, bem=bem, eeg=True, meg=False,
                                     mindist=0.0, verbose=False)
    fwd3 = mne.make_forward_solution(info, trans=trans, src=src3, bem=bem, eeg=True, meg=False,
                                     mindist=0.0, verbose=False)
    for f, s, n in ((fwd4, src4, 5124), (fwd3, src3, 1284)):
        assert f["nsource"] == n, f"sources dropped: {f['nsource']} != {n}"
    head_to_mri = trans["trans"]  # fsaverage-trans.fif maps head -> MRI
    el_head = np.array([ch["loc"][:3] for ch in fwd4["info"]["chs"]])
    el = mne.transforms.apply_trans(head_to_mri, el_head)
    mont_pos = montage.get_positions()["ch_pos"]
    dev = np.abs(el - np.array([mont_pos[n] for n in TEN_TEN])).max()
    print(f"  electrode MRI positions vs montage: max deviation {dev * 1e3:.3f} mm")
    centre, radius = fit_sphere(el)
    u = el - centre
    u /= np.linalg.norm(u, axis=1, keepdims=True)

    # --- fixed leadfield (normal orientation) -------------------------------------------------
    fwd4_fixed = mne.convert_forward_solution(fwd4, surf_ori=True, force_fixed=True, use_cps=True,
                                              verbose=False)
    G4 = fwd4_fixed["sol"]["data"] * UNIT  # (86, 5124)
    # --- free leadfield at ico-3, rotated from head to MRI coordinates ------------------------
    G3h = fwd3["sol"]["data"].reshape(len(TEN_TEN), -1, 3) * UNIT  # x, y, z in head coordinates
    R = trans["trans"][:3, :3]  # head -> MRI rotation; q_mri = R q_head, L_mri = L_head R^T
    G3 = np.einsum("cvj,kj->cvk", G3h, R)

    # --- mesh -------------------------------------------------------------------------------
    verts, tris, pial, infl, sulc, hemi, nrm = [], [], [], [], [], [], []
    labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir,
                                        verbose=False)
    label_names = sorted({lab.name.rsplit("-", 1)[0] for lab in labels if "unknown" not in lab.name})
    label_idx = []
    offset = 0
    surf = {h: {k: mne.read_surface(fs_dir / "surf" / f"{h}.{k}")[0] / 1000.0
                for k in ("pial", "inflated")} for h in ("lh", "rh")}
    # Shift the inflated hemispheres apart so that the medial walls do not intersect.
    gap = 0.004
    surf["lh"]["inflated"][:, 0] -= surf["lh"]["inflated"][:, 0].max() + gap / 2
    surf["rh"]["inflated"][:, 0] -= surf["rh"]["inflated"][:, 0].min() - gap / 2
    for hi, (s, h) in enumerate(zip(src4, ("lh", "rh"))):
        vno = s["vertno"]
        remap = -np.ones(s["np"], int)
        remap[vno] = np.arange(len(vno)) + offset
        t = remap[s["use_tris"]]
        assert (t >= 0).all()
        tris.append(t)
        verts.append(s["rr"][vno])
        nrm.append(s["nn"][vno])
        pial.append(surf[h]["pial"][vno])
        infl.append(surf[h]["inflated"][vno])
        sulc.append(mne.surface.read_curvature(fs_dir / "surf" / f"{h}.sulc", binary=False)[vno])
        hemi.append(np.full(len(vno), hi))
        li = -np.ones(len(vno), int)
        for lab in labels:
            if lab.hemi != h or "unknown" in lab.name:
                continue
            li[np.isin(vno, lab.vertices)] = label_names.index(lab.name.rsplit("-", 1)[0])
        label_idx.append(li)
        offset += len(vno)
    verts, tris, pial, infl = map(np.concatenate, (verts, tris, pial, infl))
    sulc, hemi, nrm, label_idx = map(np.concatenate, (sulc, hemi, nrm, label_idx))
    # The fixed leadfield must use exactly these normals (no cortical-patch statistics: add_dist=False).
    assert np.allclose(fwd4_fixed["source_nn"], mne.transforms.apply_trans(np.linalg.inv(head_to_mri), nrm, move=False),
                       atol=1e-5)
    colours = {}
    for lab in labels:
        nm = lab.name.rsplit("-", 1)[0]
        if nm in label_names:
            colours[nm] = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in lab.color[:3])

    # ico-3 sources as indices into the ico-4 list (the subdivisions nest).
    ico3 = []
    offset = 0
    for s3, s4 in zip(src3, src4):
        pos = np.searchsorted(s4["vertno"], s3["vertno"])
        assert np.array_equal(s4["vertno"][pos], s3["vertno"]), "ico-3 is not a subset of ico-4"
        ico3.append(pos + offset)
        offset += len(s4["vertno"])
    ico3 = np.concatenate(ico3)
    assert np.allclose(G4[:, ico3], np.einsum("cvk,vk->cv", G3,
                                               nrm[ico3]), rtol=1e-4, atol=1e-6 * np.abs(G4).max())

    # Scalp: the outer-skin surface of the 3-layer BEM (2562 vertices, 5120 triangles).
    skin = [s for s in mne.read_bem_surfaces(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem.fif",
                                             verbose=False) if s["id"] == 4][0]

    meta = {
        "about": "fsaverage ico-4 cortical source space, scalp and 10-10 electrodes (see data/scripts/make_source_model_data.py)",
        "coords": "metres, fsaverage MRI (FreeSurfer surface RAS) coordinates: +x right, +y anterior, +z superior",
        "n_vertices": int(len(verts)),
        "n_vertices_lh": int(len(src4[0]["vertno"])),
        "n_ico3": int(len(ico3)),
        "fs_vertno": [src4[0]["vertno"].tolist(), src4[1]["vertno"].tolist()],
        "label_names": label_names,
        "label_colors": [colours[n] for n in label_names],
        "electrodes": {
            "names": TEN_TEN,
            "sphere_centre": centre.round(6).tolist(),
            "sphere_radius": round(radius, 6),
        },
        "montages": MONTAGES,
        "licence": "Derived from FreeSurfer's fsaverage (Fischl et al., 1999) under the FreeSurfer Software License; modified (resampled and decimated). See LICENSE-FreeSurfer.txt.",
        "attribution": "fsaverage template, FreeSurfer (Fischl et al., 1999), via MNE-Python",
    }
    write_f32("src_mesh", {
        "pos": verts, "pial": pial, "inflated": infl, "normals": nrm, "tris": tris,
        "sulc": sulc, "hemi": hemi.astype("u1"), "label": label_idx,
        "ico3": ico3, "scalp_pos": skin["rr"], "scalp_tris": skin["tris"],
        "electrodes": el, "electrodes_u": u,
    }, meta)

    lf_meta = {
        "about": "EEG leadfield, fsaverage 3-layer BEM (conductivities 0.3, 0.006, 0.3 S/m), fixed orientation normal to the cortex",
        "units": "µV per nA·m (1e-3 V/(A·m)); reference-free (re-reference after picking electrodes)",
        "channels": TEN_TEN,
        "n_sources": int(G4.shape[1]),
        "bem_conductivity": [0.3, 0.006, 0.3],
    }
    write_f32("src_lf_fixed", {"G": G4}, lf_meta)
    lf_meta = dict(lf_meta)
    lf_meta["about"] = "EEG leadfield, fsaverage 3-layer BEM, ico-3 sources (indices: src_mesh ico3), free orientation; G[c, v, k] for k = x, y, z in MRI coordinates"
    lf_meta["n_sources"] = int(G3.shape[1])
    write_f32("src_lf_free", {"G": G3}, lf_meta)

    make_fixtures(fwd4_fixed, G4, ico3, info)


def make_fixtures(fwd_fixed, G4, ico3, info_all):
    """MNE inverse results on the ERP CORE montage at the ico-3 sources (fixed orientation)."""
    chans = MONTAGES["erpcore"]
    ci = [TEN_TEN.index(c) for c in chans]
    G = G4[np.ix_(ci, ico3)].astype(np.float32).astype(np.float64)  # what the browser will read
    n = len(chans)
    P = np.eye(n) - 1.0 / n
    Gp = P @ G  # the browser applies the average reference to the forward (see inverse.ts)

    rng = np.random.default_rng(7)
    # Noise covariance: white sensor noise plus spatially coloured background from random sources.
    A = Gp[:, rng.choice(G.shape[1], 40, replace=False)] * rng.normal(0, 3.0, 40)
    C = A @ A.T + np.diag(rng.uniform(1.0, 3.0, n))
    C = P @ C @ P
    # Data: one source plus noise; and a data covariance for LCMV.
    src = 900
    x = Gp[:, src] * 20.0 + P @ rng.normal(0, 1.0, n)
    T = 400
    s = np.sin(2 * np.pi * 10 * np.arange(T) / 200.0) * 15.0
    X = np.outer(Gp[:, src], s) + np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ rng.normal(0, 1, (n, T))
    X = P @ X
    Cd = X @ X.T / T

    info = mne.create_info(chans, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))
    info = mne.io.RawArray(np.zeros((n, 1)), info, verbose=False).set_eeg_reference(
        projection=True, verbose=False).info
    fwd = mne.pick_channels_forward(fwd_fixed, chans, ordered=True, verbose=False)
    fwd = mne.forward.restrict_forward_to_stc(
        fwd, mne.SourceEstimate(np.zeros((len(ico3), 1)),
                                [fwd["src"][0]["vertno"][ico3[ico3 < 2562]],
                                 fwd["src"][1]["vertno"][ico3[ico3 >= 2562] - 2562]], 0, 1),
        on_missing="raise")
    fwd["sol"]["data"] = Gp.copy()  # average-referenced forward, in µV/(nA·m)
    rank = {"eeg": n - 1}
    noise_cov = mne.Covariance(C, chans, [], [], 1)
    data_cov = mne.Covariance(Cd, chans, [], [], T)
    evoked = mne.EvokedArray(x[:, None], info, tmin=0, nave=1, verbose=False)
    lambda2 = 1.0 / 9.0
    out = {"channels": chans, "ico3_indices": ico3.tolist(), "noise_cov": C.tolist(),
           "data": x.tolist(), "data_cov": Cd.tolist(), "lambda2": lambda2, "src_true": src}
    for depth_key, depth in (("nodepth", None),
                             ("depth", dict(exp=0.8, limit=10.0, allow_fixed_depth=True))):
        inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, depth=depth,
                                                     fixed=True, rank=rank, verbose=False)
        for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
            if method == "eLORETA" and depth_key == "depth":
                continue  # eLORETA ignores the depth prior
            stc = mne.minimum_norm.apply_inverse(
                evoked, inv, lambda2, method, method_params=dict(eps=1e-8, max_iter=200)
                if method == "eLORETA" else None, verbose=False)
            out[f"{method}_{depth_key}"] = stc.data[:, 0].tolist()
    for wn in ("unit-noise-gain", None):
        filt = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=0.05, noise_cov=noise_cov,
                                        weight_norm=wn, rank=rank, verbose=False)
        stc = mne.beamformer.apply_lcmv(evoked, filt, verbose=False)
        out[f"LCMV_{wn or 'unit-gain'}"] = stc.data[:, 0].tolist()
    # Resolution (point-spread) of the depth-weighted MNE for the true source.
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0,
                                                 depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True),
                                                 fixed=True, rank=rank, verbose=False)
    Rm = mne.minimum_norm.make_inverse_resolution_matrix(fwd, inv, method="MNE", lambda2=lambda2,
                                                         verbose=False)
    out["resolution_MNE_depth_col_true"] = Rm[:, src].tolist()
    out["resolution_MNE_depth_row_true"] = Rm[src, :].tolist()
    FIX.mkdir(parents=True, exist_ok=True)

    def rnd(v):
        if isinstance(v, list):
            return [rnd(a) for a in v]
        return float(f"{v:.9g}") if isinstance(v, float) else v

    (FIX / "inverse_mne.json").write_text(json.dumps({k: rnd(v) for k, v in out.items()}) + "\n")
    print(f"  fixture {(FIX / 'inverse_mne.json').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
