"""Head-model comparison data for the source/head-models page.

For the 1284 ico-3 sources of fsaverage (normal orientation) and the 64-electrode EEGBCI montage
(standard 10-10 positions), computes with MNE-Python:

  - EEG leadfields from 3-layer BEMs that differ only in skull conductivity: brain-to-skull
    conductivity ratios 15, 25, 50 (MNE's default, 0.3/0.006/0.3 S/m) and 80;
  - the leadfield of a 3-shell sphere fitted to the scalp, with the same conductivities as the
    ratio-50 BEM (so that only the geometry differs);
  - equivalent-dipole fits (mne.fit_dipole: free position and orientation, noise-free data)
    of every ico-3 source simulated with a "true" model and fitted with an "assumed" one, as in
    Akalin Acar & Makeig (2013).

Writes public/data/src_headmodels.{json,bin} (float32). Leadfields: µV per nA·m, average
reference over the 64 electrodes. Dipole fits: displacement (fitted − true) in metres, MRI
coordinates, and goodness of fit.

Derived from fsaverage (FreeSurfer, Fischl et al., 1999): see public/data/LICENSE-FreeSurfer.txt.
Run after make_source_model_data.py:  python data/scripts/make_head_model_data.py  (~15 min)
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import os

import numpy as np

from make_source_model_data import MONTAGES, UNIT, fit_sphere

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
CACHE = Path.home() / "mne_data" / "eeg-encyclopedia-headmodels"
RATIOS = [15, 25, 50, 80]
BRAIN = 0.3
PAIRS = [  # (true, assumed)
    ("bem25", "bem80"), ("bem25", "bem15"), ("bem50", "sphere"),
]
FIT_IDX = np.arange(0, 1284, 16)  # dipole fits at every 16th ico-3 source (81): BEM fits take ~25 s each here


def main():
    mne.set_log_level("WARNING")
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
    head_to_mri = trans["trans"]
    chans = MONTAGES["64"]
    info = mne.create_info(chans, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))
    info = mne.io.RawArray(np.zeros((len(chans), 1)), info).set_eeg_reference(projection=True).info
    src = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
    nn_mri = np.concatenate([s["nn"][s["vertno"]] for s in src])
    rr_mri = np.concatenate([s["rr"][s["vertno"]] for s in src])
    CACHE.mkdir(parents=True, exist_ok=True)

    models = {}
    for r in RATIOS:
        f = CACHE / f"fsaverage-bem-ratio{r}-sol.fif"
        if not f.exists():
            surfs = mne.make_bem_model("fsaverage", ico=4, conductivity=(BRAIN, BRAIN / r, BRAIN),
                                       subjects_dir=subjects_dir)
            mne.write_bem_solution(f, mne.make_bem_solution(surfs), overwrite=True)
        models[f"bem{r}"] = mne.read_bem_solution(f)
    # 3-shell sphere: centre and radius fitted to the scalp, inner and outer skull at 0.92 and 0.97 of
    # that radius (MNE's default relative radii, without the CSF shell), so that every source lies
    # inside the brain sphere. Same conductivities as the ratio-50 BEM.
    surfs = mne.read_bem_surfaces(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem.fif")
    by_id = {s["id"]: s["rr"] for s in surfs}  # MRI coordinates
    c_mri, _ = fit_sphere(by_id[4])
    r_scalp = np.linalg.norm(by_id[4] - c_mri, axis=1).mean()
    radii = [0.92 * r_scalp, 0.97 * r_scalp, r_scalp]
    assert np.linalg.norm(rr_mri - c_mri, axis=1).max() < radii[0] - 0.002
    print("sphere centre (MRI, mm)", (c_mri * 1e3).round(1), "radii (mm)", np.round(np.array(radii) * 1e3, 1))

    G = {}
    # MNE 1.13 checks that sources lie inside a sphere model in MRI coordinates against a centre given
    # in head coordinates; to sidestep this, the sphere forward is computed with head = MRI (electrodes
    # moved to MRI coordinates, identity transform).
    info_mri = info.copy()
    for ch in info_mri["chs"]:
        ch["loc"][:3] = mne.transforms.apply_trans(head_to_mri, ch["loc"][:3])
        ch["loc"][3:6] = mne.transforms.apply_trans(head_to_mri, ch["loc"][3:6])
    ident = mne.transforms.Transform("head", "mri", np.eye(4))
    models["sphere"] = mne.make_sphere_model(r0=c_mri, head_radius=r_scalp, relative_radii=[0.92, 0.97, 1.0],
                                             sigmas=[BRAIN, BRAIN / 50, BRAIN])
    for name, bem in models.items():
        cached = CACHE / f"G_{name}.npy"
        if cached.exists():
            G[name] = np.load(cached)
            print(f"  leadfield {name}: median column norm {np.median(np.linalg.norm(G[name], axis=0)):.3f} (cached)")
            continue
        sph = name == "sphere"
        fwd = mne.make_forward_solution(info_mri if sph else info, trans=ident if sph else trans, src=src,
                                        bem=bem, eeg=True, meg=False, mindist=0.0)
        assert fwd["nsource"] == 1284, name
        fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
        g = fwd["sol"]["data"] * UNIT
        G[name] = g - g.mean(0, keepdims=True)  # average reference
        np.save(cached, G[name])
        print(f"  leadfield {name}: median column norm {np.median(np.linalg.norm(G[name], axis=0)):.3f}")

    cov = mne.make_ad_hoc_cov(info)
    fits = {}
    only = os.environ.get("HM_ONLY")  # e.g. "bem25_bem15": fit this pair only, write nothing (parallel helper)
    for true, assumed in PAIRS:
        if only and f"{true}_{assumed}" != only:
            continue
        key = f"{true}_{assumed}"
        f = CACHE / f"fit_{key}_sub16.npz"
        f4 = CACHE / f"fit_{key}_sub4.npz"  # older, denser run: every 4th source (a superset)
        if not f.exists() and f4.exists():
            z4 = np.load(f4)
            np.savez(f, pos=z4["pos"][::4], gof=z4["gof"][::4])
        if not f.exists():
            # 10 nA·m sources; every "time point" is a different source (noise-free).
            data = G[true][:, FIT_IDX] * 10.0 * 1e-6  # µV -> V
            sph = assumed == "sphere"
            evoked = mne.EvokedArray(data, info_mri if sph else info, tmin=0.0, nave=1)
            dip, _ = mne.fit_dipole(evoked, cov, models[assumed], ident if sph else trans, n_jobs=4)
            pos = dip.pos if sph else mne.transforms.apply_trans(head_to_mri, dip.pos)
            np.savez(f, pos=pos, gof=dip.gof)
        z = np.load(f)
        disp = z["pos"] - rr_mri[FIT_IDX]
        err = np.linalg.norm(disp, axis=1) * 1e3
        # Radial component of the displacement, from the centre of the fitted sphere: + = outward.
        r_fit = rr_mri[FIT_IDX]
        radial = np.einsum("ij,ij->i", disp, (r_fit - c_mri) / np.linalg.norm(r_fit - c_mri, axis=1, keepdims=True)) * 1e3
        fits[key] = (disp, z["gof"])
        print(f"  fit {key}: error mean {err.mean():.1f} median {np.median(err):.1f} max {err.max():.1f} mm; "
              f"radial mean {radial.mean():+.1f} mm, outward {np.mean(radial > 0) * 100:.0f}%; gof median {np.median(z['gof']):.1f}%")

    if only:
        return
    meta = {
        "about": "Head-model comparison at the fsaverage ico-3 sources (normal orientation), 64 electrodes (see data/scripts/make_head_model_data.py)",
        "channels": chans,
        "units": "leadfields in µV per nA·m, average reference; displacements in metres (MRI coordinates); gof in %",
        "models": {
            **{f"bem{r}": f"3-layer BEM, brain:skull conductivity ratio {r}:1 ({BRAIN}, {BRAIN / r:.4g}, {BRAIN} S/m)" for r in RATIOS},
            "sphere": f"3-shell sphere fitted to the scalp (radii {', '.join(f'{x * 1e3:.1f}' for x in radii)} mm), {BRAIN}, {BRAIN / 50:.4g}, {BRAIN} S/m",
        },
        "model_order": [f"bem{r}" for r in RATIOS] + ["sphere"],
        "pairs": [f"{t}_{a}" for t, a in PAIRS],
        "sphere_centre": c_mri.round(5).tolist(),
        "sphere_radii": [round(float(x), 5) for x in radii],
        "fit": "mne.fit_dipole (free position and orientation), noise-free 10 nA·m sources, ad hoc covariance",
        "licence": "Derived from FreeSurfer's fsaverage (Fischl et al., 1999) under the FreeSurfer Software License; see LICENSE-FreeSurfer.txt.",
    }
    meta["fit_sources"] = "indices (into the 1284 ico-3 sources) of the fitted sources: block fit_idx"
    blocks = {f"G_{k}": G[k] for k in meta["model_order"]}
    blocks["fit_idx"] = FIT_IDX.astype(np.float32)
    for key, (disp, gof) in fits.items():
        blocks[f"disp_{key}"] = disp
        blocks[f"gof_{key}"] = gof
    meta["blocks"] = {}
    parts, off = [], 0
    for k, a in blocks.items():
        a = np.ascontiguousarray(a, dtype="<f4")
        meta["blocks"][k] = {"dtype": "float32", "offset": off, "shape": list(a.shape)}
        parts.append(a.tobytes())
        off += a.nbytes
    (OUT / "src_headmodels.bin").write_bytes(b"".join(parts))
    (OUT / "src_headmodels.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"  src_headmodels.bin {off / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
