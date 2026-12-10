"""Data and test fixtures for the source/dipole-fitting and source/music pages.

Writes
  public/data/src_vol_lf.{json,bin}
      A 10 mm volume grid inside fsaverage's inner skull (MNE setup_volume_source_space, mindist
      5 mm) with the free-orientation EEG leadfield of the 86 10-10 electrodes from the same 3-layer
      BEM as src_lf_fixed / src_lf_free. Leadfield columns are stored as int16 with one scale per
      column (point × orientation); reference-free, µV per nA·m, x/y/z in fsaverage MRI coordinates.
      Derived from FreeSurfer's fsaverage (Fischl et al., 1999): covered by
      public/data/LICENSE-FreeSurfer.txt like the other src_* files.
  src/lib/dsp/__tests__/fixtures/dipole_fit.json
      ERP CORE MMN grand average (28 channels): numpy grid-scan results on the volume grid and
      MNE fit_dipole (continuous search on the BEM) for the same map.
  src/lib/dsp/__tests__/fixtures/rap_music.json
      MNE rap_music / trap_music on simulated data with the ico-3 free-orientation forward.

Run with MNE-Python 1.13 (+ nibabel):  python data/scripts/make_dipole_music_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_source_model_data import TEN_TEN  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures"
UNIT = 1e-3  # V/(A·m) -> µV/(nA·m)
mne.set_log_level("error")


def load_mmn():
    """ERP CORE MMN: grand average deviants - standards (µV), channels as shipped, average reference."""
    meta = json.loads((OUT / "erpcore_mmn.json").read_text())
    raw = np.fromfile(OUT / "erpcore_mmn.bin", "<i2").astype(float) * meta["scale_uv"]
    nc, ns, nt = len(meta["channels"]), len(meta["subjects"]), meta["n_times"]
    X = raw.reshape(2, ns, nc, nt)
    diff = (X[0] - X[1]).mean(0)
    diff -= diff.mean(0)
    times = meta["tmin"] + np.arange(nt) / meta["sfreq"]
    return meta["channels_mne"], times, diff


def avg_ref_info(chans):
    info = mne.create_info(chans, 256.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))
    raw = mne.io.RawArray(np.zeros((len(chans), 1)), info, verbose=False)
    return raw.set_eeg_reference(projection=True, verbose=False).info


def main():
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
    R = trans["trans"][:3, :3]  # head -> MRI rotation

    # ---------------- volume grid ----------------
    vs = mne.setup_volume_source_space("fsaverage", pos=10.0, bem=bem, subjects_dir=subjects_dir,
                                       mindist=5.0, verbose=False)
    info = mne.create_info(TEN_TEN, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))
    fwd = mne.make_forward_solution(info, trans=trans, src=vs, bem=bem, eeg=True, meg=False,
                                    mindist=0.0, verbose=False)
    n = fwd["nsource"]
    assert n == vs[0]["nuse"], "volume sources dropped"
    Gh = fwd["sol"]["data"].reshape(len(TEN_TEN), n, 3) * UNIT
    G = np.einsum("cvj,kj->cvk", Gh, R)  # x, y, z in MRI coordinates
    rr = vs[0]["rr"][vs[0]["vertno"]]  # MRI coordinates (m)
    assert np.allclose(mne.transforms.apply_trans(trans["trans"], fwd["source_rr"]), rr, atol=1e-6)
    shape = [int(s) for s in vs[0]["shape"]]  # (nx, ny, nz), x fastest
    full = vs[0]["rr"]
    origin = full[0]
    spacing = 0.01
    ijk = np.rint((rr - origin) / spacing).astype(int)
    assert np.allclose(origin + ijk * spacing, rr, atol=1e-6), "grid is not regular"
    lin = ijk[:, 0] + shape[0] * (ijk[:, 1] + shape[1] * ijk[:, 2])
    assert np.array_equal(lin, vs[0]["vertno"])
    cols = G.reshape(len(TEN_TEN), n * 3)
    scale = np.abs(cols).max(0) / 32767.0
    q = np.rint(cols / scale).astype("<i2")
    blocks = [("pos", rr.astype("<f4")), ("ijk", ijk.astype("<i4")), ("scale", scale.astype("<f4")),
              ("G", q)]
    meta = {
        "about": "Free-orientation EEG leadfield on a 10 mm volume grid inside fsaverage's inner skull "
                 "(MNE setup_volume_source_space, mindist 5 mm), 3-layer BEM (0.3/0.006/0.3 S/m); "
                 "G[c, p, k] = G_int16[c, 3p + k] * scale[3p + k], k = x, y, z (MRI coordinates)",
        "units": "µV per nA·m; reference-free (re-reference after picking electrodes)",
        "coords": "metres, fsaverage MRI (surface RAS) coordinates",
        "channels": TEN_TEN,
        "n_points": int(n),
        "grid": {"origin": [float(v) for v in origin], "spacing": spacing, "shape": shape},
        "licence": "Derived from FreeSurfer's fsaverage (Fischl et al., 1999) under the FreeSurfer "
                   "Software License; see LICENSE-FreeSurfer.txt",
        "blocks": {},
    }
    parts, off = [], 0
    for key, a in blocks:
        a = np.ascontiguousarray(a)
        pad = (-off) % 4
        if pad:
            parts.append(b"\0" * pad)
            off += pad
        dt = {"f": "float32", "i": "int32" if a.dtype.itemsize == 4 else "int16"}[a.dtype.kind]
        meta["blocks"][key] = {"dtype": dt, "offset": off, "shape": list(a.shape)}
        parts.append(a.tobytes())
        off += a.nbytes
    (OUT / "src_vol_lf.bin").write_bytes(b"".join(parts))
    (OUT / "src_vol_lf.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
    print(f"  src_vol_lf.bin {off / 1e6:.2f} MB, {n} points, grid {shape}")
    Gq = (q.astype(float) * scale).reshape(len(TEN_TEN), n, 3)  # what the browser sees

    # ---------------- dipole fixtures: ERP CORE MMN ----------------
    chans, times, diff = load_mmn()
    idx = [TEN_TEN.index(c) for c in chans]
    Gm = Gq[idx]
    Gm = Gm - Gm.mean(0)
    w = (times >= 0.125) & (times <= 0.225)
    y = diff[:, w].mean(1)
    nrm = y @ y
    gof = np.empty(n)
    for j in range(n):
        Q = np.linalg.qr(Gm[:, j])[0]
        r = y - Q @ (Q.T @ y)
        gof[j] = 1 - (r @ r) / nrm
    jbest = int(np.argmax(gof))
    mom = np.linalg.lstsq(Gm[:, jbest], y, rcond=None)[0]
    # MNE continuous fit of the same map (ad hoc covariance: equal variance on every channel)
    info_m = avg_ref_info(chans)
    ev = mne.EvokedArray(y[:, None] * 1e-6, info_m, tmin=0.0, nave=1, verbose=False)
    cov = mne.make_ad_hoc_cov(info_m, verbose=False)
    dip, _ = mne.fit_dipole(ev, cov, str(bem), trans=trans, verbose=False)
    dpos = mne.transforms.apply_trans(trans["trans"], dip.pos[0])
    dori = R @ dip.ori[0]
    fx = {
        "about": "ERP CORE MMN grand average (deviants - standards, 39 participants), mean 125-225 ms, "
                 "28 channels, average reference; src_vol_lf grid scan (rotating dipole, least squares) "
                 "and MNE 1.13 fit_dipole (BEM, ad hoc covariance) on the same map. MRI coordinates (m).",
        "channels": chans,
        "map": [round(float(v), 6) for v in y],
        "scan_best": jbest,
        "scan_best_gof": float(gof[jbest]),
        "scan_best_moment": [float(v) for v in mom],
        "scan_gof_sample": {str(j): float(gof[j]) for j in range(0, n, 97)},
        "mne_pos": [float(v) for v in dpos],
        "mne_ori": [float(v) for v in dori],
        "mne_gof": float(dip.gof[0] / 100),
        "mne_amplitude_nAm": float(dip.amplitude[0] * 1e9),
    }
    (FIX / "dipole_fit.json").write_text(json.dumps(fx, indent=1, allow_nan=False) + "\n")
    print(f"  MMN: grid best {rr[jbest] * 1e3} mm GOF {gof[jbest]:.4f}; MNE {dpos * 1e3} mm "
          f"GOF {dip.gof[0]:.2f}%, {dip.amplitude[0] * 1e9:.1f} nA·m")

    # ---------------- RAP-MUSIC fixture ----------------
    src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir,
                                  add_dist=False, verbose=False)
    chans64 = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4",
               "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Fp1", "Fpz", "Fp2", "AF7", "AF3",
               "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FT8",
               "T7", "T8", "T9", "T10", "TP7", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6",
               "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz"]
    info64 = avg_ref_info(chans64)
    fwd3 = mne.make_forward_solution(info64, trans=trans, src=src3, bem=bem, eeg=True, meg=False,
                                     mindist=0.0, verbose=False)
    # Simulated data from the shipped fixed ico-4 leadfield (as the browser does).
    lf4 = json.loads((OUT / "src_lf_fixed.json").read_text())
    G4 = np.fromfile(OUT / "src_lf_fixed.bin", "<f4").reshape(len(lf4["channels"]), -1).astype(float)
    i64 = [lf4["channels"].index(c) for c in chans64]
    G4 = G4[i64]
    G4 -= G4.mean(0)
    rng = np.random.default_rng(7)
    nt = 40
    t = np.arange(nt) / 100.0
    srcs = [(700, np.sin(2 * np.pi * 6 * t) * 20), (3400, np.cos(2 * np.pi * 9 * t + 0.4) * 20),
            (1900, np.sin(2 * np.pi * 4 * t + 1.0) * 15)]
    sig = sum(np.outer(G4[:, v], a) for v, a in srcs)
    noise = rng.standard_normal(sig.shape)
    noise -= noise.mean(0)
    noise *= np.sqrt((sig ** 2).sum() / (noise ** 2).sum()) / 8.0
    data = sig + noise
    ev = mne.EvokedArray(data * 1e-6, info64, tmin=0.0, nave=1, verbose=False)
    cov = mne.make_ad_hoc_cov(info64, verbose=False)
    out = {"about": "MNE 1.13 rap_music / trap_music, ico-3 free forward (fsaverage BEM), 64 EEGBCI "
                    "channels, ad hoc covariance; data (µV) simulated from src_lf_fixed (avg ref) at "
                    "ico-4 vertices 700, 3400, 1900 plus white noise (amplitude SNR 8).",
           "channels": chans64, "data": [[round(float(v), 6) for v in row] for row in data],
           "true_vertices": [v for v, _ in srcs]}
    pos3 = np.concatenate([s["rr"][s["vertno"]] for s in src3])  # MRI coords
    for name, fn in (("rap", mne.beamformer.rap_music), ("trap", mne.beamformer.trap_music)):
        dips = fn(ev, fwd3, cov, n_dipoles=3, return_residual=False, verbose=False)
        found = []
        for d in dips:
            p = mne.transforms.apply_trans(trans["trans"], d.pos[0])
            k = int(np.argmin(np.linalg.norm(pos3 - p, axis=1)))
            assert np.linalg.norm(pos3[k] - p) < 1e-5
            o = R @ d.ori[0]
            found.append({"source": k, "ori": [float(v) for v in o]})
        # MNE splits the GOF of the joint fit among the dipoles: their sum is the joint GOF.
        gof_t = sum(d.gof for d in dips) / 100
        out[name] = {"dipoles": found, "gof_t": [round(float(g), 8) for g in gof_t]}
        print(f"  {name}-music sources (ico-3 index): {[f['source'] for f in found]}, mean GOF {gof_t.mean() * 100:.2f}%")
    (FIX / "rap_music.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
