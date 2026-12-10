"""Fixture for src/lib/dsp/__tests__/digitization.test.ts.

Runs the Electrode digitization page's two simulations in Python (the code panels do the same),
with mne.transforms.fit_matched_points for every fit and scipy's cKDTree for nearest scalp points,
on public/data/src_dig_head.json, and writes what the browser must reproduce.

Run: python data/scripts/make_digitization_fixture.py   (MNE-Python 1.13, SciPy)
"""
import json
import math
from pathlib import Path

import mne
import numpy as np
from mne.transforms import fit_matched_points
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
head = json.loads((ROOT / "public" / "data" / "src_dig_head.json").read_text())
names = head["names"]
pos = np.array(head["pos"])
fid = {k: np.array(v) for k, v in head["fiducials"].items()}
scalp = np.array(head["scalp"])
tree = cKDTree(scalp)
FID_W = [1.0, 10.0, 1.0]  # LPA, nasion, RPA: MNE's default fiducial weights


def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return ((x & 0xFFFFFFFF) * (y & 0xFFFFFFFF)) & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def gaussian(rand):
    spare = None

    def g():
        nonlocal spare
        if spare is not None:
            s, spare = spare, None
            return s
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = math.sqrt(-2 * math.log(u))
        spare = r * math.sin(2 * math.pi * v)
        return r * math.cos(2 * math.pi * v)

    return g


def apply(T, p):
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def rot_angle(T):
    R = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


# ---- 1. fiducial definitions -------------------------------------------------------------------
def head_shape(noise, seed, face=False):
    g = gaussian(mulberry32(seed))
    idx = head["hsp"] + (head["face"][::18] if face else [])
    return np.array([[scalp[i][k] + noise * g() for k in range(3)] for i in idx])


def fiducial_sim(d, direction, ears, fit, face=False, noise=1.0, seed=1):
    v = np.array([0, -d, 0] if direction == "back" else [0, 0, -d], float)
    dig = np.array([fid["lpa"] + v, fid["nasion"], fid["rpa"] + (v if ears == "both" else 0)])
    mri = np.array([fid["lpa"], fid["nasion"], fid["rpa"]])
    hsp = head_shape(noise, seed, face)
    T = fit_matched_points(dig, mri, weights=FID_W)
    if fit != "fid":
        for _ in range(20):
            near = scalp[tree.query(apply(T, hsp))[1]]
            if fit == "icp":
                T = fit_matched_points(np.r_[dig, hsp], np.r_[mri, near], weights=FID_W + [1.0] * len(hsp))
            else:
                T = fit_matched_points(hsp, near)
    err = np.linalg.norm(apply(T, pos) - pos, axis=1)
    return {"d": d, "dir": direction, "ears": ears, "fit": fit, "face": face, "T": T.tolist(), "angle": rot_angle(T),
            "errors": err.tolist(), "worst": names[int(err.argmax())]}


# ---- 2. checking a digitization -------------------------------------------------------------

def rodrigues(axis, deg):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    th = math.radians(deg)
    c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


DIGITIZER = np.eye(4)
DIGITIZER[:3, :3] = rodrigues([0, 0, 1], 30) @ rodrigues([1, 0, 0], 10)
DIGITIZER[:3, 3] = [40, 300, -20]
MOVE = np.eye(4)
MOVE[:3, :3] = rodrigues([0, 0, 1], 4)
MOVE[:3, 3] = [6, 0, 0]


def record(scenario, seed=2):
    g = gaussian(mulberry32(seed))
    D = np.array([[p[0] * 1.05 + g(), p[1] * 1.0 + g(), p[2] * 0.98 + g()] for p in pos])
    F = np.array([[p[0] * 1.05 + g(), p[1] * 1.0 + g(), p[2] * 0.98 + g()] for p in (fid["lpa"], fid["nasion"], fid["rpa"])])
    D, F = apply(DIGITIZER, D), apply(DIGITIZER, F)
    seq = [p.copy() for p in D]
    k = names.index
    if scenario == "skip":
        del seq[k("C3")]
    if scenario == "double":
        seq.insert(k("FC1"), seq[k("FC1")].copy())
    if scenario == "swap":
        seq[k("CP1")], seq[k("CP2")] = seq[k("CP2")], seq[k("CP1")]
    if scenario == "lifted":
        u = seq[k("F6")] - D.mean(axis=0)
        seq[k("F6")] = seq[k("F6")] + 15 * u / np.linalg.norm(u)
    if scenario == "moved":
        seq = [apply(MOVE, p) if i >= 50 else p for i, p in enumerate(seq)]
    return F, seq


def check_sim(scenario, threshold=12.0, seed=2):
    F, seq = record(scenario, seed)
    dups = [[i, j, float(np.linalg.norm(seq[i] - seq[j]))] for i in range(len(seq)) for j in range(i + 1, len(seq))
            if np.linalg.norm(seq[i] - seq[j]) < 3]
    labelled = seq[: len(names)]
    lab = names[: len(labelled)]
    src = np.array(labelled)
    tgt = pos[: len(labelled)]
    mri = np.array([fid["lpa"], fid["nasion"], fid["rpa"]])
    T = fit_matched_points(F, mri, scale=True)  # 1. start from the fiducials (labels play no part)
    for _ in range(3):  # 2. refit to the electrodes that are within the threshold
        r = np.linalg.norm(apply(T, src) - tgt, axis=1)
        use = r <= threshold
        T = fit_matched_points(np.r_[F, src[use]], np.r_[mri, tgt[use]], scale=True)
    m = apply(T, src)
    resid = np.linalg.norm(m - tgt, axis=1)
    off = tree.query(m)[0]
    flagged = sorted({lab[i] for i in np.flatnonzero((resid > threshold) | (off > 10))} | set(names[len(labelled):]))
    return {"scenario": scenario, "threshold": threshold, "T": T.tolist(), "residual": resid.tolist(),
            "scalp_dist": off.tolist(), "duplicates": dups, "flagged": flagged, "n_inliers": int(use.sum())}


# ---- 3. plain fit_matched_points cases ------------------------------------------------------
def matched_cases():
    g = gaussian(mulberry32(7))
    R = rodrigues([1, 2, 3], 25)
    src = pos[::5]
    tgt = 1.07 * src @ R.T + [3, -8, 12]
    tgt = tgt + np.array([[2 * g() for _ in range(3)] for _ in range(len(src))])
    w = np.array([1 + (i % 4) for i in range(len(src))], float)
    out = []
    for weights in (None, w):
        for scale in (False, True):
            T = fit_matched_points(src, tgt, scale=scale, weights=weights)
            out.append({"weights": None if weights is None else weights.tolist(), "scale": scale, "T": T.tolist()})
    return {"src": src.tolist(), "tgt": tgt.tolist(), "cases": out}


def main():
    fixture = {
        "mne": mne.__version__,
        "matched": matched_cases(),
        "fiducial": [fiducial_sim(d, di, e, f, fa) for d, di, e, f, fa in [
            (10, "back", "both", "fid", False), (10, "back", "both", "icp", False), (10, "back", "both", "icpNoFid", False),
            (15, "down", "left", "fid", False), (15, "down", "left", "icp", False), (0, "back", "both", "icp", False),
            (10, "down", "both", "icpNoFid", False), (10, "down", "both", "icpNoFid", True), (10, "down", "both", "icp", True)]],
        "check": [check_sim(s) for s in ("clean", "skip", "double", "swap", "lifted", "moved")],
    }
    out = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "digitization_mne.json"
    out.write_text(json.dumps(fixture))
    print(out, out.stat().st_size // 1024, "kB")
    for f in fixture["fiducial"]:
        e = np.array(f["errors"])
        print(f["d"], f["dir"], f["ears"], f["fit"], f["face"], f"angle {f['angle']:.2f} mean {e.mean():.2f} max {e.max():.2f} {f['worst']}")
    for c in fixture["check"]:
        print(c["scenario"], c["n_inliers"], c["flagged"][:12], len(c["flagged"]), len(c["duplicates"]),
              f"median resid {np.median(c['residual']):.2f}")


if __name__ == "__main__":
    main()
