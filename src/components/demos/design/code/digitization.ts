/**
 * MNE-Python code panels for the Electrode digitization page. They rebuild the browser's head
 * (data/scripts/make_digitization_data.py), port its random numbers, and repeat each demo's
 * simulation with mne.transforms.fit_matched_points, so the printed numbers are the demo's.
 * Checked against src/lib/dsp/__tests__/fixtures/digitization_mne.json.
 */
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import type { EarDir, FitMode, Scenario } from '../../../../lib/dsp/digSim';

const HEAD_PY = `import json
import math
from pathlib import Path

import mne
import numpy as np
from mne.transforms import apply_trans, fit_matched_points, get_ras_to_neuromag_trans
from scipy.spatial import cKDTree

NAMES = """Fp1 Fpz Fp2 AF9 AF7 AF5 AF3 AF1 AFz AF2 AF4 AF6 AF8 AF10 F9 F7 F5 F3 F1 Fz F2 F4 F6 F8 F10
FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 T9 T7 C5 C3 C1 Cz C2 C4 C6 T8 T10 TP9 TP7 CP5 CP3 CP1
CPz CP2 CP4 CP6 TP8 TP10 P9 P7 P5 P3 P1 Pz P2 P4 P6 P8 P10 PO9 PO7 PO5 PO3 PO1 POz PO2 PO4 PO6 PO8
PO10 O1 Oz O2 I1 Iz I2""".split()  # recording order: front to back, left to right


def load_head():
    """Template electrodes, fiducials and the fsaverage scalp in MNE's head frame (mm), as in the browser."""
    pos = mne.channels.make_standard_montage("colin27_1005").get_positions()  # "standard_1005" before 1.13
    low = {k.lower(): v for k, v in pos["ch_pos"].items()}
    T = get_ras_to_neuromag_trans(pos["nasion"], pos["lpa"], pos["rpa"])
    elec = (apply_trans(T, np.array([low[n.lower()] for n in NAMES])) * 1000).round(2)
    fid = (apply_trans(T, np.array([pos["lpa"], pos["nasion"], pos["rpa"]])) * 1000).round(2)  # LPA, nasion, RPA
    fs_dir = Path(mne.datasets.fetch_fsaverage())
    surf = mne.read_bem_surfaces(fs_dir / "bem" / "fsaverage-head-medium.fif", on_defects="ignore")[0]
    scalp = apply_trans(T, surf["rr"]) * 1000
    scalp = scalp[scalp[:, 2] > -40]
    keys = np.floor(scalp / 6).astype(int)  # one vertex per 6-mm voxel (the one nearest its centre)
    d = np.linalg.norm(scalp - (keys + 0.5) * 6, axis=1)
    order = np.lexsort((d, keys[:, 2], keys[:, 1], keys[:, 0]))
    first = np.r_[True, np.any(np.diff(keys[order], axis=0) != 0, axis=1)]
    scalp = scalp[np.sort(order[first])].round(2)
    upper = np.flatnonzero(scalp[:, 2] > -20)  # 40 head-shape points: farthest-point sampling from the top
    hsp = [int(np.argmax(scalp[upper, 2]))]
    dmin = np.linalg.norm(scalp[upper] - scalp[upper[hsp[0]]], axis=1)
    for _ in range(39):
        hsp.append(int(np.argmax(dmin)))
        dmin = np.minimum(dmin, np.linalg.norm(scalp[upper] - scalp[upper[hsp[-1]]], axis=1))
    face = np.flatnonzero((scalp[:, 1] > 50) & (scalp[:, 2] > -45) & (scalp[:, 2] < 70) & (np.abs(scalp[:, 0]) < 70))
    return elec, fid, scalp, upper[hsp], [int(i) for i in face]


def apply(T, p):
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


mne.set_log_level("error")
elec, fid, scalp, hsp_idx, face_idx = load_head()
tree = cKDTree(scalp)
FID_W = [1.0, 10.0, 1.0]  # MNE's default fiducial weights (LPA, nasion, RPA)
`;

export function fiducialCode(p: { d: number; dir: EarDir; ears: 'both' | 'left'; fit: FitMode; face: boolean; hspNoise: number; seed: number }): string {
  const v = p.dir === 'back' ? `[0, -${p.d}, 0]` : `[0, 0, -${p.d}]`;
  const fitLine =
    p.fit === 'fid'
      ? '# fiducials only: T is the fit above'
      : `for _ in range(20):  # iterative closest point: each head-shape point paired with the nearest scalp point
    near = scalp[tree.query(apply(T, hsp))[1]]
    ${
      p.fit === 'icp'
        ? 'T = fit_matched_points(np.r_[dig, hsp], np.r_[fid, near], weights=FID_W + [1.0] * len(hsp))'
        : 'T = fit_matched_points(hsp, near)  # head-shape points only'
    }`;
  return `${HEAD_PY}${RNG_PY}

# Ear points digitized ${p.d} mm ${p.dir === 'back' ? 'behind' : 'below'} where they were marked on the MRI (${p.ears === 'both' ? 'both ears' : 'left ear only'})
offset = np.array(${v}, float)
dig = fid.copy()
dig[0] += offset${p.ears === 'both' ? '\ndig[2] += offset' : ''}
g = gaussian(mulberry32(${p.seed}))
${p.face ? 'idx = list(hsp_idx) + face_idx[::18]  # 40 points spread over the scalp + 40 on the face' : 'idx = hsp_idx  # 40 points spread over the scalp'}
hsp = np.array([[scalp[i][k] + ${p.hspNoise} * g() for k in range(3)] for i in idx])  # head-shape points, ${p.hspNoise} mm noise

T = fit_matched_points(dig, fid, weights=FID_W)  # what Coregistration.fit_fiducials does
${fitLine}

# The electrodes were measured exactly and the MRI frame is the digitizer frame, so any movement is error
err = np.linalg.norm(apply(T, elec) - elec, axis=1)
angle = math.degrees(math.acos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
print(f"rotation {angle:.1f} deg, translation {np.linalg.norm(T[:3, 3]):.1f} mm")
print(f"electrode error: mean {err.mean():.1f} mm, max {err.max():.1f} mm ({NAMES[err.argmax()]})")

# With a real recording: mne.coreg.Coregistration(raw.info, "sub-01", subjects_dir).fit_fiducials().fit_icp()
`;
}

export function checkCode(p: { scenario: Scenario; threshold: number; seed: number }): string {
  const mistake: Record<Scenario, string> = {
    clean: '# (no mistake)',
    skip: 'del seq[NAMES.index("C3")]  # C3 skipped',
    double: 'seq.insert(NAMES.index("FC1"), seq[NAMES.index("FC1")].copy())  # FC1 recorded twice',
    swap: 'i, j = NAMES.index("CP1"), NAMES.index("CP2")\nseq[i], seq[j] = seq[j], seq[i]  # CP1 and CP2 swapped',
    lifted: 'i = NAMES.index("F6")\nu = seq[i] - D.mean(axis=0)\nseq[i] = seq[i] + 15 * u / np.linalg.norm(u)  # stylus 15 mm off F6',
    moved: 'seq = [apply(MOVE, q) if i >= 50 else q for i, q in enumerate(seq)]  # head moved after point 50',
  };
  return `${HEAD_PY}${RNG_PY}

def rodrigues(axis, deg):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


DIGITIZER = np.eye(4)  # the head in the digitizer's frame
DIGITIZER[:3, :3] = rodrigues([0, 0, 1], 30) @ rodrigues([1, 0, 0], 10)
DIGITIZER[:3, 3] = [40, 300, -20]
MOVE = np.eye(4)
MOVE[:3, :3], MOVE[:3, 3] = rodrigues([0, 0, 1], 4), [6, 0, 0]

# A participant: the template stretched 5% left-right and 2% shorter vertically, 1 mm noise
g = gaussian(mulberry32(${p.seed}))
stretch = lambda q: [q[0] * 1.05 + g(), q[1] * 1.0 + g(), q[2] * 0.98 + g()]
D = apply(DIGITIZER, np.array([stretch(q) for q in elec]))
F = apply(DIGITIZER, np.array([stretch(q) for q in fid]))  # digitized LPA, nasion, RPA
seq = [q.copy() for q in D]  # points in recording order
${mistake[p.scenario]}

# Check 1: two points closer than 3 mm (the same electrode recorded twice)
dups = [(i, j) for i in range(len(seq)) for j in range(i + 1, len(seq)) if np.linalg.norm(seq[i] - seq[j]) < 3]
# Check 2: distance to the template after a similarity fit, started from the fiducials
src = np.array(seq[: len(NAMES)])
labels = NAMES[: len(src)]
tgt = elec[: len(src)]
T = fit_matched_points(F, fid, scale=True)
for _ in range(3):  # refit with the electrodes within the threshold
    use = np.linalg.norm(apply(T, src) - tgt, axis=1) <= ${p.threshold}
    T = fit_matched_points(np.r_[F, src[use]], np.r_[fid, tgt[use]], scale=True)
mapped = apply(T, src)
resid = np.linalg.norm(mapped - tgt, axis=1)
# Check 3: distance to the scalp
off = tree.query(mapped)[0]

print(f"{len(seq)} points for {len(NAMES)} labels; {len(dups)} pair(s) closer than 3 mm")
print(f"median distance to the template {np.median(resid):.1f} mm")
bad = [(labels[i], resid[i], off[i]) for i in range(len(src)) if resid[i] > ${p.threshold} or off[i] > 10]
bad += [(n, np.nan, np.nan) for n in NAMES[len(src):]]  # labels without a point
print(f"{len(bad)} flagged:", ", ".join(f"{n} ({r:.0f} mm)" for n, r, _ in bad[:12]), "..." if len(bad) > 12 else "")

# A real file: montage = mne.channels.read_dig_captrak("sub-01_CapTrak.bvct")  (or read_custom_montage)
# pos = montage.get_positions(); then the same checks on pos["ch_pos"] against a template montage
`;
}
