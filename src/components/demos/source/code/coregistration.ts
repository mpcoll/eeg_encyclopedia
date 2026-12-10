/** MNE-Python code for the demos of the "Electrode positions and coregistration" page. */
import type { CapError } from '../../../../lib/dsp/coregError';

const SETUP = `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # the template anatomy (FreeSurfer's fsaverage)
src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=fs_dir.parent, add_dist=False)
pos = np.concatenate([s["rr"][s["vertno"]] for s in src])  # the 5124 sources (m, MRI coordinates)

# Template 10-10 positions (called "standard_1005" before MNE 1.13). For fsaverage, MRI and head
# coordinates are the same here (trans=None below).
montage = mne.channels.make_standard_montage("colin27_1005")
ten_ten = montage.ch_names[:86]
xyz = montage.get_positions()["ch_pos"]

# A four-shell sphere fitted to the 86 electrodes (least squares): brain, CSF, skull, scalp at
# 0.90/0.92/0.97/1.00 of the radius, 0.33/1.0/0.004/0.33 S/m (MNE's defaults)
el86 = np.array([xyz[n] for n in ten_ten])
A = np.c_[2 * el86, np.ones(86)]
sol = np.linalg.lstsq(A, (el86**2).sum(1), rcond=None)[0]
r0 = sol[:3]
R = float(np.sqrt(sol[3] + r0 @ r0))  # about 9.9 cm
sphere = mne.make_sphere_model(r0=r0, head_radius=R)

# The 64 electrodes of the EEGBCI montage, placed on the sphere
names = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz",
         "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FT8", "T7",
         "T8", "T9", "T10", "TP7", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
         "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz"]
u = np.array([xyz[n] - r0 for n in names])
u /= np.linalg.norm(u, axis=1, keepdims=True)  # directions from the centre


def displace(u, kind, d, seed=1):
    """Where the electrodes really are: the cap slid backward or to the right by d (m) at the
    vertex, twisted by d at the equator, or each electrode moved at random (SD d per direction)."""
    t = d / R
    c, s = np.cos(t), np.sin(t)
    if kind == "backward":
        return u @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    if kind == "right":
        return u @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    if kind == "twist":
        return u @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    rng = np.random.default_rng(seed)  # (the browser uses its own random numbers)
    e1 = np.c_[-u[:, 1], u[:, 0], np.zeros(len(u))]
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    w = u * R + d * (rng.standard_normal((len(u), 1)) * e1 + rng.standard_normal((len(u), 1)) * e2)
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def forward(u_el):
    """Fixed-orientation forward model for electrodes at r0 + R * u_el."""
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, r0 + R * u_el)), coord_frame="head"))
    info = mne.io.RawArray(np.zeros((len(names), 1)), info).set_eeg_reference(projection=True).info
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere, eeg=True, meg=False)
    return info, mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)


# The analysis assumes the template positions ...
info, fwd = forward(u)
cov = mne.Covariance(np.eye(len(names)), names, [], [], nfree=1)  # white sensor noise
`;

const INV = (method: string) => `inv = mne.minimum_norm.make_inverse_operator(
    info, fwd, cov, loose=0.0, fixed=True, rank={"eeg": len(names) - 1},
    depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
method, lambda2 = "${method}", 1.0 / 9.0
`;

const KIND_TEXT: Record<CapError, string> = {
  backward: 'slid backward',
  right: 'slid to the right',
  twist: 'twisted',
  jitter: 'with random errors',
};

/** One source, one cap error: where does the estimate peak? */
export function capShiftCode(kind: CapError, dMm: number, method: string, vertex: number): string {
  return `${SETUP}${INV(method)}
# ... but the cap was ${KIND_TEXT[kind]} by ${dMm} mm
u_true = displace(u, "${kind}", ${(dMm / 1000).toFixed(3)})
_, fwd_true = forward(u_true)
err = np.mean(np.arccos(np.clip((u * u_true).sum(1), -1, 1))) * R
print(f"mean electrode error {err * 1e3:.1f} mm")

j = ${vertex}  # the true source (index into the 5124 sources), 10 nA.m, no noise


def peak(G):
    evoked = mne.EvokedArray(G[:, [j]] * 1e-8, info, tmin=0.0, nave=1)  # V for 10 nA.m
    stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method)
    return int(np.abs(stc.data[:, 0]).argmax())


for label, G in (("template = true positions", fwd["sol"]["data"]), ("cap misplaced", fwd_true["sol"]["data"])):
    p = peak(G)
    print(f"{label:26s} peak at source {p}, {np.linalg.norm(pos[p] - pos[j]) * 1e3:.1f} mm from the true source")
`;
}

/** The whole cortex: how far do the peaks move? */
export function cortexCode(kind: CapError, dMm: number, method: string): string {
  return `${SETUP}${INV(method)}
u_true = displace(u, "${kind}", ${(dMm / 1000).toFixed(3)})  # cap ${KIND_TEXT[kind]} by ${dMm} mm
_, fwd_true = forward(u_true)

# One noise-free test source at each of the 1284 ico-3 vertices (every source's scalp map is one
# "time point" of an Evoked), localized with the template positions
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=fs_dir.parent, add_dist=False)
test = np.concatenate([np.searchsorted(src[0]["vertno"], src3[0]["vertno"]),
                       len(src[0]["vertno"]) + np.searchsorted(src[1]["vertno"], src3[1]["vertno"])])


def peaks(G):
    evoked = mne.EvokedArray(G[:, test], info, tmin=0.0, nave=1)
    stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method)
    return np.abs(stc.data).argmax(axis=0)


p0 = peaks(fwd["sol"]["data"])       # electrodes where we think they are
p1 = peaks(fwd_true["sol"]["data"])  # electrodes where they really are
shift = np.linalg.norm(pos[p1] - pos[p0], axis=1) * 1e3
ple0 = np.linalg.norm(pos[p0] - pos[test], axis=1) * 1e3
print(f"error with the right positions: mean {ple0.mean():.1f} mm")
print(f"peak moved for {np.mean(p1 != p0) * 100:.0f}% of the sources; "
      f"mean shift {shift.mean():.1f} mm, 90th percentile {np.percentile(shift, 90):.1f} mm")
`;
}
