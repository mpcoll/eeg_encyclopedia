/** MNE-Python / NumPy code for the demos of the "The inverse problem" page. */
import type { Preset } from '../ipShared';

/** Builds the toy leadfield with MNE's spherical head model (shared by all snippets). */
export function toyModel(nElec: number): string {
  return `import numpy as np
import mne

mne.set_log_level("error")
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09)  # MNE's four shells


def toy_leadfield(n_elec, pos, ori):
    """Average-referenced leadfield (uV per nA.m) of dipoles at pos with orientations ori,
    for n_elec electrodes on the scalp arc through the vertex, from -80 to 80 degrees."""
    deg = np.deg2rad(np.linspace(-80, 80, n_elec))
    el = 0.09 * np.c_[np.sin(deg), np.zeros(n_elec), np.cos(deg)]
    names = [f"E{i}" for i in range(n_elec)]
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, el)), coord_frame="head"))
    n = len(pos)
    dip = mne.Dipole(np.zeros(n), pos, np.full(n, 1e-9), ori, np.ones(n))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    L = fwd["sol"]["data"].astype(float) * 1e-3  # V per A.m -> uV per nA.m
    return L - L.mean(axis=0)                     # average reference


# 61 radial sources on an arc 2 cm below the scalp, every 2.5 degrees from -75 to 75
src_deg = np.arange(-75, 75.1, 2.5)
u = np.c_[np.sin(np.deg2rad(src_deg)), np.zeros(61), np.cos(np.deg2rad(src_deg))]
arc_cm = np.deg2rad(src_deg) * 7.0                # position along the cortex (cm)
L = toy_leadfield(${nElec}, 0.07 * u, u)`;
}

export function nullSpaceCode(nElec: number): string {
  return `${toyModel(nElec)}

U, s, Vt = np.linalg.svd(L)
rank = np.sum(s > 1e-6 * s[0])
print(f"rank {rank}, invisible dimensions {L.shape[1] - rank}")
print("singular values:", np.array2string(s[:rank], precision=3))

# A null-space pattern: the part of a Gaussian bump that the electrodes cannot see
null = Vt[rank:].T                                # orthonormal basis of the null space
j_true = np.zeros(61)
j_true[42] = 10.0                                 # one 10 nA.m source, 3.7 cm right of the vertex
bump = np.exp(-0.5 * ((arc_cm - (-2.0)) / 0.4) ** 2)  # centre -2 cm, width (s.d.) 0.4 cm
j0 = null @ (null.T @ bump)
print(f"invisible share of the bump: {np.linalg.norm(j0) / np.linalg.norm(bump):.1%}")
j0 *= 10.0 / np.abs(j0).max()                     # same peak as the true source
change = np.abs(L @ (j_true + j0) - L @ j_true).max()
print(f"largest change at an electrode: {change:.1e} uV")  # rounding error only
`;
}

const PRESET_PY: Record<Preset, string> = {
  one: `j_true = np.zeros(61)
j_true[42] = 10.0                                 # one source, 3.7 cm right of the vertex`,
  two: `j_true = np.zeros(61)
j_true[[18, 36]] = 10.0, 7.0                      # 3.7 cm left and 1.8 cm right`,
  patch: `j_true = 3.0 * np.exp(-0.5 * ((arc_cm - 1.2217) / 1.0) ** 2)  # 1 cm (s.d.) patch`,
};

export function priorsCode(nElec: number, preset: Preset, snr: number): string {
  return `${toyModel(nElec)}
from itertools import combinations

${PRESET_PY[preset]}
clean = L @ j_true
rng = np.random.default_rng(0)
noise = rng.standard_normal(${nElec})
noise -= noise.mean()                             # average reference
noise *= np.sqrt(np.mean(clean**2)) / ${snr} / np.sqrt(np.mean(noise**2))  # SNR ${snr}
d = clean + noise
target = np.linalg.norm(noise)                    # fit the data to the noise level


def resid(j):
    return np.linalg.norm(d - L @ j)


def bisect(f, lo, hi, n=60):
    """Parameter (log scale) at which the increasing residual f equals the noise."""
    a, b = np.log(lo), np.log(hi)
    for _ in range(n):
        m = (a + b) / 2
        a, b = (m, b) if f(np.exp(m)) < target else (a, m)
    return np.exp((a + b) / 2)


def gaussian_prior(C):
    """j = C L^T (L C L^T + lambda I)^+ d, with lambda set by the discrepancy principle."""
    w, V = np.linalg.eigh(L @ C @ L.T)
    keep = w > 1e-12 * w.max()                    # drop the average-reference direction
    solve = lambda lam: C @ L.T @ (V[:, keep] @ ((V[:, keep].T @ d) / (w[keep] + lam)))
    return solve(bisect(lambda lam: resid(solve(lam)), 1e-12 * w.max(), 10 * w.max()))


def l1(alpha, n_iter=3000):
    """min 0.5 ||d - L j||^2 + alpha ||j||_1 by FISTA."""
    step = 1 / np.linalg.norm(L, 2) ** 2
    x = y = np.zeros(61)
    t = 1.0
    for _ in range(n_iter):
        z = y - step * L.T @ (L @ y - d)
        x_new = np.sign(z) * np.maximum(np.abs(z) - step * alpha, 0)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t = x_new, t_new
    return x


def fewest_dipoles(max_k=3, min_sep=2):
    for k in range(1, max_k + 1):
        best = (np.inf, None, None)
        for cols in combinations(range(61), k):
            if np.any(np.diff(cols) < min_sep):
                continue
            x = np.linalg.lstsq(L[:, cols], d, rcond=None)[0]
            r = np.linalg.norm(d - L[:, cols] @ x)
            if r < best[0]:
                best = (r, cols, x)
        if best[0] <= target:
            break
    j = np.zeros(61)
    j[list(best[1])] = best[2]
    return j


x_arc = arc_cm[:, None] - arc_cm[None, :]
alpha_max = np.abs(L.T @ d).max()
estimates = {
    "minimum norm": gaussian_prior(np.eye(61)),
    "smoothness": gaussian_prior(np.exp(-0.5 * (x_arc / 1.0) ** 2)),  # 1 cm Gaussian prior
    "sparsity (L1)": l1(bisect(lambda a: resid(l1(a, 600)), 1e-6 * alpha_max, alpha_max)),
    "fewest dipoles": fewest_dipoles(),
}
print(f"noise: {target / np.sqrt(${nElec}):.3f} uV RMS")
for name, j in estimates.items():
    print(f"{name:15s} residual {resid(j) / np.sqrt(${nElec}):.3f} uV RMS, "
          f"largest moment {np.abs(j).max():5.2f} nA.m at {arc_cm[np.abs(j).argmax()]:+.1f} cm")
`;
}

export function regularizationCode(snr: number): string {
  return `${toyModel(32)}

j_true = np.zeros(61)
j_true[42] = 10.0                                 # one source, 3.7 cm right of the vertex
clean = L @ j_true
rng = np.random.default_rng(0)
noise = rng.standard_normal(32)
noise -= noise.mean()                             # average reference
noise *= np.sqrt(np.mean(clean**2)) / ${snr} / np.sqrt(np.mean(noise**2))  # SNR ${snr}
d = clean + noise

w, V = np.linalg.eigh(L @ L.T)
keep = w > 1e-12 * w.max()                        # drop the average-reference direction
w, V = w[keep], V[:, keep]
print(f"singular values from {np.sqrt(w.max()):.3f} to {np.sqrt(w.min()):.1e} uV/nA.m")


def minimum_norm(lam):
    """j = L^T (L L^T + lambda I)^+ d; lambda = 0 is the pseudo-inverse."""
    return L.T @ (V @ ((V.T @ d) / (w + lam)))


# L-curve: residual norm vs solution norm, lambda from 1e-10 to 1 times the largest eigenvalue
lams = w.max() * 10.0 ** np.arange(-10, 0.05, 0.1)
res = np.array([np.linalg.norm(d - L @ minimum_norm(lam)) for lam in lams])
sol = np.array([np.linalg.norm(minimum_norm(lam)) for lam in lams])

# Discrepancy principle: the smallest lambda whose residual reaches the noise level
lam_d = lams[np.argmax(res >= np.linalg.norm(noise))]
for name, lam in [("lambda = 0", 0.0), ("discrepancy", lam_d)]:
    j = minimum_norm(lam)
    print(f"{name:12s} residual {np.linalg.norm(d - L @ j) / np.sqrt(32):.4f} uV RMS, "
          f"largest moment {np.abs(j).max():.3g} nA.m, "
          f"error {np.linalg.norm(j - j_true) / np.linalg.norm(j_true):.3g} x the true norm")
print(f"discrepancy lambda: 10^{np.log10(lam_d / w.max()):.1f} x the largest eigenvalue")
`;
}

export function loretaCode(depthCm: number, angleDeg: number): string {
  return `${toyModel(32).replace(/\n# 61 radial sources[\s\S]*$/, '')}

# Sources on a 5 mm grid in the x-z plane, inside the brain (r <= 7.5 cm, z >= 0.5 cm), radial
step = 0.005
g = np.mgrid[-15:16, 0:16].reshape(2, -1).T * step
g = g[(np.hypot(*g.T) <= 0.075 + 1e-9) & (g[:, 1] >= 0.005 - 1e-9)]
pos = np.c_[g[:, 0], np.zeros(len(g)), g[:, 1]]
ori = pos / np.linalg.norm(pos, axis=1, keepdims=True)
L = toy_leadfield(32, pos, ori)
n = len(pos)
print(f"{n} sources")

# LORETA prior: C = W^-1, W = Omega B^T B Omega (Pascual-Marqui et al., 1994)
idx = {tuple(np.round(p / step).astype(int)): i for i, p in enumerate(g)}
B = -np.eye(n)
for (ix, iz), i in idx.items():
    for nb in [(ix + 1, iz), (ix - 1, iz), (ix, iz + 1), (ix, iz - 1)]:
        if nb in idx:
            B[i, idx[nb]] += 0.25                 # missing neighbours count as zero
omega = np.linalg.norm(L, axis=0)                 # leadfield norm of each source
C_loreta = np.linalg.inv(B.T @ B) / np.outer(omega, omega)


def estimate(C, d):
    w, V = np.linalg.eigh(L @ C @ L.T)
    keep = w > 1e-12 * w.max()
    return C @ L.T @ (V[:, keep] @ ((V[:, keep].T @ d) / (w[keep] + 1e-10 * w.max())))


# One 10 nA.m source ${depthCm} cm below the scalp, ${angleDeg} degrees from the vertex
r = 0.09 - ${depthCm / 100}
true = np.argmin(np.hypot(g[:, 0] - r * np.sin(np.deg2rad(${angleDeg})), g[:, 1] - r * np.cos(np.deg2rad(${angleDeg}))))
d = L[:, true] * 10.0
for name, C in [("minimum norm", np.eye(n)), ("LORETA", C_loreta)]:
    pk = np.abs(estimate(C, d)).argmax()
    print(f"{name:12s} peak {1000 * np.linalg.norm(g[pk] - g[true]):.0f} mm from the source, "
          f"{100 * (0.09 - np.linalg.norm(g[pk])):.1f} cm deep (true {100 * (0.09 - np.linalg.norm(g[true])):.1f})")
`;
}
