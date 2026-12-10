"""Fixture for the multi-source (multiple-constraint) and nulling beamformer tests.

A direct NumPy implementation of W = (G^T C^-1 G)^-1 G^T C^-1 with make_lcmv's conventions (average
reference, whitening with the noise covariance at rank n - 1, loading of the whitened data covariance
with reg x trace / n), on a small random problem, written to
src/lib/dsp/__tests__/fixtures/beamformer_multi.json. Needs only NumPy:

    python data/scripts/make_multisource_fixture.py
"""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
n, p, reg = 12, 30, 0.05
G = rng.standard_normal((n, p))
A = 0.3 * rng.standard_normal((n, 40))
P = np.eye(n) - 1.0 / n
N = P @ (A @ A.T + np.eye(n)) @ P
s1, s2, rho = 3, 17, 0.9
g1, g2 = P @ G[:, s1], P @ G[:, s2]
C = N + 4.0 * (np.outer(g1, g1) + np.outer(g2, g2) + rho * (np.outer(g1, g2) + np.outer(g2, g1)))
pos = rng.standard_normal((p, 3))
nlh = 15

lam, U = np.linalg.eigh(P @ N @ P)
Wh = (U[:, 1:] / np.sqrt(lam[1:])).T
Gw = Wh @ (P @ G)
Cw = Wh @ (P @ C @ P) @ Wh.T
Cinv = np.linalg.inv(Cw + reg * np.trace(Cw) / n * np.eye(n - 1))
CG = Cinv @ Gw


def weights_white(idx):
    Am = Gw[:, idx].T @ CG[:, idx]
    return np.linalg.solve(Am, CG[:, idx].T)  # k x r


def weights(idx):
    return weights_white(idx) @ Wh  # k x n, channel space


partner = [(j + 15) % p for j in range(p)]
db, noise = [], []
for j in range(p):
    w = weights_white([j, partner[j]])[0]
    noise.append(float(w @ w))
    db.append(float(10 * np.log10((w @ Cw @ w) / (w @ w))))
single_db = []
for j in range(p):
    w = weights_white([j])[0]
    single_db.append(float(10 * np.log10((w @ Cw @ w) / (w @ w))))
w1, w2 = weights_white([s1, s2])
c = np.array([[w1 @ Cw @ w1, w1 @ Cw @ w2], [w2 @ Cw @ w1, w2 @ Cw @ w2]])
nn = np.array([[w1 @ w1, w1 @ w2], [w2 @ w1, w2 @ w2]])
s = c - nn
mirror = pos * [-1, 1, 1]
mir = np.empty(p, int)
mir[:nlh] = nlh + np.argmin(((mirror[:nlh, None] - pos[None, nlh:]) ** 2).sum(-1), axis=1)
mir[nlh:] = np.argmin(((mirror[nlh:, None] - pos[None, :nlh]) ** 2).sum(-1), axis=1)

out = {
    "about": "Random 12-channel, 30-source problem; multiple-constraint LCMV computed directly with NumPy (data/scripts/make_multisource_fixture.py).",
    "n": n, "p": p, "reg": reg, "s1": s1, "s2": s2, "nlh": nlh,
    "G": G.tolist(), "N": N.tolist(), "C": C.tolist(), "pos": pos.tolist(),
    "W_single": weights([s1]).tolist(),
    "W_pair": weights([s1, s2]).tolist(),
    "W_triple": weights([5, s1, s2]).tolist(),
    "partner": partner, "db_pair_map": db, "noise_pair_map": noise, "db_single_map": single_db,
    "pair": {"p": [float(c[0, 0]), float(c[1, 1])], "rho": float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])),
             "rho_source": float(s[0, 1] / np.sqrt(s[0, 0] * s[1, 1]))},
    "mirror": mir.tolist(),
}
dest = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/beamformer_multi.json"
dest.write_text(json.dumps(out, separators=(",", ":")))
print("wrote", dest, dest.stat().st_size, "bytes")
