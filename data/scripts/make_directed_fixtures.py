"""Test fixtures for src/lib/dsp/directed.ts and src/lib/dsp/envelope.ts.

Reference values from statsmodels (VAR coefficients, residual covariance, order selection),
plain NumPy implementations of Granger causality, PDC, DTF and spectral Granger causality,
and mne-connectivity (envelope_correlation).

Run with MNE-Python, statsmodels and mne-connectivity installed:
    python data/scripts/make_directed_fixtures.py
Writes src/lib/dsp/__tests__/fixtures/directed_mne.json.
"""

import json
from pathlib import Path

import numpy as np
import scipy.signal
import statsmodels
import mne_connectivity
from statsmodels.tsa.api import VAR

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/directed_mne.json"
rng = np.random.default_rng(42)


def simulate(A, sd, n_times, burn=500):
    p = len(A)
    n = A[0].shape[0]
    x = np.zeros((n, n_times + burn))
    e = rng.standard_normal((n, n_times + burn)) * np.asarray(sd)[:, None]
    for t in range(n_times + burn):
        x[:, t] = e[:, t]
        for k in range(p):
            if t - k - 1 >= 0:
                x[:, t] += A[k] @ x[:, t - k - 1]
    return x[:, burn:]


def fit_ols(epochs, p, offset=None):
    """Least squares VAR(p) pooled over epochs; returns A (p, n, n) and the ML residual covariance."""
    offset = p if offset is None else offset
    X, Y = [], []
    for ep in epochs:
        n, T = ep.shape
        for t in range(offset, T):
            X.append(np.concatenate([ep[:, t - k - 1] for k in range(p)]) if p else np.zeros(0))
            Y.append(ep[:, t])
    X, Y = np.array(X), np.array(Y)
    if p:
        B = np.linalg.solve(X.T @ X, X.T @ Y)
        E = Y - X @ B
        A = np.array([B[k * n:(k + 1) * n].T for k in range(p)])
    else:
        E, A = Y, np.zeros((0, n, n))
    return A, E.T @ E / len(E)


def gc(epochs, p, target, source, conditional=True):
    n = epochs[0].shape[0]
    others = [c for c in range(n) if c not in (target, source)] if conditional else []
    full = [ep[[target, source] + others] for ep in epochs]
    red = [ep[[target] + others] for ep in epochs]
    return float(np.log(fit_ols(red, p)[1][0, 0] / fit_ols(full, p)[1][0, 0]))


def abar(A, f, sfreq):
    n = A.shape[1]
    return np.eye(n) - sum(A[k] * np.exp(-2j * np.pi * f * (k + 1) / sfreq) for k in range(len(A)))


def pdc(A, freqs, sfreq):
    out = []
    for f in freqs:
        Ab = abar(A, f, sfreq)
        out.append(np.abs(Ab) / np.sqrt((np.abs(Ab) ** 2).sum(axis=0, keepdims=True)))
    return np.array(out)


def dtf(A, freqs, sfreq):
    out = []
    for f in freqs:
        H = np.linalg.inv(abar(A, f, sfreq))
        out.append(np.abs(H) / np.sqrt((np.abs(H) ** 2).sum(axis=1, keepdims=True)))
    return np.array(out)


def spectral_gc(A, S, freqs, sfreq):
    yx, xy = [], []
    for f in freqs:
        H = np.linalg.inv(abar(A, f, sfreq))
        Sf = H @ S @ H.conj().T
        yx.append(np.log(Sf[0, 0].real / (Sf[0, 0].real - (S[1, 1] - S[0, 1] ** 2 / S[0, 0]) * abs(H[0, 1]) ** 2)))
        xy.append(np.log(Sf[1, 1].real / (Sf[1, 1].real - (S[0, 0] - S[0, 1] ** 2 / S[1, 1]) * abs(H[1, 0]) ** 2)))
    return np.array(yx), np.array(xy)


sfreq = 200.0
# Three-node chain X -> Y -> Z with an oscillation in X, order 2
A_true = [
    np.array([[0.9, 0.0, 0.0], [0.4, 0.5, 0.0], [0.0, 0.4, 0.5]]),
    np.array([[-0.5, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, -0.2]]),
]
data = simulate(A_true, [1.0, 1.0, 1.0], 1000)
data -= data.mean(axis=1, keepdims=True)
epochs = [data]

res = VAR(data.T).fit(3, trend="n")
A_sm = np.array([res.coefs[k] for k in range(3)])
sel = VAR(data.T).select_order(8, trend="n")
ics = {"aic": [], "bic": []}
# statsmodels' select_order fits every order (0..maxlags) on the samples from maxlags on
for crit in ("aic", "bic"):
    ics[crit] = [float(v) for v in sel.ics[crit]]

A_ols, S_ols = fit_ols(epochs, 3)
assert np.allclose(A_ols, A_sm, atol=1e-10), "OLS fit differs from statsmodels"
assert np.allclose(S_ols, res.sigma_u_mle, atol=1e-10)

freqs = [0.0, 5.0, 12.5, 30.0, 61.0, 100.0]

# Two epochs, demeaned per epoch
ep2 = [data[:, :500] - data[:, :500].mean(1, keepdims=True), data[:, 500:] - data[:, 500:].mean(1, keepdims=True)]
A2, S2 = fit_ols(ep2, 2)

# Bivariate model for spectral GC
biv = data[:2]
A_b, S_b = fit_ols([biv], 4)
spec_freqs = np.linspace(0, sfreq / 2, 201)
yx, xy = spectral_gc(A_b, S_b, spec_freqs, sfreq)

# Envelope correlation: three band-limited signals, the second partly mixed with the first
base = [scipy.signal.sosfiltfilt(scipy.signal.butter(4, [8, 12], "bandpass", fs=sfreq, output="sos"), rng.standard_normal(1500)) for _ in range(3)]
sig = np.array([base[0], base[1] + 0.6 * base[0], base[2]])
analytic = scipy.signal.hilbert(sig, axis=-1)
aec = {}
for orth in (False, "pairwise"):
    for log in (False, True):
        c = mne_connectivity.envelope_correlation(analytic[np.newaxis], orthogonalize=orth, log=log).get_data(output="dense")[0, :, :, 0]
        c = np.triu(c) + np.triu(c, 1).T  # mne-connectivity stores the upper triangle
        aec[f"{orth}_{log}"] = c.tolist()
c_abs = mne_connectivity.envelope_correlation(analytic[np.newaxis], orthogonalize="pairwise", absolute=False).get_data(output="dense")[0, :, :, 0]
aec["pairwise_False_signed"] = (np.triu(c_abs) + np.triu(c_abs, 1).T).tolist()

fx = {
    "versions": {"statsmodels": statsmodels.__version__, "mne_connectivity": mne_connectivity.__version__, "numpy": np.__version__},
    "sfreq": sfreq,
    "data": data.tolist(),
    "var3": {"p": 3, "A": A_sm.tolist(), "sigma": res.sigma_u_mle.tolist()},
    "order": {"maxp": 8, "aic": ics["aic"], "bic": ics["bic"], "pAic": int(sel.aic), "pBic": int(sel.bic)},
    "epochs2": {"p": 2, "split": 500, "A": A2.tolist(), "sigma": S2.tolist()},
    "gc": {
        "p": 3,
        "conditional": [[0.0 if i == j else gc(epochs, 3, i, j, True) for j in range(3)] for i in range(3)],
        "pairwise": [[0.0 if i == j else gc(epochs, 3, i, j, False) for j in range(3)] for i in range(3)],
        "reversed_conditional": [[0.0 if i == j else gc([data[:, ::-1].copy()], 3, i, j, True) for j in range(3)] for i in range(3)],
    },
    "freqs": freqs,
    "pdc": pdc(A_sm, freqs, sfreq).tolist(),
    "dtf": dtf(A_sm, freqs, sfreq).tolist(),
    "spectral": {"p": 4, "freqs": spec_freqs.tolist(), "yToX": yx.tolist(), "xToY": xy.tolist(),
                 "gc_yx": gc([biv], 4, 0, 1, False), "gc_xy": gc([biv], 4, 1, 0, False)},
    "aec": {"re": analytic.real.tolist(), "im": analytic.imag.tolist(), **aec},
}
OUT.write_text(json.dumps(fx, separators=(",", ":")))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")
print("orders", sel.aic, sel.bic, "spectral mean vs time:", yx.mean(), fx["spectral"]["gc_yx"], xy.mean(), fx["spectral"]["gc_xy"])
