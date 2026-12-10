"""Reference values for src/lib/dsp/ica.ts (test fixture).

Three known sources (a sparse Laplacian 'blink-like' signal, a uniform sub-Gaussian signal and a
10 Hz sinusoid) mixed into three channels. scikit-learn's FastICA (parallel, logcosh, unit-variance
whitening) unmixes them; the browser implementation must recover the same sources up to sign and
order. PCA variances come from NumPy.

Run:  python data/scripts/make_ica_fixtures.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import FastICA

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/ica_fastica.json"

rng = np.random.default_rng(7)
n = 1500
t = np.arange(n) / 250.0
S = np.vstack([
    rng.laplace(size=n) ** 3 / 6,            # sparse, super-Gaussian
    rng.uniform(-1.7, 1.7, size=n),          # sub-Gaussian
    np.sin(2 * np.pi * 10 * t),              # sinusoid (sub-Gaussian)
])
A = np.array([[1.0, 0.6, 0.3], [0.5, 1.0, 0.7], [0.2, 0.4, 1.0]])
X = A @ S
w_init = rng.standard_normal((3, 3))

ica = FastICA(n_components=3, algorithm="parallel", whiten="unit-variance", fun="logcosh",
              w_init=w_init, max_iter=1000, tol=1e-8)
src = ica.fit_transform(X.T).T

Xc = X - X.mean(1, keepdims=True)
evals = np.sort(np.linalg.eigvalsh(Xc @ Xc.T / n))[::-1]

OUT.write_text(json.dumps({
    "X": np.round(X, 12).tolist(),
    "S_true": S.tolist(),
    "w_init": w_init.tolist(),
    "sklearn_sources": src.tolist(),
    "pca_variances": evals.tolist(),
}))
print("wrote", OUT)
