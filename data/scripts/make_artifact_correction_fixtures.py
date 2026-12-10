"""Reference values for src/lib/dsp/artifactCorrection.ts.

- EOG regression coefficients and corrected data from MNE's EOGRegression (continuous and epochs).
- Step-function maxima (ERPLAB pop_artstep definition), peak-to-peak.
- A NumPy implementation of the same simplified ASR as the TypeScript code (plain covariance,
  median/MAD threshold, centred windows, raised-cosine blending), to check the port.

Writes src/lib/dsp/__tests__/fixtures/artifact_correction.json.
Run with a venv that has mne 1.13.
"""

import json
from pathlib import Path

import mne
import numpy as np
from scipy.linalg import sqrtm

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/artifact_correction.json"
rng = np.random.default_rng(7)
sfreq = 100.0


def step_max(x, win, step):
    half = win // 2
    best = 0.0
    s = 0
    while s + 2 * half <= len(x):
        a = x[s : s + half].mean()
        b = x[s + half : s + 2 * half].mean()
        best = max(best, abs(b - a))
        s += step
    return best


# ---------- small synthetic EEG + EOG ----------
n = 2000
t = np.arange(n) / sfreq
veog = np.zeros(n)
for c in [3.0, 7.5, 12.2, 16.0]:
    veog += 120 * np.exp(-0.5 * ((t - c) / 0.08) ** 2)
heog = 40 * np.sign(np.sin(2 * np.pi * 0.13 * t)) + 3 * rng.standard_normal(n)
veog += 3 * rng.standard_normal(n)
brain = rng.standard_normal((4, n)).cumsum(axis=1) * 0.3
brain -= brain.mean(axis=1, keepdims=True)
prop = np.array([[0.6, 0.1], [0.4, 0.05], [0.2, -0.15], [0.05, 0.02]])
eeg = brain + prop @ np.vstack([veog, heog]) + rng.standard_normal((4, n))

ch_names = ["Fp1", "Fz", "F7", "Pz", "VEOG", "HEOG"]
info = mne.create_info(ch_names, sfreq, ["eeg"] * 4 + ["eog"] * 2)
data = np.vstack([eeg, veog, heog]) * 1e-6
raw = mne.io.RawArray(data, info, verbose=False)
raw.set_eeg_reference([], verbose=False)  # mark the (simulated) data as already referenced
reg = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(raw)
clean = reg.apply(raw.copy()).get_data(picks="eeg") * 1e6

events = np.array([[i, 0, 1] for i in range(50, n - 150, 150)])
epochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8, baseline=None, preload=True, verbose=False)
reg_ep = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(epochs)

# ---------- simplified ASR reference ----------
C = 6
na = 3000
ta = np.arange(na) / sfreq
mix = rng.standard_normal((C, C))
calib = mix @ rng.standard_normal((C, na))
X = mix @ rng.standard_normal((C, na))
burst = np.zeros(na)
burst[1200:1350] = 25 * np.sin(2 * np.pi * 9 * ta[1200:1350])
X += np.outer([3, 2.5, 1, 0.5, 0.2, 0.1], burst)


def cov(Y, i0=0, i1=None):
    Y = Y[:, i0:i1]
    return Y @ Y.T / Y.shape[1]


def eigh_sorted(A):
    w, V = np.linalg.eigh(A)
    o = np.argsort(w)
    return w[o], V[:, o]


def shaping_taps(fs, n_taps=65):
    """Same linear-phase FIR as asrShapingTaps (clean_asr's spectral shaping, approximated)."""
    nyq = fs / 2
    f = [0, 2, 3, 13, 16, 40, min(80, nyq - 1), nyq]
    a = [3, 0.75, 0.33, 0.33, 1, 1, 3, 3]
    L = 512
    half = (n_taps - 1) / 2
    gains = np.interp(np.arange(L // 2 + 1) * fs / L, f, a)
    taps = []
    for k in range(n_taps):
        m = k - half
        j = np.arange(1, L // 2)
        h = gains[0] + 2 * np.sum(gains[1 : L // 2] * np.cos(2 * np.pi * j * m / L)) + gains[L // 2] * np.cos(np.pi * m)
        w = 0.5 - 0.5 * np.cos(2 * np.pi * (k + 1) / (n_taps + 1))
        taps.append(h / L * w)
    return np.array(taps)


def shape(Y):
    taps = shaping_taps(sfreq)
    return np.array([np.convolve(y, taps, mode="same") for y in Y])


def asr_calibrate(Y, cutoff, win=0.5, overlap=0.66):
    Y = shape(Y)
    M = np.real(sqrtm(cov(Y)))
    _, V = eigh_sorted(M)
    N = round(win * sfreq)
    step = max(1, round(N * (1 - overlap)))
    act = V.T @ Y
    thr = []
    for c in range(Y.shape[0]):
        rms = [np.sqrt(np.mean(act[c, s : s + N] ** 2)) for s in range(0, Y.shape[1] - N + 1, step)]
        rms = np.sort(np.array(rms))
        q = lambda p: rms[min(len(rms) - 1, max(0, int(np.floor(p * (len(rms) - 1) + 0.5))))]
        mu = q(0.5)
        sig = (mu - q(0.15)) / 1.0364
        thr.append(mu + cutoff * sig)
    T = np.diag(thr) @ V.T
    return M, T


def asr_process(Y, M, T, win=0.5, step_sec=0.25, max_dims=0.66):
    Ys = shape(Y)
    Cc, nn = Y.shape
    N = round(win * sfreq)
    step = max(1, round(step_sec * sfreq))
    max_remove = int(np.floor(max_dims * Cc))
    updates = list(range(0, nn, step))
    if updates[-1] != nn - 1:
        updates.append(nn - 1)
    Rs, removed = [], []
    for u in updates:
        i0 = max(0, min(nn - N, u - N // 2))
        D, V = eigh_sorted(cov(Ys, i0, min(nn, i0 + N)))
        thr = np.sum((T @ V) ** 2, axis=0)
        keep = (D < thr) | (np.arange(Cc) < Cc - max_remove)
        removed.append(int((~keep).sum()))
        if keep.all():
            Rs.append(np.eye(Cc))
        else:
            VtM = (V.T @ M) * keep[:, None]
            Rs.append(M @ np.linalg.pinv(VtM) @ V.T)
    out = np.zeros_like(Y)
    out[:, 0] = Rs[0] @ Y[:, 0]
    for k in range(1, len(updates)):
        a, b = updates[k - 1], updates[k]
        tt = np.arange(a + 1, b + 1)
        w = (1 - np.cos(np.pi * (tt - a) / (b - a))) / 2
        out[:, tt] = w * (Rs[k] @ Y[:, tt]) + (1 - w) * (Rs[k - 1] @ Y[:, tt])
    return out, removed


M, T = asr_calibrate(calib, cutoff=5)
Y, removed = asr_process(X, M, T)

sym = rng.standard_normal((5, 5))
sym = sym @ sym.T
w, V = eigh_sorted(sym)

fixture = {
    "sfreq": sfreq,
    "eeg": np.round(eeg, 6).tolist(),
    "eog": np.round(np.vstack([veog, heog]), 6).tolist(),
    "coef_raw": reg.coef_.tolist(),
    "clean_raw_first100": np.round(clean[:, :100], 6).tolist(),
    "epoch_starts": [int(e[0] - 20) for e in events],
    "epoch_len": len(epochs.times),
    "coef_epochs": reg_ep.coef_.tolist(),
    "step": {
        "win": 20,
        "step": 5,
        "values": [step_max(veog, 20, 5), step_max(heog, 20, 5), step_max(eeg[3], 20, 5)],
        "ptp": [float(np.ptp(veog)), float(np.ptp(heog))],
    },
    "asr": {
        "calib": np.round(calib, 8).tolist(),
        "X": np.round(X, 8).tolist(),
        "cutoff": 5,
        "Y_samples": {str(i): Y[:, i].tolist() for i in [0, 500, 1210, 1275, 1340, 2000, na - 1]},
        "removed": removed,
    },
    "sym": {"A": sym.tolist(), "values": w.tolist(), "sqrtm": np.real(sqrtm(sym)).tolist()},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixture))
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
print("coef_raw", np.round(reg.coef_, 4))
print("removed", removed[40:60])
