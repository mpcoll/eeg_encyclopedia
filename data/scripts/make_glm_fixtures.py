"""Test fixtures for src/lib/dsp/glm.ts (mass-univariate OLS and time-expanded regression).

Writes src/lib/dsp/__tests__/fixtures/glm_mne.json with:
  * ols: a small epochs data set (60 trials x 1 channel x 25 times) and a design matrix with an
    intercept, a two-level factor and a continuous covariate, fitted with
    mne.stats.linear_regression (beta, stderr, t_val);
  * rerp: a continuous recording (2 channels, 100 Hz) with two overlapping event types and a
    covariate, fitted with mne.stats.linear_regression_raw, without and with segment rejection.

Run with MNE-Python 1.13:  python data/scripts/make_glm_fixtures.py
"""
import json
from pathlib import Path

import mne
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/glm_mne.json"
rng = np.random.default_rng(42)
mne.set_log_level("error")


def r(a, d=10):
    return np.round(np.asarray(a, dtype=float), d).tolist()


# ---- OLS on epochs ---------------------------------------------------------------------------
n, T = 60, 25
cond = rng.integers(0, 2, n)
cov = rng.normal(500, 80, n)
X = np.column_stack([np.ones(n), np.where(cond == 1, 1.0, -1.0), (cov - cov.mean()) / 100])
times = np.arange(T) / 50
true = np.vstack([np.sin(2 * np.pi * 2 * times), 0.5 * np.cos(2 * np.pi * 3 * times), 0.3 * times])
Y = X @ true + 0.4 * rng.standard_normal((n, T))
info = mne.create_info(["Cz"], 50.0, "eeg")
epochs = mne.EpochsArray(Y[:, None, :] * 1e-6, info, tmin=0.0)
names = ["intercept", "cond", "cov"]
lm = mne.stats.linear_regression(epochs, X, names)
ols = dict(
    X=r(X), Y=r(Y), n=n, p=3, m=T, names=names,
    beta=[r(lm[k].beta.data[0] * 1e6) for k in names],
    stderr=[r(lm[k].stderr.data[0] * 1e6) for k in names],
    t=[r(lm[k].t_val.data[0]) for k in names],
)

# ---- time-expanded regression on continuous data ------------------------------------------------
sf = 100.0
nS = 4000
stim = np.cumsum(rng.integers(60, 100, 40)) + 50  # SOA 0.6-1.0 s
stim = stim[stim < nS - 150]
rt = rng.integers(25, 60, len(stim))  # response 250-600 ms after the stimulus
resp = stim + rt
kind = rng.integers(0, 2, len(stim))  # two stimulus types
k_t = np.arange(0, 81) / sf
k_stim = 4 * np.exp(-((k_t - 0.3) ** 2) / (2 * 0.08**2))
k_resp = -3 * np.exp(-((np.arange(-30, 31) / sf) ** 2) / (2 * 0.05**2))
y = np.zeros((2, nS))
for s, kd in zip(stim, kind):
    y[0, s : s + 81] += k_stim * (1.5 if kd else 1.0)
    y[1, s : s + 81] += 0.5 * k_stim
for rr in resp:
    y[0, rr - 30 : rr + 31] += k_resp
    y[1, rr - 30 : rr + 31] += 0.2 * k_resp
y += 0.5 * rng.standard_normal((2, nS))
y[1, 1500:1530] += np.linspace(0, 60, 30)  # an artifact to reject
events = np.vstack([np.column_stack([stim, np.zeros_like(stim), np.where(kind, 2, 1)]),
                    np.column_stack([resp, np.zeros_like(resp), np.full_like(resp, 3)])])
events = events[np.argsort(events[:, 0], kind="stable")]
rtcov = np.zeros(len(events))
is_resp = events[:, 2] == 3
order_rt = rt[np.argsort(resp)]
rtcov[is_resp] = (order_rt - order_rt.mean()) / 10
info2 = mne.create_info(["C1", "C2"], sf, "eeg")
raw = mne.io.RawArray(y * 1e-6, info2)
event_id = dict(a=1, b=2, resp=3)
tmin = dict(a=-0.1, b=-0.1, resp=-0.3, rtslope=-0.3)
tmax = dict(a=0.8, b=0.8, resp=0.3, rtslope=0.3)
out = {}
for label, reject in (("plain", None), ("reject", dict(eeg=30e-6))):
    ev = mne.stats.linear_regression_raw(raw, events, event_id, tmin=tmin, tmax=tmax,
                                         covariates=dict(rtslope=rtcov), reject=reject, tstep=1.0)
    out[label] = {k: [r(v.data[c] * 1e6) for c in range(2)] for k, v in ev.items()}
    out[label + "_tmin"] = {k: float(v.times[0]) for k, v in ev.items()}

rerp = dict(sfreq=sf, data=r(y), events=events.tolist(), rtcov=r(rtcov), tmin=tmin, tmax=tmax,
            reject_eeg_uv=30.0, tstep=1.0, **out)

OUT.write_text(json.dumps(dict(mne_version=mne.__version__, ols=ols, rerp=rerp)))
print(OUT, OUT.stat().st_size // 1024, "kB")
