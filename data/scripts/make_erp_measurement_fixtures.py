"""Reference values for src/lib/dsp/erpMeasures.ts (test fixture).

A deterministic ERP-like waveform (sum of Gaussian bumps plus a fixed ripple) at 250 Hz from
-0.2 to 0.8 s. Peaks come from mne.Evoked.get_peak, mean amplitudes from Evoked.crop, areas and
fractional latencies from NumPy/SciPy, using the definitions documented in erpMeasures.ts.

Run:  python data/scripts/make_erp_measurement_fixtures.py
"""
import json
from pathlib import Path

import mne
import numpy as np
from scipy.integrate import cumulative_trapezoid

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/erp_measures.json"

sfreq = 250.0
times = np.arange(-50, 201) / sfreq  # -0.2 ... 0.8 s, 251 samples


def bump(a, mu, sd):
    return a * np.exp(-((times - mu) ** 2) / (2 * sd**2))


x = (bump(-4.0, 0.10, 0.02) + bump(3.0, 0.18, 0.03) + bump(8.0, 0.40, 0.08)
     + 0.6 * np.sin(2 * np.pi * 11 * times) * np.exp(-((times - 0.3) ** 2) / 0.05))
evoked = mne.EvokedArray(x[np.newaxis] * 1e-6, mne.create_info(["Pz"], sfreq, "eeg"), tmin=times[0], verbose=False)

windows = [
    {"t0": 0.3, "t1": 0.6, "pol": "pos"},
    {"t0": 0.06, "t1": 0.14, "pol": "neg"},
    {"t0": 0.14, "t1": 0.24, "pol": "pos"},
]


def win(t0, t1):
    return (times >= t0 - 1e-9) & (times <= t1 + 1e-9)


def fal(t0, t1, frac, pol):
    m = win(t0, t1)
    s = 1 if pol == "pos" else -1
    r = np.maximum(s * x[m], 0)
    cum = cumulative_trapezoid(r, times[m], initial=0)
    target = frac * cum[-1]
    j = int(np.argmax(cum >= target))
    f = (target - cum[j - 1]) / (cum[j] - cum[j - 1])
    return float(times[m][j - 1] + f * (times[m][j] - times[m][j - 1]))


def fpl(t0, t1, frac, pol):
    m = np.flatnonzero(win(t0, t1))
    s = 1 if pol == "pos" else -1
    ipk = m[np.argmax(s * x[m])]
    target = frac * s * x[ipk]
    for i in range(ipk, m[0], -1):
        hi, lo = s * x[i], s * x[i - 1]
        if lo < target <= hi:
            return float(times[i - 1] + (target - lo) / (hi - lo) * (times[i] - times[i - 1]))
    return None


cases = []
for w in windows:
    t0, t1, pol = w["t0"], w["t1"], w["pol"]
    _, lat, amp = evoked.get_peak(tmin=t0, tmax=t1, mode=pol, return_amplitude=True)
    m = win(t0, t1)
    mean_mne = float(evoked.copy().crop(t0, t1).data.mean() * 1e6)
    cases.append({
        **w,
        "peak_amplitude": float(amp * 1e6),
        "peak_latency": float(lat),
        "mean_amplitude": mean_mne,
        "area_positive": float(np.trapezoid(np.maximum(x[m], 0), times[m])),
        "area_negative": float(np.trapezoid(np.minimum(x[m], 0), times[m])),
        "area_signed": float(np.trapezoid(x[m], times[m])),
        "area_unsigned": float(np.trapezoid(np.abs(x[m]), times[m])),
        "fal50": fal(t0, t1, 0.5, pol),
        "fal25": fal(t0, t1, 0.25, pol),
        "fpl50": fpl(t0, t1, 0.5, pol),
    })

# Jackknife: one-sample t of leave-one-out scores, corrected by (n - 1), and Smulders' retrieval.
rng = np.random.default_rng(3)
d = rng.normal(0.02, 0.03, 10)  # single-subject latency differences
J = np.array([(d.sum() - di) / 9 for di in d])
from scipy import stats

t_unc = stats.ttest_1samp(J, 0).statistic
OUT.write_text(json.dumps({
    "sfreq": sfreq,
    "times": times.tolist(),
    "x": x.tolist(),
    "cases": cases,
    "jackknife": {"d": d.tolist(), "J": J.tolist(), "t_uncorrected": float(t_unc),
                  "t_corrected": float(t_unc / 9), "t_direct": float(stats.ttest_1samp(d, 0).statistic),
                  "retrieved": (10 * J.mean() - 9 * J).tolist()},
}, indent=1))
print("wrote", OUT)
for c in cases:
    print(c)
