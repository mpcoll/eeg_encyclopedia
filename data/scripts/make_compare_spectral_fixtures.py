"""Reference values from MNE-Python / SciPy for src/lib/dsp/arProcess.ts (compare-spectral page).

Run from the repository root:
    python data/scripts/make_compare_spectral_fixtures.py

Writes src/lib/dsp/__tests__/fixtures/compare_spectral_mne.json.
"""

import json
from pathlib import Path

import mne
import numpy as np
from mne.time_frequency import psd_array_multitaper
from scipy.signal import butter, freqz, lfilter

OUT = Path("src/lib/dsp/__tests__/fixtures/compare_spectral_mne.json")
fs = 128.0
rng = np.random.default_rng(3)


def ar2(f0, r):
    w = 2 * np.pi * f0 / fs
    return [2 * r * np.cos(w), -r * r]


components = [([0.99], 0.5), ([0.9], 1.0), (ar2(10, 0.985), 0.35)]
b, a = butter(4, 40, fs=fs)
white = 0.003

# Analytic PSD (one-sided, unit^2/Hz)
f = np.array([0.5, 2.0, 10.0, 21.0, 40.0, 55.0, 63.0])
w = 2 * np.pi * f / fs
p = sum(s**2 / np.abs(1 - sum(ak * np.exp(-1j * w * (k + 1)) for k, ak in enumerate(c))) ** 2 for c, s in components)
_, h = freqz(b, a, worN=f, fs=fs)
psd_true = 2 * (p * np.abs(h) ** 2 + white**2) / fs

# A signal with a steep spectrum, and multitaper estimates
x = np.zeros(2512)
for c, s in components:
    x += lfilter([1], [1] + [-ak for ak in c], s * rng.standard_normal(2512))
x = lfilter(b, a, x)[2000:] + white * rng.standard_normal(512)
mt = {}
for bw in (2.0, 4.0):
    for adaptive in (False, True):
        psd, freqs = psd_array_multitaper(x, fs, bandwidth=bw, adaptive=adaptive, normalization="full", verbose="error")
        mt[f"bw{bw:g}_{'adaptive' if adaptive else 'eig'}"] = psd.tolist()

short = rng.standard_normal(50)
fixture = {
    "mne_version": mne.__version__,
    "sfreq": fs,
    "components": [{"a": list(map(float, c)), "sigma": s} for c, s in components],
    "filter": {"b": b.tolist(), "a": a.tolist()},
    "white": white,
    "f": f.tolist(),
    "psd_true": psd_true.tolist(),
    "signal": x.tolist(),
    "freqs": freqs.tolist(),
    "multitaper": mt,
    "lfilter_in": short.tolist(),
    "lfilter_out": lfilter(b, a, short).tolist(),
}
OUT.write_text(json.dumps(fixture))
print(f"Wrote {OUT} (MNE {mne.__version__})")
