"""Reference values from MNE-Python for testing the browser DSP code (src/lib/dsp).

Run from the repository root:
    python data/scripts/make_dsp_fixtures.py

Writes src/lib/dsp/__tests__/fixtures/morlet_mne.json.
"""

import json
from pathlib import Path

import mne
import numpy as np
from mne.time_frequency import fwhm, morlet, tfr_array_morlet

OUT = Path("src/lib/dsp/__tests__/fixtures/morlet_mne.json")

rng = np.random.default_rng(0)
sfreq = 100.0
n_trials, n_times = 3, 300
t = np.arange(n_times) / sfreq
# Noise plus a 10 Hz oscillation with a fixed phase, so ITC is non-trivial.
data = rng.standard_normal((n_trials, 1, n_times)) + np.sin(2 * np.pi * 10 * t)
freqs = np.array([4.0, 10.0, 25.0])
n_cycles = np.array([3.0, 5.0, 7.0])

# zero_mean=False matches Epochs.compute_tfr(method="morlet"); note that
# tfr_array_morlet itself defaults to zero_mean=True.
kw = dict(n_cycles=n_cycles, zero_mean=False)
power = tfr_array_morlet(data, sfreq, freqs, output="avg_power", **kw)
itc = tfr_array_morlet(data, sfreq, freqs, output="itc", **kw)
w10 = morlet(sfreq, [10.0], n_cycles=5.0)[0]
w4_zm = morlet(sfreq, [4.0], n_cycles=2.0, zero_mean=True)[0]

fixture = {
    "mne_version": mne.__version__,
    "sfreq": sfreq,
    "freqs": freqs.tolist(),
    "n_cycles": n_cycles.tolist(),
    "trials": data[:, 0, :].tolist(),
    "power": power[0].tolist(),  # (n_freqs, n_times)
    "itc": itc[0].tolist(),
    "wavelet_10hz_5cyc": {"re": w10.real.tolist(), "im": w10.imag.tolist()},
    "wavelet_4hz_2cyc_zero_mean": {"re": w4_zm.real.tolist(), "im": w4_zm.imag.tolist()},
    "fwhm_10hz_7cyc": float(fwhm(10.0, 7.0)),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixture))
print(f"Wrote {OUT} (MNE {mne.__version__})")
