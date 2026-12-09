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

# zero_mean=False matches mne.time_frequency.morlet's default (and MNE < 1.8);
# tfr_array_morlet and Epochs.compute_tfr default to zero_mean=True since 1.8.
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

# ---------------------------------------------------------------------------
# Multitaper (DPSS) reference values: src/lib/dsp/__tests__/fixtures/multitaper_mne.json
from mne.time_frequency import tfr_array_multitaper  # noqa: E402
from scipy.signal.windows import dpss  # noqa: E402

OUT_MT = Path("src/lib/dsp/__tests__/fixtures/multitaper_mne.json")
mt_freqs = np.array([6.0, 15.0, 30.0])
mt_cycles = np.array([3.0, 6.0, 9.0])
mt_power = tfr_array_multitaper(
    data, sfreq, mt_freqs, n_cycles=mt_cycles, time_bandwidth=4.0, output="avg_power"
)
tapers, ratios = dpss(101, 3.0, 5, sym=False, return_ratios=True)
fixture_mt = {
    "mne_version": mne.__version__,
    "sfreq": sfreq,
    "freqs": mt_freqs.tolist(),
    "n_cycles": mt_cycles.tolist(),
    "time_bandwidth": 4.0,
    "trials": data[:, 0, :].tolist(),
    "power": mt_power[0].tolist(),
    "dpss_101_nw3_k5": {"tapers": tapers.tolist(), "ratios": ratios.tolist()},
}
OUT_MT.write_text(json.dumps(fixture_mt))
print(f"Wrote {OUT_MT}")

# ---------------------------------------------------------------------------
# Power spectra (Welch, periodogram, multitaper): src/lib/dsp/__tests__/fixtures/spectrum_mne.json
from mne.time_frequency import psd_array_multitaper, psd_array_welch  # noqa: E402

OUT_PSD = Path("src/lib/dsp/__tests__/fixtures/spectrum_mne.json")
n_sig = 999  # odd and not a power of two
t_sig = np.arange(n_sig) / sfreq
sig = rng.standard_normal(n_sig) + 2 * np.sin(2 * np.pi * 10 * t_sig) + np.sin(2 * np.pi * 23.3 * t_sig + 1)
cases = {
    "welch_default": psd_array_welch(sig, sfreq, verbose="error"),
    "welch_hann_median": psd_array_welch(
        sig, sfreq, n_fft=200, n_per_seg=150, n_overlap=75, window="hann", average="median", verbose="error"
    ),
    "periodogram_boxcar": psd_array_welch(sig, sfreq, n_fft=n_sig, n_per_seg=n_sig, window="boxcar", verbose="error"),
    "multitaper_bw2": psd_array_multitaper(sig, sfreq, bandwidth=2.0, normalization="full", verbose="error"),
    "multitaper_default": psd_array_multitaper(sig, sfreq, normalization="full", verbose="error"),
}
fixture_psd = {
    "mne_version": mne.__version__,
    "sfreq": sfreq,
    "signal": sig.tolist(),
    **{k: {"psd": p.tolist(), "freqs": f.tolist()} for k, (p, f) in cases.items()},
}
OUT_PSD.write_text(json.dumps(fixture_psd))
print(f"Wrote {OUT_PSD}")
