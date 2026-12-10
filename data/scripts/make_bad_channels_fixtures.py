"""Reference values for src/lib/dsp/badChannels.ts (preprocessing/bad-channels page).

Writes src/lib/dsp/__tests__/fixtures/bad_channels.json with:
- pyprep's noisy-channel metrics (deviation, high-frequency noise, windowed maximum correlations)
  on a small simulated recording, together with the exact arrays pyprep scored (its detrended,
  average-referenced data and its 50 Hz low-passed copy), so the browser code can be checked
  against pyprep on identical inputs;
- MNE's spherical-spline interpolation of two bad channels (interpolate_bads);
- MNE's electrical distance matrix (compute_bridged_electrodes, filtering disabled).

Run with MNE 1.13 and pyprep 0.10:  python data/scripts/make_bad_channels_fixtures.py
"""

import json
from pathlib import Path

import mne
import numpy as np
import pyprep

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/bad_channels.json"
SFREQ = 256.0
NAMES = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1"]


def unit_positions(names):
    """Template positions projected on a unit sphere centred at the origin."""
    mont = mne.channels.make_standard_montage("standard_1020")
    pos = mont.get_positions()["ch_pos"]
    xyz = np.array([pos[n] for n in names])
    xyz -= np.array([0.0, 0.0, 0.04])  # roughly centre the template head on its sphere
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def make_raw(data_uv, names, u):
    info = mne.create_info(names, SFREQ, "eeg")
    raw = mne.io.RawArray(data_uv * 1e-6, info, verbose=False)
    mont = mne.channels.make_dig_montage(ch_pos=dict(zip(names, u * 0.09)), coord_frame="head")
    raw.set_montage(mont, verbose=False)
    return raw


def r(a, digits=9):
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def main():
    rng = np.random.default_rng(7)
    u = unit_positions(NAMES)
    n_ch, n = len(NAMES), int(3 * SFREQ)
    t = np.arange(n) / SFREQ

    # Simulated recording: a shared 10 Hz rhythm with a smooth topography, plus independent noise;
    # Fp2 carries large broadband noise (bad by deviation), O1 carries 70 Hz noise (high-frequency).
    topo = 0.5 + 0.5 * u[:, 1] * -1  # larger at the back
    shared = 20 * np.sin(2 * np.pi * 10 * t) + 8 * np.sin(2 * np.pi * 6 * t + 1)
    data = topo[:, None] * shared[None, :] + 4 * rng.standard_normal((n_ch, n))
    data[NAMES.index("Fp2")] += 150 * rng.standard_normal(n)
    data[NAMES.index("O1")] += 25 * np.sin(2 * np.pi * 70 * t)

    raw = make_raw(data, NAMES, u)
    nc = pyprep.NoisyChannels(raw, do_detrend=True, random_state=1)
    nc.find_bad_by_deviation()
    nc.find_bad_by_hfnoise()
    nc.find_bad_by_correlation()
    info = nc._extra_info

    prep = {
        "names": NAMES,
        "sfreq": SFREQ,
        "eeg_data_uv": r(nc.EEGData * 1e6, 6),
        "eeg_filtered_uv": r(nc.EEGFiltered * 1e6, 6),
        "deviation_z": r(info["bad_by_deviation"]["robust_channel_deviations"]),
        "hf_noise_z": r(info["bad_by_hf_noise"]["hf_noise_zscores"]),
        "max_correlations": r(info["bad_by_correlation"]["max_correlations"]),  # [channel][window]
        "bad_window_fractions": r(info["bad_by_correlation"]["bad_window_fractions"]),
        "bad_by_deviation": nc.bad_by_deviation,
        "bad_by_hf_noise": nc.bad_by_hf_noise,
        "bad_by_correlation": nc.bad_by_correlation,
    }

    # Spherical-spline interpolation (MNE) of two channels from the others.
    data2 = rng.standard_normal((n_ch, 16)) * 10
    raw2 = make_raw(data2, NAMES, u)
    raw2.info["bads"] = ["C3", "Pz"]
    raw2.interpolate_bads(reset_bads=False, origin=(0.0, 0.0, 0.0), verbose=False)
    interp = {
        "positions": r(u),
        "data_uv": r(data2, 9),
        "bads": ["C3", "Pz"],
        "interpolated_uv": r(raw2.get_data(picks=["C3", "Pz"]) * 1e6, 9),
    }

    # Electrical distance: variance of pairwise differences per 1 s epoch (no filtering).
    epochs = mne.make_fixed_length_epochs(make_raw(data[:6, : int(3 * SFREQ)], NAMES[:6], u[:6]), duration=1.0, preload=True, verbose=False)
    _, ed = mne.preprocessing.compute_bridged_electrodes(epochs, l_freq=None, h_freq=None, verbose=False)
    bridge = {
        "data_uv": r(epochs.get_data() * 1e6, 6),  # [epoch][channel][time]
        "ed_uv2": [[[None if np.isnan(v) else round(float(v), 6) for v in row] for row in e] for e in ed],
    }

    # Gaussian KDE with Scott's bandwidth (MNE uses scipy's default to find the ED local minimum).
    from scipy.stats import gaussian_kde
    krng = np.random.default_rng(3)
    vals = np.r_[krng.gamma(2.0, 0.15, 40), krng.uniform(3.0, 16.0, 200)]
    grid = np.linspace(0.05, 16, 60)
    kde = {"values": r(vals, 8), "grid": r(grid, 8), "density": r(gaussian_kde(vals)(grid), 10)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"mne": mne.__version__, "pyprep": pyprep.__version__, "prep": prep, "interp": interp, "bridge": bridge, "kde": kde}))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")
    print("pyprep bads:", nc.bad_by_deviation, nc.bad_by_hf_noise, nc.bad_by_correlation)


if __name__ == "__main__":
    main()
