"""Reference values for src/lib/dsp/pipelineFilter.ts and epochBaseline.ts (MNE 1.13).

Writes src/lib/dsp/__tests__/fixtures/preproc_order_mne.json. Run in a venv with mne==1.13.*:

    python data/scripts/make_preproc_order_fixtures.py
"""
import json
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")
rng = np.random.default_rng(7)
sfreq = 256.0

out = {"mne_version": mne.__version__, "sfreq": sfreq, "filters": [], "baseline": {}}

long_x = np.cumsum(rng.standard_normal(3000)) * 0.5 + rng.standard_normal(3000) * 3
short_x = rng.standard_normal(256) * 5 + np.linspace(0, 20, 256)

cases = [
    ("long", long_x, None, 30.0),
    ("long", long_x, 1.0, None),
    ("long", long_x, 0.5, 30.0),
    ("long", long_x, 0.1, 20.0),
    ("short", short_x, None, 20.0),
    ("short", short_x, 1.0, None),
]
for name, x, l, h in cases:
    y = mne.filter.filter_data(x[np.newaxis], sfreq, l, h, verbose=False)[0]
    h_kernel = mne.filter.create_filter(x[np.newaxis], sfreq, l, h, verbose=False)
    out["filters"].append(
        {
            "signal": name,
            "l_freq": l,
            "h_freq": h,
            "kernel_length": int(len(h_kernel)),
            "kernel_center": float(h_kernel[len(h_kernel) // 2]),
            "kernel_sum": float(h_kernel.sum()),
            "kernel_head": h_kernel[:5].tolist(),
            "y_head": y[:10].tolist(),
            "y_mid": y[len(y) // 2 : len(y) // 2 + 10].tolist(),
            "y_tail": y[-10:].tolist(),
            "y_every50": y[::50].tolist(),
        }
    )
out["signals"] = {"long": long_x.tolist(), "short": short_x.tolist()}

# Baseline correction (mne.baseline.rescale, mode="mean") on an epoch from -0.2 to 0.8 s.
times = np.arange(-51, 205) / sfreq
x = rng.standard_normal(times.size) + 3
res = {}
for bmin, bmax in [(-0.2, 0.0), (-0.1, 0.0), (None, 0.0), (-0.05, -0.01)]:
    y = mne.baseline.rescale(x[np.newaxis].copy(), times, (bmin, bmax), mode="mean", verbose=False)[0]
    res[f"{bmin}_{bmax}"] = {"bmin": bmin, "bmax": bmax, "offset": float(x[0] - y[0])}
out["baseline"] = {"times": times.tolist(), "x": x.tolist(), "cases": res}

# Epoching: event samples and tmin/tmax as mne.Epochs (no baseline).
data = rng.standard_normal((1, 2000))
info = mne.create_info(["EEG"], sfreq, "eeg")
raw = mne.io.RawArray(data, info, verbose=False)
ev_samples = [100, 600, 1200, 1990]
events = np.array([[s, 0, 1] for s in ev_samples])
ep = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8, baseline=None, preload=True, verbose=False)
out["epochs"] = {
    "x": data[0].tolist(),
    "events": ev_samples,
    "tmin": -0.2,
    "tmax": 0.8,
    "n_kept": len(ep),
    "kept_first_sample": [int(s) for s in ep.events[:, 0]],
    "n_times": int(ep.get_data().shape[-1]),
    "first_epoch_head": ep.get_data()[0, 0, :5].tolist(),
    "times_first": float(ep.times[0]),
    "times_last": float(ep.times[-1]),
}

# Evoked.filter and Epochs.filter pad with 'edge' by default (Raw.filter: 'reflect_limited').
info = mne.create_info(["Cz"], sfreq, "eeg")
out["edge"] = []
for l, h in [(1.0, None), (None, 20.0), (0.1, 30.0)]:
    ev = mne.EvokedArray(short_x[np.newaxis] * 1e-6, info, tmin=0.0, verbose=False)
    y = ev.filter(l, h, verbose=False).data[0] * 1e6
    out["edge"].append({"l_freq": l, "h_freq": h, "x": short_x.tolist(), "y": y.tolist()})

path = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/preproc_order_mne.json"
path.write_text(json.dumps(out))
print("wrote", path)
