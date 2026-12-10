"""Fixtures for src/lib/dsp/connectivity.ts: mne-connectivity spectral_connectivity_epochs results
on small seeded random data (multitaper with 100 and 128 samples, cwt_morlet with 128 samples).

Needs mne and mne-connectivity (tested with mne 1.13.2, mne-connectivity 0.9.0).
Writes src/lib/dsp/__tests__/fixtures/connectivity_mne.json.
"""
import json
from pathlib import Path

import mne
import mne_connectivity
import numpy as np
from mne_connectivity import spectral_connectivity_epochs

METHODS = ["coh", "imcoh", "plv", "ciplv", "ppc", "pli", "pli2_unbiased", "dpli", "wpli", "wpli2_debiased"]
TIME_STRIDE = 4  # cwt results: every 4th time point
OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/connectivity_mne.json"


def make_data(n_epochs, n_times, sfreq, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    data = rng.standard_normal((n_epochs, 3, n_times))
    for e in range(n_epochs):
        ph = rng.uniform(0, 2 * np.pi)
        data[e, 0] += 1.5 * np.sin(2 * np.pi * 10 * t + ph)
        data[e, 1] += 1.2 * np.sin(2 * np.pi * 10 * t + ph - 0.6)  # lagged copy
        data[e, 2] += 0.8 * data[e, 0]  # zero-lag mixture
    return data


def run(data, sfreq, **kw):
    out = {}
    cons = spectral_connectivity_epochs(data, method=METHODS + ["cohy"], sfreq=sfreq, verbose=False, **kw)
    for m, c in zip(METHODS + ["cohy"], cons):
        d = c.get_data(output="raveled")  # (n_cons, n_freqs[, n_times])
        if d.ndim == 3:
            d = d[..., ::TIME_STRIDE]  # keep the file small
        if m == "cohy":
            out["cohy_re"] = np.real(d).tolist()
            out["cohy_im"] = np.imag(d).tolist()
            r, i = np.real(d), np.imag(d)
            out["lagged"] = (i**2 / (1 - r**2)).tolist()
        else:
            out[m] = np.asarray(d).tolist()
    out["freqs"] = list(map(float, cons[0].freqs))
    out["indices"] = [list(map(int, x)) for x in cons[0].indices] if cons[0].indices is not None else None
    return out


fix = {"time_stride": TIME_STRIDE, "versions": {"mne": mne.__version__, "mne_connectivity": mne_connectivity.__version__}, "cases": []}
for name, n_times, mode, kw in [
    ("mt100", 100, "multitaper", dict(fmin=6, fmax=30)),
    ("mt128", 128, "multitaper", dict(fmin=6, fmax=30, mt_bandwidth=4.0)),
    ("cwt128", 128, "cwt_morlet", dict(cwt_freqs=np.array([8.0, 10.0, 20.0]), cwt_n_cycles=5.0)),
]:
    sfreq = 100.0 if n_times == 100 else 128.0
    data = make_data(14, n_times, sfreq, seed=n_times).round(5)
    res = run(data, sfreq, mode=mode, indices=(np.array([1, 2, 2]), np.array([0, 0, 1])), **kw)
    fix["cases"].append({"name": name, "mode": mode, "sfreq": sfreq, "kw": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in kw.items()}, "data": data.tolist(), **res})
def _round(o):
    if isinstance(o, float):
        return float(f"{o:.10g}")
    if isinstance(o, list):
        return [_round(x) for x in o]
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    return o


OUT.write_text(json.dumps(_round(fix), separators=(",", ":")))
print("wrote", OUT, OUT.stat().st_size // 1024, "kB")
