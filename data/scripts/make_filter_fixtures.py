"""Reference values for src/lib/dsp/filterDesign.ts, computed with MNE-Python and SciPy.

Run from the repository root (MNE 1.13):
    python data/scripts/make_filter_fixtures.py

Writes src/lib/dsp/__tests__/fixtures/filter_mne.json.
"""

import json
from pathlib import Path

import mne
import numpy as np
from scipy import signal

mne.set_log_level("ERROR")
OUT = Path("src/lib/dsp/__tests__/fixtures/filter_mne.json")


def r(a):
    """Round to 11 significant digits to keep the fixture small."""
    return [float(f"{v:.11g}") for v in np.asarray(a, float).ravel()]


def summarize(h):
    h = np.asarray(h, float)
    n = len(h)
    c = n // 2
    full = n <= 2000
    return {
        "n": n,
        "sum": float(h.sum()),
        "full": r(h) if full else None,
        "head": r(h[:40]),
        "center": r(h[max(c - 50, 0) : c + 51]),
    }


fir_cases = [
    dict(sfreq=256.0, l_freq=0.1, h_freq=None),
    dict(sfreq=256.0, l_freq=1.0, h_freq=None),
    dict(sfreq=100.0, l_freq=0.5, h_freq=None),
    dict(sfreq=256.0, l_freq=None, h_freq=30.0),
    dict(sfreq=256.0, l_freq=1.0, h_freq=40.0),
    dict(sfreq=500.0, l_freq=None, h_freq=40.0, h_trans_bandwidth=5.0),
    dict(sfreq=256.0, l_freq=8.0, h_freq=None),
    dict(sfreq=256.0, l_freq=0.3, h_freq=None, fir_window="hann"),
]
fir = []
for c in fir_cases:
    kw = {k: v for k, v in c.items() if k not in ("sfreq", "l_freq", "h_freq")}
    h = mne.filter.create_filter(None, c["sfreq"], c["l_freq"], c["h_freq"], fir_design="firwin", **kw)
    fir.append({"spec": c, **summarize(h)})

# notch filters: mne.filter.notch_filter builds a band-stop FIR; recover its impulse response
notch = []
for sfreq, freqs in ((256.0, [60.0]), (500.0, [60.0, 120.0]), (250.0, [50.0])):
    nx = 20001
    x = np.zeros(nx)
    x[nx // 2] = 1.0
    y = mne.filter.notch_filter(x, sfreq, freqs, pad="constant")
    # impulse response = y around the impulse; its length is MNE's auto filter length
    n = int(np.ceil(3.3 / 0.5 * sfreq))
    n += (n - 1) % 2
    h = y[nx // 2 - n // 2 : nx // 2 + n // 2 + 1]
    notch.append({"sfreq": sfreq, "freqs": freqs, **summarize(h)})

# minimum phase (MNE phase='minimum')
minph = []
for c in (dict(sfreq=256.0, l_freq=1.0, h_freq=None), dict(sfreq=256.0, l_freq=None, h_freq=30.0)):
    h = mne.filter.create_filter(None, c["sfreq"], c["l_freq"], c["h_freq"], phase="minimum", fir_design="firwin")
    minph.append({"spec": c, **summarize(h)})

# Butterworth SOS: response and MNE padlen
freqs = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 100.0]
iir = []
for sfreq, order, wn_hz, btype in ((256.0, 4, 1.0, "highpass"), (256.0, 4, 30.0, "lowpass"), (256.0, 2, 0.1, "highpass"), (500.0, 5, 40.0, "lowpass"), (256.0, 1, 0.5, "highpass")):
    sos = signal.butter(order, wn_hz / (sfreq / 2), btype, output="sos")
    _, H = signal.sosfreqz(sos, worN=freqs, fs=sfreq)
    params = mne.filter.construct_iir_filter(
        dict(order=order, ftype="butter", output="sos"), wn_hz, None, sfreq, btype
    )
    iir.append(
        {
            "sfreq": sfreq,
            "order": order,
            "wn_hz": wn_hz,
            "btype": btype,
            "freqs": freqs,
            "mag": np.abs(H).tolist(),
            "phase": np.unwrap(np.angle(H)).tolist(),
            "padlen": int(params["padlen"]),
        }
    )

# filtering a test signal as mne.filter.filter_data does
rng = np.random.default_rng(7)
sfreq = 256.0
n = 1500
t = np.arange(n) / sfreq
x = np.cumsum(rng.standard_normal(n)) * 0.2 + np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 60 * t)
apply = []
for c in (
    dict(l_freq=1.0, h_freq=None, method="fir", phase="zero"),
    dict(l_freq=None, h_freq=30.0, method="fir", phase="zero"),
    dict(l_freq=1.0, h_freq=40.0, method="fir", phase="zero"),
    dict(l_freq=1.0, h_freq=None, method="fir", phase="minimum"),
    dict(l_freq=None, h_freq=30.0, method="fir", phase="minimum"),
    dict(l_freq=1.0, h_freq=None, method="iir", phase="zero"),
    dict(l_freq=None, h_freq=30.0, method="iir", phase="zero"),
    dict(l_freq=1.0, h_freq=None, method="iir", phase="forward"),
):
    y = mne.filter.filter_data(x, sfreq, c["l_freq"], c["h_freq"], method=c["method"], phase=c["phase"], fir_design="firwin")
    apply.append({"spec": c, "y": r(y)})
y_notch = mne.filter.notch_filter(x, sfreq, [60.0])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(
    json.dumps(
        {
            "mne_version": mne.__version__,
            "fir": fir,
            "notch": notch,
            "minimum_phase": minph,
            "iir": iir,
            "x": r(x),
            "sfreq": sfreq,
            "apply": apply,
            "notch_apply": r(y_notch),
        }
    )
)
print("wrote", OUT, OUT.stat().st_size // 1024, "kB")
