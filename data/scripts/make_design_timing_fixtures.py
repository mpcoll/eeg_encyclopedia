"""Test fixtures for the Design & recording pages (experimental design, triggers and timing).

Writes src/lib/dsp/__tests__/fixtures/design_timing.json with:
  - find_events: stim channels sampled from simulated trigger codes and what mne.find_events()
    returns for them (events, or the shortest_event error), for src/lib/dsp/triggers.ts;
  - onsets: rising threshold crossings with a refractory period (NumPy), for detectOnsets();
  - rt_split: fast/slow halves of ERP CORE P3 rare trials at Pz, stimulus- and response-locked,
    computed from public/data/erpcore_p3_trials.{json,bin}, for rtSplit() in designPower.ts.

Run from the repository root with MNE-Python 1.13:
    python data/scripts/make_design_timing_fixtures.py
"""

import json
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/lib/dsp/__tests__/fixtures/design_timing.json"
mne.set_log_level("error")


def writes(codes):
    """Port writes (last write wins) and OR-source writes, sorted stably by time."""
    port, orr = [], []
    for c in codes:
        dst = orr if c.get("source") == "or" else port
        dst += [(c["t"], c["code"]), (c["t"] + c["width"], 0)]
    key = lambda w: w[0]  # noqa: E731
    return sorted(port, key=key), sorted(orr, key=key)


def value_at(ws, t):
    v = 0
    for tw, val in ws:
        if tw <= t:
            v = val
        else:
            break
    return v


def sample_stim(codes, fs, n, phase):
    port, orr = writes(codes)
    t = (np.arange(n) + phase) / fs * 1000
    return np.array([value_at(port, tt) | value_at(orr, tt) for tt in t], dtype=int)


def find_events_case(codes, fs, n, phase, consecutive, min_duration, shortest_event):
    stim = sample_stim(codes, fs, n, phase)
    info = mne.create_info(["STI"], fs, ["stim"])
    raw = mne.io.RawArray(stim[np.newaxis].astype(float), info)
    case = dict(codes=codes, fs=fs, n=n, phase=phase, consecutive=consecutive,
                min_duration=min_duration, shortest_event=shortest_event, stim=stim.tolist())
    try:
        ev = mne.find_events(raw, consecutive=consecutive, min_duration=min_duration,
                             shortest_event=shortest_event)
        case["events"] = ev.tolist()
        case["error"] = None
    except ValueError as err:
        case["events"] = None
        case["error"] = str(err)
    return case


def code_pair(a, b, gap, width, second="port"):
    return [dict(t=10.0, code=a, width=width), dict(t=10.0 + gap, code=b, width=width, source=second)]


cases = []
for fs in (128, 256, 512, 1024):
    for phase in (0.0, 0.81):
        for (a, b, gap, width, second) in [
            (12, 4, 30, 5, "port"),
            (12, 4, 3, 5, "port"),
            (4, 12, 3, 5, "port"),
            (12, 4, 0.5, 2, "port"),
            (8, 1, 4, 20, "or"),
            (8, 1, 25, 10, "or"),
            (3, 3, 6, 4, "port"),
            (200, 5, 2, 1, "port"),
        ]:
            for consecutive in ("increasing", True, False):
                for min_duration, shortest in ((0.0, 2), (0.0, 1), (0.004, 1), (0.01, 2)):
                    cases.append(find_events_case(code_pair(a, b, gap, width, second), fs,
                                                  int(fs * 0.08), phase, consecutive,
                                                  min_duration, shortest))

# Threshold crossings with a refractory period
rng = np.random.default_rng(0)
x = np.round(np.sin(np.linspace(0, 20 * np.pi, 2000)) + 0.3 * rng.standard_normal(2000), 6)
onset_cases = []
for thr, refr in ((0.5, 1), (0.5, 50), (0.0, 20), (0.9, 5)):
    out, last = [], -np.inf
    for i in range(1, len(x)):
        if x[i - 1] < thr <= x[i] and i - last >= refr:
            out.append(i)
            last = i
    onset_cases.append(dict(thr=thr, refractory=refr, onsets=out))

# Fast/slow split of ERP CORE P3 rare trials
meta = json.loads((ROOT / "public/data/erpcore_p3_trials.json").read_text())
ints = np.fromfile(ROOT / "public/data/erpcore_p3_trials.bin", dtype="<i2").astype(float) * meta["scale_uv"]
nt, fs, tmin = meta["n_times"], meta["sfreq"], meta["tmin"]
times = tmin + np.arange(nt) / fs
lo, hi = -400, 50
o = 0
rt_cases = []
for si, s in enumerate(meta["subjects"]):
    rec = {}
    for c in meta["conditions"]:
        n = s[c]["n"]
        rec[c] = (ints[o:o + n * nt].reshape(n, nt), np.array(s[c]["flagged"], bool),
                  np.array([np.nan if r is None else r for r in s[c]["rt_ms"]]))
        o += n * nt
    if si not in (0, 5, 20):
        continue
    x_, fl, rt = rec["rare"]
    ok = (~fl) & np.isfinite(rt) & (rt / 1000 + lo / 1000 >= tmin - 1e-9) & (rt / 1000 + hi / 1000 <= times[-1] + 1e-9)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(rt[idx], kind="stable")]
    h = len(order) // 2
    fast, slow = order[:h], order[len(order) - h:]
    nr = int(round((hi - lo) / 1000 * fs)) + 1
    off0 = int(round(lo / 1000 * fs))

    def resp(ii):
        return np.mean([x_[i, int(np.floor((rt[i] / 1000 - tmin) * fs + 0.5)) + off0:][:nr] for i in ii], axis=0)

    rt_cases.append(dict(subject_index=si, n_per_half=int(h),
                         rt_fast=float(np.median(rt[fast])), rt_slow=float(np.median(rt[slow])),
                         fast_stim=x_[fast].mean(0).tolist(), slow_stim=x_[slow].mean(0).tolist(),
                         fast_resp=resp(fast).tolist(), slow_resp=resp(slow).tolist()))

OUT.write_text(json.dumps(dict(mne_version=mne.__version__, find_events=cases,
                               onsets=dict(x=x.tolist(), cases=onset_cases),
                               rt_split=dict(resp_window=[lo, hi], cases=rt_cases))))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB), {len(cases)} find_events cases, "
      f"{sum(c['error'] is not None for c in cases)} with the shortest_event error")
