"""Continuous ERP CORE P3 data at Pz for the overlap-correction page.

Data: ERP CORE (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465), "ERP CORE by Emily
S. Kappenman and Steven J. Luck" (doi:10.18115/D5JW4R), CC BY-SA 4.0. Raw P3 recordings from OSF
(BioSemi ActiveTwo, 1024 Hz, single-ended, no hardware high-pass).

Processing (for every included participant):
  * Pz re-referenced to the mean of P9 and P10 (the authors' P3 reference); VEOG = VEOG_lower − FP2;
  * per-channel median removed, resampled 1024 -> 128 Hz (MNE, FFT method), high-pass 0.1 Hz
    (zero-phase 2nd-order Butterworth, MNE IIR);
  * stimulus codes shifted 26 ms later for the LCD delay (as the authors did); rare = codes 11, 22,
    33, 44, 55; frequent = the other stimulus codes; responses = codes 201 and 202;
  * peak-to-peak range of Pz and VEOG in consecutive 1-s windows from the first sample (MNE's
    rejection windows for linear_regression_raw with tstep = 1).

Outputs:
  public/data/glm_overlap_p3.json + .bin: continuous Pz (int16) of SHIP participants, their events and
    window ranges; and, for all included participants, stimulus-locked averages (rare, frequent),
    the response-locked average and the deconvolved responses from mne.stats.linear_regression_raw
    with the default settings below (reject 1-s windows where Pz exceeds 100 µV peak to peak).
  src/lib/dsp/__tests__/fixtures/glm_overlap_mne.json: MNE's deconvolution of one shipped
    participant with other settings (for the browser test).

Run with MNE-Python 1.13:  python data/scripts/make_overlap_data.py
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import CACHE, PARADIGMS, fetch, osf_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SF = 128.0
SHIP = [1, 13, 21, 33]  # participants whose continuous Pz ships with the page
SHIFT_S = 0.026
WIN = dict(stim=(-0.2, 0.8), resp=(-0.5, 0.5))
REJECT_PZ_UV = 100.0
mne.set_log_level("error")


def included():
    return json.loads((ROOT / "public/data/erpcore_p3.json").read_text())["subjects"]


def load(subject, tree):
    d = CACHE / "P3" / "raw"
    for ext in ("set", "fdt"):
        fetch(tree[str(subject)][f"{subject}_P3.{ext}"], d / f"{subject}_P3.{ext}")
    raw = mne.io.read_raw_eeglab(d / f"{subject}_P3.set", preload=True)
    x = raw.get_data(picks=["Pz", "P9", "P10", "VEOG_lower", "FP2"]) * 1e6
    x -= np.median(x, axis=1, keepdims=True)
    pz = x[0] - (x[1] + x[2]) / 2
    veog = x[3] - x[4]
    r = mne.io.RawArray(np.vstack([pz, veog]) * 1e-6, mne.create_info(["Pz", "VEOG"], 1024.0, ["eeg", "eog"]))
    r.resample(SF)
    r.filter(0.1, None, method="iir", iir_params=dict(order=2, ftype="butter"), phase="zero", picks="all")
    ev, eid = mne.events_from_annotations(raw)
    inv = {v: int(k) for k, v in eid.items()}
    events = []
    for s, _, c in ev:
        code = inv[c]
        t = s / 1024
        if 11 <= code <= 55:
            kind = 1 if code // 10 == code % 10 else 2  # 1 = rare, 2 = frequent
            t += SHIFT_S
        elif code in (201, 202):
            kind = 3
        else:
            continue
        events.append((int(round(t * SF)), kind))
    events = np.array(sorted(events), dtype=int)
    events = events[(events[:, 0] > 0) & (events[:, 0] < r.n_times)]
    return r, events


def ptp_windows(y, step):
    n = len(y) // step
    return np.ptp(y[: n * step].reshape(n, step), axis=1)


def averages(y, events, reject):
    """Stimulus- (rare, frequent; baseline -200..0 ms) and response-locked (no baseline) averages."""
    out = {}
    for name, kind, (t0, t1) in (("rare", 1, WIN["stim"]), ("frequent", 2, WIN["stim"]), ("resp", 3, WIN["resp"])):
        a, b = int(round(t0 * SF)), int(round(t1 * SF))
        eps = [y[s + a : s + b + 1] for s, k in events if k == kind and s + a >= 0 and s + b < len(y) and not reject[s + a : s + b + 1].any()]
        m = np.mean(eps, axis=0)
        if name != "resp":
            tt = np.arange(a, b + 1) / SF
            m = m - m[(tt >= -0.2 - 1e-9) & (tt <= 1e-9)].mean()
        out[name] = m
        out["n_" + name] = len(eps)
    return out


def deconvolve(r, events, reject_uv, veog_uv=None):
    reject = dict(eeg=reject_uv * 1e-6)
    picks = ["Pz"]
    if veog_uv is not None:
        reject["eog"] = veog_uv * 1e-6
        picks = ["Pz", "VEOG"]
    ev = mne.stats.linear_regression_raw(
        r, np.column_stack([events[:, 0], np.zeros(len(events), int), events[:, 1]]),
        dict(rare=1, frequent=2, resp=3),
        tmin=dict(rare=WIN["stim"][0], frequent=WIN["stim"][0], resp=WIN["resp"][0]),
        tmax=dict(rare=WIN["stim"][1], frequent=WIN["stim"][1], resp=WIN["resp"][1]),
        reject=reject, tstep=1.0, picks=picks)
    return {k: v.data[0] * 1e6 for k, v in ev.items()}


def main():
    tree = osf_tree("P3", PARADIGMS["P3"]["node"])
    subs = included()
    step = int(np.ceil(SF))
    group, shipped, ints = [], [], []
    fixture = None
    for s in subs:
        r, events = load(s, tree)
        pz, veog = r.get_data() * 1e6
        ptp_pz, ptp_veog = ptp_windows(pz, step), ptp_windows(veog, step)
        reject = np.zeros(len(pz), bool)
        for w in np.flatnonzero(ptp_pz > REJECT_PZ_UV):
            reject[w * step : (w + 1) * step] = True
        av = averages(pz, events, reject)
        dc = deconvolve(r, events, REJECT_PZ_UV)
        rts = []
        last = None
        for smp, k in events:
            if k in (1, 2):
                last = smp
            elif last is not None:
                rts.append((smp - last) / SF * 1000)
                last = None
        group.append(dict(subject=s, avg={k: np.round(av[k], 3).tolist() for k in ("rare", "frequent", "resp")},
                          n={k: av["n_" + k] for k in ("rare", "frequent", "resp")},
                          dec={k: np.round(dc[k], 3).tolist() for k in ("rare", "frequent", "resp")},
                          median_rt_ms=round(float(np.median(rts)), 1),
                          pct_rejected=round(100 * reject.mean(), 1)))
        print(s, len(events), f"{100 * reject.mean():.1f}% rejected", f"RT {np.median(rts):.0f} ms")
        if s in SHIP:
            scale = 0.02  # µV per step
            q = np.round(pz / scale)
            assert np.abs(q).max() < 32767, np.abs(pz).max()
            ints.append(q.astype("<i2"))
            set_url, fdt_url = (tree[str(s)][f"{s}_P3.{e}"] for e in ("set", "fdt"))
            shipped.append(dict(subject=s, n_samples=len(pz), events=events.tolist(),
                                ptp_pz=np.round(ptp_pz, 2).tolist(), ptp_veog=np.round(ptp_veog, 2).tolist(),
                                osf_set=set_url, osf_fdt=fdt_url))
            if fixture is None:
                fixture = dict(subject=s, reject_pz_uv=150.0, reject_veog_uv=250.0,
                               dec=deconvolve(r, events, 150.0, 250.0))
                fixture["dec"] = {k: np.round(v, 8).tolist() for k, v in fixture["dec"].items()}
    meta = dict(
        dataset="ERP CORE (Kappenman et al., 2021)", paradigm="P3 (active visual oddball)", channel="Pz",
        source="raw P3 recordings from OSF (<subject>_P3.set/.fdt in 'P3 All Data and Scripts')",
        processing=("Pz minus the mean of P9 and P10; VEOG = VEOG_lower minus FP2; per-channel median removed; "
                    "resampled 1024 -> 128 Hz (MNE, FFT); high-pass 0.1 Hz (zero-phase 2nd-order Butterworth); "
                    "stimulus events shifted 26 ms later (LCD delay, as the authors); no ICA, no low-pass"),
        sfreq=SF, scale_uv=0.02, layout="int16 little-endian; continuous Pz of each shipped participant in turn",
        event_codes={"1": "rare stimulus", "2": "frequent stimulus", "3": "response (any button)"},
        window_s=WIN, ptp_step_samples=step,
        group_settings=dict(reject_pz_uv=REJECT_PZ_UV, reject_veog_uv=None, tstep=1.0, solver="cholesky",
                            stim_baseline_s=[-0.2, 0.0], note="deconvolved responses as returned by "
                            "mne.stats.linear_regression_raw (no baseline); averages: stimulus-locked "
                            "baselined -200..0 ms, response-locked not baselined"),
        shipped=shipped, group=group,
        licence="CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
        attribution=("ERP CORE by Emily S. Kappenman and Steven J. Luck (https://doi.org/10.18115/D5JW4R); "
                     "Kappenman et al. (2021), NeuroImage 225, 117465"),
    )
    (ROOT / "public/data/glm_overlap_p3.json").write_text(json.dumps(meta, separators=(",", ":")))
    np.concatenate(ints).tofile(ROOT / "public/data/glm_overlap_p3.bin")
    fx = ROOT / "src/lib/dsp/__tests__/fixtures/glm_overlap_mne.json"
    fx.write_text(json.dumps(dict(mne_version=mne.__version__, **fixture)))
    for p in (ROOT / "public/data/glm_overlap_p3.json", ROOT / "public/data/glm_overlap_p3.bin", fx):
        print(p.name, p.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
