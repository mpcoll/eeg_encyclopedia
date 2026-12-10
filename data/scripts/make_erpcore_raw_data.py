"""Raw (unprocessed) continuous EEG for the Preprocessing pages, from the ERP CORE.

The ERP CORE (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465) shares, for each of
its 40 participants and seven paradigms, the raw continuous recording converted to EEGLAB format
(<subject>_<paradigm>.set/.fdt). We use the active visual oddball (P3) recordings. As described in
the paper (section 2.3), they were recorded with a BioSemi ActiveTwo system: 30 scalp electrodes
plus HEOG_left, HEOG_right and VEOG_lower, CMS at PO1 and DRL at PO2, a fifth-order sinc
anti-aliasing filter (half-power cutoff 204.8 Hz), 1024 Hz, 24 bits, in single-ended mode (each
electrode relative to the CMS/DRL circuit, without a reference electrode). There is no hardware
high-pass filter (DC recording). Referencing is meant to be done offline.

What this script does to the raw files, and nothing else:
  * crops a window (with 5 s margins for resampling), converts to µV;
  * removes each channel's median over the window (the DC offsets are tens of mV);
  * resamples to 256 Hz with MNE's Raw.resample (FFT method: content above the new Nyquist
    frequency, 128 Hz, is removed before decimation), except for the native-rate segment;
  * stores the data as recorded, i.e. NOT re-referenced. Users must re-reference (e.g. to the
    average of P9 and P10, as the authors did, or to the average of all scalp channels) before
    looking at the signals: single-ended data contain large common-mode signals.

Run from the repository root (needs osf.io; ~70 MB per raw file, cached in ~/mne_data/ERP_CORE):

    python data/scripts/make_erpcore_raw_data.py --out public/data

Outputs:
    public/data/erpcore_raw_typical.json/.bin   participant 13, 150 s, 33 channels, 256 Hz
    public/data/erpcore_raw_badchan.json/.bin   participant 31, 150 s, 33 channels, 256 Hz
        (F3 and C4 carry strong 60 Hz line noise throughout; the authors interpolated both)
    public/data/erpcore_raw_hirate.json/.bin    participant 31, 15 s, 12 channels, 1024 Hz
    public/data/erpcore_artifacts.json/.bin     labelled artifact snippets, 33 channels, 256 Hz
    src/components/demos/preproc/code/erpcoreRawFiles.ts  OSF ids of the raw P3 files

Binary layout of every file: int16 little-endian, [channel][time] (for the gallery, snippets are
concatenated in the order listed); value in µV = int * scale_uv[channel] + offset_uv[channel].

Licence: CC BY-SA 4.0 (License.txt shipped with the ERP CORE), credited as "ERP CORE by Emily S.
Kappenman and Steven J. Luck" (doi:10.18115/D5JW4R).
"""

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import CACHE, MNE_NAME, PARADIGMS, fetch, osf_id, osf_tree, unit_vectors  # noqa: E402

SFREQ = 256
EEG = ["FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
       "FP2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2"]
EOG = ["HEOG_left", "HEOG_right", "VEOG_lower"]
ALL = EEG + EOG
LICENCE = "CC BY-SA 4.0 (License.txt shipped with the ERP CORE data)"
ATTRIBUTION = ("ERP CORE by Emily S. Kappenman and Steven J. Luck, doi:10.18115/D5JW4R "
               "(Kappenman et al., 2021, NeuroImage 225:117465). Raw P3 recordings, cropped, "
               "offset-removed and resampled; not re-referenced.")
RECORDING = {
    "system": "BioSemi ActiveTwo, active electrodes",
    "mode": "single-ended: each electrode relative to the CMS/DRL circuit, no reference electrode",
    "cms": "PO1", "drl": "PO2",
    "native_sfreq": 1024,
    "resolution_bits": 24,
    "hardware_lowpass": "fifth-order sinc, half-power cutoff 204.8 Hz",
    "hardware_highpass": "none (DC recording)",
    "eog": "HEOG_left and HEOG_right lateral to the outer canthi; VEOG_lower below the right eye",
    "line_frequency": 60,
    "source": "Kappenman et al. (2021), section 2.3; README_P3.txt",
}
P3_EVENTS = ("stimulus codes 11-55: tens digit = target letter of the block, ones digit = letter "
             "shown; rare (target) when the two digits are equal (11, 22, 33, 44, 55), frequent "
             "otherwise. 201 = correct response, 202 = incorrect. Times are as recorded: the "
             "authors shift stimulus codes 26 ms later to account for the LCD delay measured "
             "with a photosensor (README_P3.txt, Script 1).")

EXCERPTS = {
    "typical": dict(
        subject=13, tmin=140.0, tmax=290.0,
        why=("An ordinary participant: included in the authors' P3 analysis, no channel "
             "interpolated, 1 rare and 3 frequent epochs rejected by the authors. The window spans "
             "task blocks and two breaks (blinks, saccades and a little muscle activity during the "
             "breaks) and a slow single-channel drift at Fz around 170-180 s (about 350 µV)."),
    ),
    "badchan": dict(
        subject=31, tmin=0.0, tmax=150.0,
        why=("Two bad channels: F3 and C4 carry 11-17 µV RMS of 60 Hz line noise throughout the "
             "recording, against about 1-1.5 µV at their neighbours (Fz, C3, Cz), with the "
             "P9/P10 reference. The authors interpolated F3 and C4 for this participant "
             "(Interpolate_Channels_P3.xlsx). Otherwise usable: the participant is included in "
             "the authors' P3 analysis. The window includes one break (67.9-77.2 s) with "
             "saccades and brief muscle activity."),
    ),
}
AUTHORS_INTERPOLATED = {13: [], 31: ["F3", "C4"], 1: ["FP2", "F8"], 4: [], 30: [], 35: ["PO3", "O1"]}

HIRATE = dict(
    subject=31, tmin=95.0, tmax=110.0,
    channels=["FP1", "FP2", "F3", "Fz", "C3", "Cz", "C4", "Pz", "P9", "P10", "HEOG_left", "HEOG_right", "VEOG_lower"],
    why=("Native 1024 Hz, as recorded (single-ended; re-reference before use). Participant 31: F3 "
         "and C4 carry strong 60 Hz line noise (and its harmonics), blinks are visible in FP1, "
         "FP2 and VEOG. The hardware anti-aliasing filter has its half-power point at 204.8 Hz."),
)

# Artifact gallery: every snippet was found with the detectors in find_candidates() and then
# checked by eye (P9/P10 reference, 0.1 Hz high-pass for display).
GALLERY = [
    dict(id="blink", label="Blinks", subject=13, tmin=159.0, tmax=165.0,
         channels=["FP1", "FP2", "F3", "Fz", "F4", "Cz", "Pz", "VEOG"],
         why=("Isolated blinks during the task: large positive deflections at FP1/FP2 "
              "(about +115 µV at FP1; VEOG_lower - FP2 about -160 µV), decreasing towards posterior "
              "sites; half-amplitude width about 100-125 ms.")),
    dict(id="hsaccade", label="Horizontal saccades", subject=13, tmin=2.0, tmax=8.0,
         channels=["F7", "F8", "FP1", "FP2", "HEOG", "VEOG"],
         why=("Box-shaped steps in the bipolar HEOG (HEOG_left - HEOG_right), about 60-110 µV, "
              "alternating in direction as the eyes move back and forth, with smaller deflections "
              "of opposite polarity at F8 and F7. At the start of the recording, before the first "
              "stimulus; blinks are also present.")),
    dict(id="muscle", label="Muscle (EMG)", subject=4, tmin=439.0, tmax=446.0,
         channels=["FP1", "FP2", "F7", "F8", "C5", "C6", "P7", "P8", "O1", "O2", "HEOG", "VEOG"],
         why=("Bursts of high-frequency activity, largest at F8 and C6 and then F7 (30-100 Hz RMS "
              "up to 66 µV at F8 in a 1 s window, against about 4 µV outside the bursts), the "
              "lateral distribution typical of jaw and temporal muscle activity.")),
    dict(id="line_noise", label="Line noise on two channels", subject=31, tmin=100.0, tmax=104.0,
         channels=["F3", "Fz", "F4", "C3", "Cz", "C4"],
         why=("F3 and C4 carry 60 Hz noise (about 12 and 14 µV RMS) throughout the recording "
              "while their neighbours carry about 1-1.5 µV; typical of a poorly connected electrode. The "
              "authors interpolated both channels.")),
    dict(id="drift", label="Slow drift", subject=13, tmin=160.0, tmax=190.0,
         channels=["FP1", "FP2", "F3", "Fz", "F4", "FCz", "Cz", "Pz", "VEOG"],
         why=("Fz shifts slowly by about 350 µV between 170 and 180 s while its neighbours move "
              "by less than 60 µV: a slow, single-channel electrode drift (visible without a "
              "high-pass filter; the cause is not known). Blinks are also visible.")),
    dict(id="pop", label="Electrode pop", subject=30, tmin=223.0, tmax=228.0,
         channels=["P3", "Pz", "PO7", "PO3", "C3", "CPz"],
         why=("At 225.6 s, P3 drops abruptly by about 170 µV within one sample (about 250 µV "
              "within 50 ms) and then recovers slowly, while neighbouring channels change by "
              "less than 12 µV per sample: the signature of a sudden "
              "change in the electrode-skin contact.")),
    dict(id="movement", label="Probable movement", subject=30, tmin=161.0, tmax=167.0,
         channels=["FP1", "FP2", "F7", "F3", "FC3", "C3", "Fz", "Cz", "F8", "C4", "C5", "C6", "P7", "P8", "O1", "HEOG", "VEOG"],
         why=("Around 163-164 s, large slow deflections and high-frequency activity appear on "
              "many channels at once, together with large EOG deflections, during a break "
              "between blocks. The pattern is typical of the participant moving; there is no "
              "video record, so the cause cannot be confirmed.")),
    dict(id="electrode_failure", label="Electrode failure", subject=35, tmin=205.0, tmax=235.0,
         channels=["PO7", "PO3", "O1", "Oz", "Pz", "P3"],
         why=("During a long break, PO3 loses contact: its signal swings over about 320 mV with "
              "line noise of about 1.4 mV RMS, then recovers (the rest of the recording is normal at PO3). "
              "The authors interpolated PO3 (and O1) for this participant, who was excluded "
              "from their P3 analysis for having too few rare trials left.")),
]
NOT_FOUND = {
    "vertical_saccade": ("Not included: in the 11 recordings scanned, vertical EOG steps could not "
                         "be told apart reliably from slow blinks or eye closures."),
    "ecg": ("Not included: no regular heartbeat artifact was found in the 11 recordings scanned "
            "(autocorrelation of 8-30 Hz envelopes, average reference; the candidates were alpha "
            "activity)."),
    "sweat": ("Not labelled: slow drifts were found, but nothing in the data identifies sweating "
              "as their cause."),
}


def bp(x, lo, hi, sf, order=2):
    if lo is None:
        sos = butter(order, hi, "lowpass", fs=sf, output="sos")
    elif hi is None:
        sos = butter(order, lo, "highpass", fs=sf, output="sos")
    else:
        sos = butter(order, [lo, hi], "bandpass", fs=sf, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def raw_path(subject, tree):
    d = CACHE / "P3" / "raw"
    for ext in ("set", "fdt"):
        fetch(tree[str(subject)][f"{subject}_P3.{ext}"], d / f"{subject}_P3.{ext}")
    return d / f"{subject}_P3.set"


def load_window(subject, tmin, tmax, tree, picks=ALL, sfreq=SFREQ, margin=5.0):
    """µV array [channel][time] of one window, median-removed, resampled; plus its events."""
    raw = mne.io.read_raw_eeglab(raw_path(subject, tree), preload=False, verbose="error")
    assert raw.ch_names == ALL, raw.ch_names
    assert raw.info["sfreq"] == 1024
    t0 = max(0.0, tmin - margin)
    t1 = min(raw.times[-1], tmax + margin)
    r = raw.copy().crop(t0, t1).load_data().pick(picks)
    r.apply_function(lambda x: x - np.median(x))  # DC offsets (tens of mV) before resampling
    if sfreq != 1024:
        r.resample(sfreq, verbose="error")
    i0 = int(round((tmin - t0) * sfreq))
    n = int(round((tmax - tmin) * sfreq))
    x = r.get_data()[:, i0:i0 + n] * 1e6
    assert x.shape[1] == n
    ev, eid = mne.events_from_annotations(raw, verbose="error")
    inv = {v: k for k, v in eid.items()}
    events = []
    for s, _, c in ev:
        t = s / 1024
        if tmin <= t < tmax:
            code = int(inv[c])
            kind = ("response_correct" if code == 201 else "response_incorrect" if code == 202
                    else "rare" if code // 10 == code % 10 else "frequent")
            events.append({"sample": int(round((t - tmin) * sfreq)), "time_s": round(t - tmin, 4),
                           "code": code, "type": kind})
    return x, events, raw


def quantize(x):
    off = np.median(x, axis=1)
    y = x - off[:, None]
    scale = np.maximum(np.abs(y).max(axis=1), 1e-3) / 32000.0
    ints = np.round(y / scale[:, None]).astype("<i2")
    err = np.abs(ints * scale[:, None] - y).max()
    assert err <= scale.max() / 2 + 1e-9
    return ints, scale, off


def p9p10(x, names):
    return x[[names.index(c) for c in EEG]] - x[[names.index("P9"), names.index("P10")]].mean(0)


def notable_events(x, names, events, sf=SFREQ):
    """Blinks, horizontal saccades, muscle, breaks, line noise per channel, found automatically."""
    eeg = p9p10(x, names)
    veog = x[names.index("VEOG_lower")] - x[names.index("FP2")]
    heog = x[names.index("HEOG_left")] - x[names.index("HEOG_right")]
    v = bp(veog, 0.1, 20, sf)
    h = bp(heog, 0.1, 20, sf)
    T = x.shape[1]
    blinks, _ = find_peaks(-v, height=100, distance=sf // 2)
    k, m = int(0.05 * sf), int(0.3 * sf)
    sacc = []
    for i in range(m, T - m, 8):
        dh = np.median(h[i + k:i + m]) - np.median(h[i - m:i - k])
        dv = np.median(v[i + k:i + m]) - np.median(v[i - m:i - k])
        if abs(dh) > 70 and abs(dv) < 20 and np.ptp(v[i - m:i + m]) < 60:
            if not sacc or i / sf - sacc[-1]["time_s"] > 1:
                sacc.append({"time_s": round(i / sf, 2), "heog_step_uv": round(float(dh))})
    lat = [EEG.index(c) for c in ["F7", "F8", "C5", "C6", "P7", "P8", "FP1", "FP2"]]
    hf = bp(eeg[lat], 30, 100, sf, 4)
    nw = T // sf
    mi = np.array([np.sqrt((hf[:, j * sf:(j + 1) * sf] ** 2).mean(1)).max() for j in range(nw)])
    med = float(np.median(mi))
    muscle = [{"start_s": j, "end_s": j + 1, "ratio_to_median": round(float(mi[j] / med), 1)}
              for j in range(nw) if mi[j] > 4 * med]
    stim = [e["time_s"] for e in events if e["code"] < 100]
    breaks = [{"start_s": a, "end_s": b} for a, b in zip(stim[:-1], stim[1:]) if b - a > 2.5]
    if stim and stim[0] > 2.5:
        breaks.insert(0, {"start_s": 0.0, "end_s": stim[0]})
    if stim and T / sf - stim[-1] > 2.5:
        breaks.append({"start_s": stim[-1], "end_s": round(T / sf, 3)})
    ln = bp(eeg, 57, 63, sf, 4)
    line = {c: round(float(np.sqrt((ln[i] ** 2).mean())), 2) for i, c in enumerate(EEG)}
    return {
        "blinks_s": [round(b / sf, 2) for b in blinks],
        "horizontal_saccades": sacc,
        "muscle_windows": muscle,
        "breaks": breaks,
        "line_noise_rms_uv_p9p10": line,
        "methods": {
            "blinks": "peaks of VEOG_lower - FP2 (0.1-20 Hz band-pass) below -100 µV, at least 0.5 s apart",
            "horizontal_saccades": ("HEOG_left - HEOG_right (0.1-20 Hz) median changes by more than 70 µV "
                                    "between 300-50 ms before and 50-300 ms after, with VEOG change < 20 µV"),
            "muscle_windows": ("1 s windows where the 30-100 Hz RMS of F7, F8, C5, C6, P7, P8, FP1 or FP2 "
                               "(P9/P10 reference) exceeds 4 times the excerpt's median"),
            "breaks": "gaps of more than 2.5 s between stimulus codes",
            "line_noise_rms_uv_p9p10": "RMS of the 57-63 Hz band-pass, P9/P10 reference, whole excerpt",
        },
    }


def common_meta(subject, tree):
    return {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "P3 (active visual oddball)",
        "subject": subject,
        "source_files": [f"{subject}_P3.set", f"{subject}_P3.fdt"],
        "source_osf_ids": [osf_id(tree[str(subject)][f"{subject}_P3.{e}"]) for e in ("set", "fdt")],
        "recording": RECORDING,
        "reference": ("as recorded: single-ended (relative to CMS/DRL), NOT re-referenced. "
                      "Re-reference before use, e.g. to the mean of P9 and P10 (authors' choice for "
                      "the P3) or to the average of the 30 scalp channels."),
        "eog_bipolar": {"HEOG": "HEOG_left - HEOG_right", "VEOG": "VEOG_lower - FP2"},
        "authors_interpolated": AUTHORS_INTERPOLATED.get(subject),
        "events_note": P3_EVENTS,
        "units": "µV",
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
    }


def write(out, name, ints, meta):
    meta["layout"] = ("int16 little-endian, [channel][time]; µV = int * scale_uv[channel] + "
                      "offset_uv[channel]") if "snippets" not in meta else meta["layout"]
    (out / f"{name}.bin").write_bytes(ints.tobytes())
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
    print(f"  {name}: {ints.nbytes / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    ap.add_argument("--files-ts", default="src/components/demos/preproc/code/erpcoreRawFiles.ts")
    args = ap.parse_args()
    out = Path(args.out)
    tree = osf_tree("P3", PARADIGMS["P3"]["node"])
    u = unit_vectors(EEG)

    for label, e in EXCERPTS.items():
        x, events, raw = load_window(e["subject"], e["tmin"], e["tmax"], tree)
        ints, scale, off = quantize(x)
        meta = common_meta(e["subject"], tree)
        meta.update({
            "label": label, "why": e["why"],
            "processing": ("cropped from the raw recording, per-channel median removed, resampled "
                           "1024 -> 256 Hz with mne.io.Raw.resample (FFT method, MNE 1.13)"),
            "window_in_recording_s": [e["tmin"], e["tmax"]],
            "recording_duration_s": round(float(raw.times[-1]), 3),
            "channels": ALL, "channels_mne": [MNE_NAME.get(c, c) for c in ALL],
            "channel_types": ["eeg"] * len(EEG) + ["eog"] * len(EOG),
            "u": u, "u_note": "electrode directions of the 30 scalp channels (+x right, +y front, +z up; MNE standard_1005)",
            "sfreq": SFREQ, "n_times": x.shape[1],
            "events": events,
            "notable": notable_events(x, ALL, events),
            "scale_uv": scale.round(8).tolist(), "offset_uv": off.round(3).tolist(),
        })
        write(out, f"erpcore_raw_{label}", ints, meta)

    h = HIRATE
    x, events, raw = load_window(h["subject"], h["tmin"], h["tmax"], tree, picks=h["channels"], sfreq=1024)
    ints, scale, off = quantize(x)
    meta = common_meta(h["subject"], tree)
    meta.update({
        "label": "hirate", "why": h["why"],
        "processing": "cropped from the raw recording, per-channel median removed; native 1024 Hz",
        "window_in_recording_s": [h["tmin"], h["tmax"]],
        "channels": h["channels"], "channels_mne": [MNE_NAME.get(c, c) for c in h["channels"]],
        "channel_types": ["eog" if c in EOG else "eeg" for c in h["channels"]],
        "sfreq": 1024, "n_times": x.shape[1], "events": events,
        "scale_uv": scale.round(8).tolist(), "offset_uv": off.round(3).tolist(),
    })
    write(out, "erpcore_raw_hirate", ints, meta)

    snippets, chunks = [], []
    for g in GALLERY:
        x, events, raw = load_window(g["subject"], g["tmin"], g["tmax"], tree)
        ints, scale, off = quantize(x)
        chunks.append(ints.ravel())
        snippets.append({
            "id": g["id"], "label": g["label"], "subject": g["subject"],
            "window_in_recording_s": [g["tmin"], g["tmax"]],
            "show_channels": g["channels"], "why": g["why"],
            "authors_interpolated": AUTHORS_INTERPOLATED.get(g["subject"]),
            "source_osf_ids": [osf_id(tree[str(g["subject"])][f"{g['subject']}_P3.{e}"]) for e in ("set", "fdt")],
            "n_times": x.shape[1], "events": events,
            "scale_uv": scale.round(8).tolist(), "offset_uv": off.round(3).tolist(),
        })
    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "P3 (active visual oddball)",
        "recording": RECORDING,
        "reference": common_meta(1, tree)["reference"],
        "eog_bipolar": {"HEOG": "HEOG_left - HEOG_right", "VEOG": "VEOG_lower - FP2"},
        "show_channels_note": ("'HEOG' and 'VEOG' in show_channels are the bipolar EOG derivations; "
                               "all other names are scalp channels to show, with the P9/P10 reference "
                               "used when the snippets were chosen"),
        "processing": ("cropped from the raw recordings, per-channel median removed, resampled 1024 -> "
                       "256 Hz with mne.io.Raw.resample (FFT method, MNE 1.13)"),
        "selection": ("candidates found automatically in 11 P3 recordings (participants 1, 2, 4, 6, 7, 9, 13, "
                      "30, 31, 35, 40) and then checked by eye with the P9/P10 reference and a 0.1 Hz "
                      "high-pass for display"),
        "channels": ALL, "channels_mne": [MNE_NAME.get(c, c) for c in ALL],
        "channel_types": ["eeg"] * len(EEG) + ["eog"] * len(EOG),
        "u": u, "sfreq": SFREQ,
        "snippets": snippets, "not_included": NOT_FOUND,
        "events_note": P3_EVENTS, "units": "µV",
        "layout": ("int16 little-endian; snippets concatenated in the order of 'snippets', each "
                   "[channel][time] with all 33 channels; µV = int * scale_uv[channel] + offset_uv[channel] "
                   "of that snippet"),
        "licence": LICENCE, "attribution": ATTRIBUTION,
    }
    write(out, "erpcore_artifacts", np.concatenate(chunks), meta)

    files = {s: [osf_id(tree[str(s)][f"{s}_P3.set"]), osf_id(tree[str(s)][f"{s}_P3.fdt"])] for s in range(1, 41)}
    body = ",\n".join(f"  {s}: ['{a}', '{b}']" for s, (a, b) in files.items())
    Path(args.files_ts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.files_ts).write_text(
        "// Generated by data/scripts/make_erpcore_raw_data.py: OSF ids of the raw P3 recordings\n"
        "// (<subject>_P3.set, <subject>_P3.fdt) of the ERP CORE, for the code panels.\n"
        f"export const ERPCORE_RAW_P3_FILES: Record<number, [string, string]> = {{\n{body},\n}};\n")


if __name__ == "__main__":
    main()
