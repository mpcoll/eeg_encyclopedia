"""Real-data demo files from the PhysioNet EEG Motor Movement/Imagery dataset.

Downloads (via MNE) the runs in which participants opened and closed their left or
right fist on cue, cuts epochs around each cue, and writes single-trial data for
electrodes C3 and C4 as a compact binary file for the browser demos.

Run from the repository root (needs access to physionet.org; ~75 MB download the
first time, cached by MNE afterwards):

    python data/scripts/make_eegbci_data.py --out public/data

Outputs:
    public/data/eegbci_motor.json   metadata (sampling rate, times, trial counts, scaling)
    public/data/eegbci_motor.bin    int16 samples, layout [condition][trial][channel][time]

Dataset: Schalk et al. (2004), doi:10.1109/TBME.2004.827072; Goldberger et al. (2000),
doi:10.1161/01.CIR.101.23.e215. Data are available under the Open Data Commons
Attribution License v1.0 (see https://physionet.org/content/eegmmidb/1.0.0/).
"""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

SUBJECTS = list(range(1, 11))  # first 10 participants, no selection on data quality
RUNS = [3, 7, 11]  # motor execution: open and close left or right fist
CHANNELS = ["C3", "C4"]
EVENT_ID = {"left": 2, "right": 3}  # T1 = left fist, T2 = right fist (T0 = rest)
TMIN, TMAX = -2.5, 7.0  # s around the cue; the movement period lasts ~4.1 s
L_FREQ, H_FREQ = 1.0, 35.0
DECIM = 2  # 160 Hz -> 80 Hz (after the 35 Hz low-pass)


def load_subject(subject, path=None):
    """Raw data of one participant: the three motor-execution runs, concatenated."""
    files = eegbci.load_data(subject, RUNS, path=path, update_path=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)  # e.g. "C3.." -> "C3"
    return raw


def epochs_from_raw(raw):
    """Average reference, band-pass filter and epoch around left/right fist cues."""
    raw = raw.copy()
    raw.set_eeg_reference("average", projection=False, verbose="error")
    raw.filter(L_FREQ, H_FREQ, picks="eeg", verbose="error")
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 2, "T2": 3}, verbose="error")
    epochs = mne.Epochs(
        raw,
        events,
        event_id=EVENT_ID,
        tmin=TMIN,
        tmax=TMAX,
        baseline=None,
        picks=CHANNELS,
        decim=DECIM,
        preload=True,
        reject_by_annotation=False,
        verbose="error",
    )
    return epochs


def build(epochs_list):
    """Stack epochs from all participants into the demo arrays."""
    sfreq = epochs_list[0].info["sfreq"]
    times = epochs_list[0].times
    data = {}
    for cond in EVENT_ID:
        data[cond] = np.concatenate([ep[cond].get_data(picks=CHANNELS) for ep in epochs_list])  # (n, 2, t), volts
    peak = max(np.abs(d).max() for d in data.values())
    scale = peak / 32767.0  # volts per integer step
    ints = {c: np.round(d / scale).astype("<i2") for c, d in data.items()}
    meta = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb 1.0.0)",
        "subjects": SUBJECTS,
        "runs": RUNS,
        "channels": CHANNELS,
        "conditions": list(EVENT_ID),
        "n_trials": {c: int(d.shape[0]) for c, d in ints.items()},
        "sfreq": float(sfreq),
        "tmin": float(times[0]),
        "n_times": int(len(times)),
        "scale_uv": float(scale * 1e6),  # multiply int16 values by this to get microvolts
        "layout": "int16 little-endian, [condition][trial][channel][time], conditions in the order listed",
        "preprocessing": f"average reference; {L_FREQ}-{H_FREQ} Hz band-pass (FIR); decimated by {DECIM}",
        "movement_end_s": 4.1,
    }
    return meta, ints


def sanity_check(meta, ints):
    """Print the beta ERD at C3 for right-hand movements (expected: clear power decrease)."""
    from mne.time_frequency import tfr_array_morlet

    sfreq = meta["sfreq"]
    times = meta["tmin"] + np.arange(meta["n_times"]) / sfreq
    x = ints["right"][:, :1, :].astype(float)  # C3
    freqs = np.arange(15.0, 26.0)
    power = tfr_array_morlet(x, sfreq, freqs, n_cycles=7.0, output="avg_power", zero_mean=False)[0].mean(0)
    base = power[(times >= -1.5) & (times <= -0.5)].mean()
    move = power[(times >= 0.5) & (times <= 3.5)].mean()
    print(f"Sanity check: beta (15-25 Hz) power at C3 during right-hand movement = {100 * (move / base - 1):+.1f}% vs baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="public/data", type=Path)
    parser.add_argument("--mne-data", default=None, help="Folder for the MNE dataset cache")
    args = parser.parse_args()

    epochs_list = []
    for subject in SUBJECTS:
        epochs = epochs_from_raw(load_subject(subject, path=args.mne_data))
        print(f"Subject {subject:3d}: {len(epochs['left'])} left, {len(epochs['right'])} right")
        epochs_list.append(epochs)

    meta, ints = build(epochs_list)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "eegbci_motor.bin", "wb") as f:
        for cond in meta["conditions"]:
            f.write(ints[cond].tobytes())
    (args.out / "eegbci_motor.json").write_text(json.dumps(meta, indent=2))
    size = (args.out / "eegbci_motor.bin").stat().st_size / 1e6
    print(f"Wrote {args.out}/eegbci_motor.bin ({size:.2f} MB): {meta['n_trials']}")
    sanity_check(meta, ints)


if __name__ == "__main__":
    main()
