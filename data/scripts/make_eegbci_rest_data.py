"""Resting-state demo files from the PhysioNet EEG Motor Movement/Imagery dataset.

Downloads (via MNE) the two one-minute baseline runs of each participant, eyes open (run 1)
and eyes closed (run 2), and writes continuous data for eight electrodes as compact binary
files, one per electrode, for the browser demos on the spectral-analysis pages (a demo that shows
one electrode downloads only that electrode's file).

Run from the repository root (needs access to physionet.org; ~50 MB download the first time,
cached by MNE afterwards):

    python data/scripts/make_eegbci_rest_data.py --out public/data

Outputs:
    public/data/eegbci_rest.json         metadata (sampling rate, channels, per-recording scaling)
    public/data/eegbci_rest_<ch>.bin     int16 samples of electrode <ch>, layout [condition][subject][time]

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

SUBJECTS = list(range(1, 21))  # first 20 participants, no selection on data quality
RUNS = {"open": 1, "closed": 2}  # baseline runs: eyes open, eyes closed
CHANNELS = ["F7", "F3", "F4", "F8", "Cz", "Pz", "O1", "O2"]
DURATION = 60.0  # s kept from each run
L_FREQ = 0.5  # high-pass (Hz); no low-pass and no notch filter, so line noise at 60 Hz stays visible


def load_run(subject, run, path=None):
    """One baseline run: average reference over all 64 electrodes, 0.5 Hz high-pass."""
    (fname,) = eegbci.load_data(subject, [run], path=path, update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)  # e.g. "C3.." -> "C3"
    raw.set_eeg_reference("average", projection=False, verbose="error")
    raw.filter(L_FREQ, None, picks="eeg", verbose="error")
    n = int(round(DURATION * raw.info["sfreq"]))
    data = raw.get_data(picks=CHANNELS)[:, :n]  # volts
    assert data.shape[1] == n, f"subject {subject} run {run} is shorter than {DURATION} s"
    return raw.info["sfreq"], data


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="public/data", type=Path)
    parser.add_argument("--mne-data", default=None, help="Folder for the MNE dataset cache")
    args = parser.parse_args()

    ints, scales = {}, {}
    sfreq = None
    for cond, run in RUNS.items():
        ints[cond], scales[cond] = [], []
        for subject in SUBJECTS:
            sfreq, data = load_run(subject, run, path=args.mne_data)
            # One scale per recording and channel, so a single artefact does not cost the others precision.
            scale = np.abs(data).max(axis=1) / 32767.0
            ints[cond].append(np.round(data / scale[:, None]).astype("<i2"))
            scales[cond].append([float(s * 1e6) for s in scale])  # µV per integer step
        print(f"{cond}: {len(SUBJECTS)} participants")

    meta = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb 1.0.0)",
        "subjects": SUBJECTS,
        "runs": RUNS,
        "channels": CHANNELS,
        "conditions": list(RUNS),
        "sfreq": float(sfreq),
        "n_times": int(round(DURATION * sfreq)),
        "scale_uv": scales,  # [condition][subject][channel]: multiply int16 values by this to get µV
        "layout": "one file per channel, eegbci_rest_<channel>.bin: int16 little-endian, [condition][subject][time], conditions in the order listed",
        "preprocessing": f"average reference (64 electrodes); {L_FREQ} Hz high-pass (FIR); no notch filter",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for c, ch in enumerate(CHANNELS):
        with open(args.out / f"eegbci_rest_{ch}.bin", "wb") as f:
            for cond in meta["conditions"]:
                for block in ints[cond]:
                    f.write(block[c].tobytes())
    (args.out / "eegbci_rest.json").write_text(json.dumps(meta, indent=2))
    size = sum((args.out / f"eegbci_rest_{ch}.bin").stat().st_size for ch in CHANNELS) / 1e6
    print(f"Wrote {args.out}/eegbci_rest_<channel>.bin, {len(CHANNELS)} files ({size:.2f} MB)")
    sanity_check(meta, ints)


def read_channel(folder, channel):
    """int16 samples of one channel as written by main(): array [condition][subject][time]."""
    meta = json.loads((Path(folder) / "eegbci_rest.json").read_text())
    ints = np.fromfile(Path(folder) / f"eegbci_rest_{channel}.bin", dtype="<i2")
    return ints.reshape(len(meta["conditions"]), len(meta["subjects"]), meta["n_times"])


def sanity_check(meta, ints):
    """Alpha (8-12 Hz) power at O1/O2 should be higher with eyes closed (the Berger effect)."""
    from mne.time_frequency import psd_array_welch

    sfreq = meta["sfreq"]
    occ = [meta["channels"].index(c) for c in ("O1", "O2")]
    ratio = []
    for k in range(len(meta["subjects"])):
        p = {}
        for cond in meta["conditions"]:
            x = ints[cond][k][occ].astype(float) * np.array(meta["scale_uv"][cond][k])[occ, None]
            psd, f = psd_array_welch(x, sfreq, fmin=1, fmax=40, n_fft=int(2 * sfreq), verbose="error")
            p[cond] = psd[:, (f >= 8) & (f <= 12)].mean()
        ratio.append(p["closed"] / p["open"])
    print(f"Sanity check: occipital alpha power, eyes closed / open: median {np.median(ratio):.2f} "
          f"(higher with eyes closed in {sum(r > 1 for r in ratio)} of {len(ratio)} participants)")


if __name__ == "__main__":
    main()
