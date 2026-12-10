"""Alpha-band connectivity matrices for the graph-metrics demos (PhysioNet EEG Motor Movement/Imagery).

For the first 20 participants, the two one-minute baseline runs (eyes open = run 1, eyes closed =
run 2) are average-referenced over the 64 electrodes, high-passed at 0.5 Hz, cut into 2-s epochs
(30 per run) and passed to mne-connectivity's spectral_connectivity_epochs (multitaper, default
bandwidth) for two measures, both averaged over 8.0–12.5 Hz (the COBIDAS MEEG alpha band, 8 to
<13 Hz, at the 0.5 Hz resolution of 2-s epochs):

- coherence ("coh"): the magnitude of coherency, sensitive to volume conduction;
- the weighted phase lag index ("wpli"), insensitive to zero-lag mixing.

The browser only thresholds and summarizes these matrices, so the page's numbers equal what the
code below gives.

Run from the repository root (needs mne and mne-connectivity; EEGBCI runs are downloaded by MNE
from physionet.org the first time, ~50 MB):

    python data/scripts/make_graph_metrics_data.py --out public/data

Outputs:
    public/data/gm_eegbci_alpha.json   metadata: channels, 2-D layout positions, scaling
    public/data/gm_eegbci_alpha.bin    uint16, layout [condition][measure][subject][pair]
                                       (pairs: upper triangle i < j in row order; value / 65535)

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
from mne_connectivity import spectral_connectivity_epochs

SUBJECTS = list(range(1, 21))  # first 20 participants, no selection on data quality
RUNS = {"open": 1, "closed": 2}
MEASURES = ["coh", "wpli"]
FMIN, FMAX = 8.0, 12.5  # alpha, 8 to <13 Hz at 0.5 Hz resolution
EPOCH = 2.0  # s
DURATION = 60.0  # s kept from each run


def load_epochs(subject, run, path=None):
    (fname,) = eegbci.load_data(subject, [run], path=path, update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)  # e.g. "C3.." -> "C3"
    raw.set_montage("standard_1005", verbose="error")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    raw.filter(0.5, None, picks="eeg", verbose="error")
    raw.crop(0, DURATION - 1 / raw.info["sfreq"])
    return mne.make_fixed_length_epochs(raw, duration=EPOCH, preload=True, verbose="error")


def alpha_connectivity(epochs):
    con = spectral_connectivity_epochs(
        epochs, method=MEASURES, mode="multitaper", fmin=FMIN, fmax=FMAX, faverage=True, verbose="error"
    )
    n = len(epochs.ch_names)
    out = {}
    for m, c in zip(MEASURES, con):
        dense = c.get_data(output="dense")[:, :, 0]  # lower triangle filled
        full = dense + dense.T
        out[m] = full[np.triu_indices(n, k=1)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="public/data", type=Path)
    parser.add_argument("--mne-data", default=None, help="Folder for the MNE dataset cache")
    args = parser.parse_args()

    values = {c: {m: [] for m in MEASURES} for c in RUNS}
    ch_names, pos2d, n_epochs = None, None, {}
    for cond, run in RUNS.items():
        n_epochs[cond] = []
        for subject in SUBJECTS:
            epochs = load_epochs(subject, run, path=args.mne_data)
            if ch_names is None:
                ch_names = epochs.ch_names
                # 2-D positions as MNE draws topomaps (head radius about 0.095 m)
                pos2d = mne.channels.layout._find_topomap_coords(epochs.info, picks="eeg")
            assert epochs.ch_names == ch_names
            n_epochs[cond].append(len(epochs))
            con = alpha_connectivity(epochs)
            for m in MEASURES:
                values[cond][m].append(con[m])
            print(cond, subject, len(epochs), {m: round(float(np.mean(con[m])), 4) for m in MEASURES})

    blocks = []
    for cond in RUNS:
        for m in MEASURES:
            for v in values[cond][m]:
                assert v.min() >= 0 and v.max() <= 1
                blocks.append(np.round(np.asarray(v) * 65535).astype("<u2"))
    args.out.mkdir(parents=True, exist_ok=True)
    np.concatenate(blocks).tofile(args.out / "gm_eegbci_alpha.bin")
    meta = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb 1.0.0)",
        "subjects": SUBJECTS,
        "runs": RUNS,
        "conditions": list(RUNS),
        "measures": MEASURES,
        "channels": ch_names,
        "pos2d": [[round(float(x), 5), round(float(y), 5)] for x, y in pos2d],
        "n_epochs": n_epochs,
        "band_hz": [FMIN, FMAX],
        "processing": (
            "average reference (64 electrodes); 0.5 Hz high-pass (FIR); first 60 s of each baseline run; "
            "2-s epochs; mne-connectivity spectral_connectivity_epochs, multitaper (default bandwidth), "
            "averaged over 8.0-12.5 Hz"
        ),
        "layout": "uint16 little-endian, [condition][measure][subject][pair], pairs i<j in row order; value = int / 65535",
        "licence": "Open Data Commons Attribution License v1.0 (PhysioNet eegmmidb)",
    }
    (args.out / "gm_eegbci_alpha.json").write_text(json.dumps(meta, indent=1))
    print("wrote", args.out / "gm_eegbci_alpha.bin")


if __name__ == "__main__":
    main()
