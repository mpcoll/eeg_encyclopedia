"""Demo data for the microstates page, from the PhysioNet EEG Motor Movement/Imagery dataset.

For the first 20 participants, the two one-minute baseline runs (eyes open, run 1; eyes closed,
run 2) are average-referenced over the 64 electrodes, band-passed 2-20 Hz (MNE's default FIR,
zero-phase) and resampled to 128 Hz. Two crude cleaning steps stand in for a real preprocessing
pipeline: three channels with grossly abnormal variance (see BAD_CHANNELS) are interpolated, and
every stretch where the GFP exceeds 3 times its median (blinks and eye movements, mostly with eyes
open), padded by 100 ms, is annotated as bad and left out of clustering and back-fitting. Then:

1. Demo recording: 25 s (5-30 s) of both runs of one participant, all 64 electrodes, written as
   int16 with a scale per channel, for the browser demos (clustering and back-fitting run there).
2. Group analysis with pycrostates (the browser only displays these numbers): per participant and
   run, modified k-means (4 classes, 100 initializations) on the GFP peaks of the whole minute;
   group maps by clustering the 160 individual maps again (4 classes); back-fitting of every
   recording with the group maps (temporal smoothing factor 10, half window 5 samples, first and
   last segments rejected); class parameters (mean duration, occurrence, coverage, GEV).

Run from the repository root (needs mne, pycrostates; the EEGBCI files are cached by MNE):

    python data/scripts/make_microstates_data.py --out public/data

Outputs:
    public/data/ms_eegbci.json   metadata, group maps and per-participant parameters
    public/data/ms_eegbci.bin    int16 samples, layout [condition][channel][time]

Dataset: Schalk et al. (2004), doi:10.1109/TBME.2004.827072; Goldberger et al. (2000),
doi:10.1161/01.CIR.101.23.e215. Open Data Commons Attribution License v1.0
(https://physionet.org/content/eegmmidb/1.0.0/).
"""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pycrostates
from mne.datasets import eegbci
from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from pycrostates.preprocessing import extract_gfp_peaks

SUBJECTS = list(range(1, 21))
RUNS = {"open": 1, "closed": 2}
DEMO_SUBJECT = 2
SFREQ = 128.0
BAND = (2.0, 20.0)
DEMO_WINDOW = (5.0, 30.0)  # s kept for the browser demo
GROUP = dict(n_clusters=4, n_init=100, max_iter=300, tol=1e-6)
PREDICT = dict(factor=10, half_window_size=5, reject_edges=True)
SEED = 42
# Channels whose log-variance is > 6 robust SD above the median in at least one run
BAD_CHANNELS = {3: ["C4", "CP6"], 4: ["FT8"]}
CLASS_ORDER = [0, 3, 2, 1]  # pycrostates cluster index for A, B, C, D (seed 42)
GFP_LIMIT = 3.0  # x median GFP
PAD = 0.1  # s added on each side of a high-GFP stretch
# Order of the 64 EEGBCI electrodes in the site's template montage ('64' in src_mesh.json)
CHANNELS = [
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz",
    "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FT8", "T7", "T8",
    "T9", "T10", "TP7", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3",
    "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
]


def load_run(subject, run, path=None):
    (fname,) = eegbci.load_data(subject, [run], path=path, update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)
    raw.pick(CHANNELS)  # also puts the channels in the template's order
    raw.set_montage("standard_1005", verbose="error")
    if subject in BAD_CHANNELS:
        raw.info["bads"] = BAD_CHANNELS[subject]
        raw.interpolate_bads(reset_bads=True, verbose="error")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    raw.filter(*BAND, picks="eeg", verbose="error")
    raw.resample(SFREQ, verbose="error")
    raw.crop(0, 60.0, include_tmax=False)
    raw.set_annotations(high_gfp_annotations(raw))
    return raw


def high_gfp_intervals(gfp, sfreq):
    """Sample intervals [start, stop) where the GFP exceeds GFP_LIMIT x its median, padded."""
    over = gfp > GFP_LIMIT * np.median(gfp)
    pad = int(round(PAD * sfreq))
    mask = np.zeros(gfp.size, bool)
    for i in np.flatnonzero(over):
        mask[max(0, i - pad) : i + pad + 1] = True
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def high_gfp_annotations(raw):
    gfp = raw.get_data().std(axis=0)
    iv = high_gfp_intervals(gfp, raw.info["sfreq"])
    sf = raw.info["sfreq"]
    return mne.Annotations([a / sf for a, _ in iv], [(b - a) / sf for a, b in iv], ["BAD_gfp"] * len(iv))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="public/data", type=Path)
    parser.add_argument("--mne-data", default=None)
    args = parser.parse_args()
    mne.set_log_level("error")

    raws = {c: [load_run(s, r, args.mne_data) for s in SUBJECTS] for c, r in RUNS.items()}

    # 1. demo recording
    i0, i1 = (int(round(t * SFREQ)) for t in DEMO_WINDOW)
    demo = {c: raws[c][SUBJECTS.index(DEMO_SUBJECT)].get_data()[:, i0:i1] * 1e6 for c in RUNS}
    demo_bad = {}
    for c in RUNS:
        gfp = raws[c][SUBJECTS.index(DEMO_SUBJECT)].get_data().std(axis=0)
        iv = high_gfp_intervals(gfp, SFREQ)  # thresholds from the whole minute
        demo_bad[c] = [[max(a, i0) - i0, min(b, i1) - i0] for a, b in iv if b > i0 and a < i1]
    ints, scales = [], {}
    for c in RUNS:
        x = demo[c]
        sc = np.abs(x).max(axis=1) / 32000
        ints.append(np.round(x / sc[:, None]).astype("<i2"))
        scales[c] = sc.tolist()

    # 2. group analysis
    individual = {c: [] for c in RUNS}
    for c in RUNS:
        for raw in raws[c]:
            peaks = extract_gfp_peaks(raw, min_peak_distance=2)
            km = ModKMeans(random_state=SEED, **GROUP)
            km.fit(peaks, n_jobs=1, verbose="error")
            individual[c].append(km.cluster_centers_)
    all_maps = np.concatenate([m for c in RUNS for m in individual[c]], axis=0)  # (160, 64)
    group = ModKMeans(random_state=SEED, **GROUP)
    group.fit(ChData(all_maps.T, raws["open"][0].info), n_jobs=1, verbose="error")
    # Order the classes as the canonical A-D (Michel & Koenig, 2018), judged by eye from the maps
    # this run produces: A left-posterior to right-frontal, B right-posterior to left-frontal,
    # C anterior-posterior, D fronto-central.
    group.reorder_clusters(order=CLASS_ORDER)
    group.rename_clusters(new_names=["A", "B", "C", "D"])
    maps = group.cluster_centers_
    maps = maps / np.linalg.norm(maps, axis=1, keepdims=True)

    params = {c: [] for c in RUNS}
    for c in RUNS:
        for raw in raws[c]:
            seg = group.predict(raw, **PREDICT, verbose="error")
            p = seg.compute_parameters(norm_gfp=True)
            labels = seg.labels
            data = raw.get_data()
            good = np.ones(labels.size, bool)
            for a, b in high_gfp_intervals(data.std(axis=0), SFREQ):
                good[a:b] = False
            data, labels = data[:, good], labels[good]
            gfp = data.std(axis=0)
            labelled = labels >= 0
            corr = np.zeros(labels.size)
            d = data - data.mean(axis=0)
            mm = maps - maps.mean(axis=1, keepdims=True)
            mm /= np.linalg.norm(mm, axis=1, keepdims=True)
            dn = d / np.linalg.norm(d, axis=0)
            corr[labelled] = np.abs(np.sum(mm[labels[labelled]].T * dn[:, labelled], axis=0))
            gev = float(np.sum((gfp[labelled] * corr[labelled]) ** 2) / np.sum(gfp**2))
            params[c].append({
                "meandurs_ms": [1000 * p[f"{k}_meandurs"] for k in "ABCD"],
                "occurrences": [p[f"{k}_occurrences"] for k in "ABCD"],
                "timecov": [p[f"{k}_timecov"] for k in "ABCD"],
                "gev": gev,
                "excluded": float(1 - good.mean()),
            })
    # correlation of each participant's individual maps with the group maps (polarity ignored)
    match = {c: [] for c in RUNS}
    for c in RUNS:
        for m in individual[c]:
            r = np.abs(np.corrcoef(np.vstack([m, maps]))[:4, 4:])
            match[c].append(r.round(4).tolist())

    meta = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb 1.0.0)",
        "licence": "Open Data Commons Attribution License v1.0",
        "subjects": SUBJECTS,
        "demo_subject": DEMO_SUBJECT,
        "conditions": list(RUNS),
        "channels": CHANNELS,
        "sfreq": SFREQ,
        "n_times": int(i1 - i0),
        "demo_window_s": list(DEMO_WINDOW),
        "scale_uv": scales,
        "bad_intervals": demo_bad,
        "bad_channels": {str(k): v for k, v in BAD_CHANNELS.items()},
        "gfp_limit": GFP_LIMIT,
        "pad_s": PAD,
        "layout": "int16 little-endian, [condition][channel][time], conditions in the order listed",
        "preprocessing": "average reference (64 electrodes); 2-20 Hz band-pass (MNE FIR, zero-phase); resampled 160 -> 128 Hz",
        "group": {
            "class_names": ["A", "B", "C", "D"],
            "software": f"pycrostates {pycrostates.__version__}, MNE {mne.__version__}",
            "kmeans": GROUP,
            "predict": PREDICT,
            "maps": maps.round(5).tolist(),
            "individual_maps": {c: [m.round(4).tolist() for m in individual[c]] for c in RUNS},
            "individual_match": match,
            "params": params,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ms_eegbci.json").write_text(json.dumps(meta, separators=(",", ":")))
    np.concatenate(ints, axis=0).tofile(args.out / "ms_eegbci.bin")


if __name__ == "__main__":
    main()
