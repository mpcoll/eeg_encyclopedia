"""Single-trial N170 amplitudes with image identity, for the mixed-models page.

The ERP CORE N170 task (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465) shows 40
faces and 40 cars (event codes 1-40 and 41-80), plus scrambled versions, each image twice, in
random order. Each image is an "item": the faces-vs-cars effect is estimated over a sample of
participants AND a sample of images, so both are random factors (crossed, with images nested in
category).

For each of the 37 participants included by the authors, this script reads the authors' epoched,
ICA-corrected file (as make_erpcore_data.py does), keeps the face and car epochs in the authors' bins 1 and 2 (correct responses) that they did
not flag for artifacts, re-applies their baseline (-200 to 0 ms) and takes the mean voltage at PO8
from 110 to 150 ms: the authors' N170 measurement (Script12_Measure_ERPs.m: PO8, 110-150 ms). The
per-participant means of these values reproduce the authors' mean amplitudes (checked below).

Run from the repository root (needs the ERP CORE N170 epoch files, cached by
make_erpcore_data.py in ~/mne_data/ERP_CORE):

    python data/scripts/make_mixed_models_data.py --out public/data

Output: public/data/mm_n170_items.json, with one row per trial:
    s     participant index (0-based, order of "subjects")
    item  image index 0-79 (0-39 faces = codes 1-40, 40-79 cars = codes 41-80)
    amp   mean voltage at PO8, 110-150 ms, µV (rounded to 0.01 µV)
    pos   position of the trial among that participant's epochs (0-based, all 320 stimuli)

Licence: derived from ERP CORE, CC BY-SA 4.0, credited as "ERP CORE by Emily S. Kappenman and
Steven J. Luck".
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import PARADIGMS, epochs_for, osf_tree, rebaseline  # noqa: E402

WINDOW_MS = (110, 150)
CHAN = "PO8"


def image_codes(epochs):
    inv = {v: k for k, v in epochs.event_id.items()}
    return np.array([int(re.search(r"\((\d+)\)", inv[e]).group(1)) for e in epochs.events[:, 2]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    args = ap.parse_args()
    out = Path(args.out)
    p = PARADIGMS["N170"]
    tree = osf_tree("N170", p["node"])
    meta_n170 = json.loads((out / "erpcore_n170.json").read_text())
    subjects = meta_n170["subjects"]
    authors = meta_n170["authors_scores"]["mean_amp_parents"]

    rows = []
    checks = []
    for si, s in enumerate(subjects):
        epochs, flagged, bins, rts = epochs_for("N170", s, tree)
        codes = image_codes(epochs)
        times_ms = epochs.times * 1000
        x = epochs.get_data(picks=[CHAN])[:, 0] * 1e6
        x = rebaseline(x, times_ms, p["baseline"])
        # ERPLAB's convention: from the sample nearest the window start to the one nearest its end
        i0 = int(np.argmin(np.abs(times_ms - WINDOW_MS[0])))
        i1 = int(np.argmin(np.abs(times_ms - WINDOW_MS[1])))
        amp = x[:, i0 : i1 + 1].mean(1)
        # the authors' bins 1 and 2 (faces / cars with a correct response), not flagged
        in_bin = np.array([bool(b & {1, 2}) for b in bins])
        keep = (~flagged) & in_bin & (codes >= 1) & (codes <= 80)
        assert all((codes[i] <= 40) == (1 in bins[i]) for i in np.where(keep)[0])
        for i in np.where(keep)[0]:
            rows.append([si, int(codes[i]) - 1, round(float(amp[i]), 2), int(i)])
        # check: mean of faces and of cars against the authors' parent-wave scores
        f = amp[keep & (codes <= 40)].mean()
        c = amp[keep & (codes > 40)].mean()
        checks.append((s, f, c, authors[si] if authors else None))
    print("participant, faces mean, cars mean, authors' parent scores")
    for c in checks[:5]:
        print(c)
    err = max(max(abs(f - a[0]), abs(c - a[1])) for _, f, c, a in checks)
    print("largest difference from the authors' scores:", err, "µV")
    assert err < 0.01

    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "licence": meta_n170["licence"],
        "attribution": meta_n170["attribution"],
        "paradigm": "N170",
        "description": "single-trial mean voltage at PO8, 110-150 ms (the authors' N170 measure), face and car "
        "epochs with a correct response (the authors' bins 1 and 2) not flagged for artifacts, baseline -200 to 0 ms; item = image (0-39 faces = codes 1-40, "
        "40-79 cars = codes 41-80), each shown twice",
        "subjects": subjects,
        "columns": ["s", "item", "amp", "pos"],
        "units": "µV",
        "rows": rows,
    }
    (out / "mm_n170_items.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(len(rows), "rows", (out / "mm_n170_items.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
