"""Delorme (2023)-style evaluation of minimal preprocessing on the ERP CORE P3 recordings.

For the classic-result demo of the preprocessing/import-inspection page. Delorme (2023,
doi:10.1038/s41598-023-27528-0) measured the effect of preprocessing steps by the percentage of
channels showing a significant difference between two conditions (unpaired t-test, p < 0.05) on
the potential averaged over a 100 ms window, in epochs from -0.3 to 0.7 s without baseline
correction, using random draws (with replacement) of 50 trials per condition. We apply the same
measure to the raw continuous P3 (active visual oddball) recordings of the 40 ERP CORE
participants (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465), rare vs frequent
stimuli, for a grid of minimal pipelines:

  * high-pass filter: none, or a 4th-order Butterworth filter applied forward and backward
    (MNE method="iir"), at 0.01, 0.1, 0.25, 0.5, 0.75 or 1 Hz (Delorme's cutoffs);
  * reference: mean of P9 and P10 (the ERP CORE authors' choice for the P3) or the average of
    the 30 scalp channels (the recordings are single-ended and must be referenced);
  * baseline: none (as Delorme) or the mean from -200 to 0 ms subtracted.

Every step before that is fixed: the raw 1024 Hz recording, resampled to 256 Hz with MNE's
polyphase method (which does not shift the data in time), each channel's median removed; all
stimulus events (rare: the letter that was the target of the block), shifted by 26 ms for the
LCD delay, as the authors did. Delorme drew 20,000 resamples; we draw 2,000 (seed fixed).

The 100 ms window is chosen as Delorme did, on the 0.5 Hz high-pass data: the window (start
0 to 600 ms in 50 ms steps) with the highest median percentage across participants, with the
P9/P10 reference and no baseline.

Run from the repository root (downloads the 40 raw recordings from OSF, about 50 MB each, cached
by pooch in the same folder as the code panels' loader):

    python data/scripts/make_import_inspection_data.py --out public/data

Output: public/data/ii_delorme_erpcore.json

With --events, the script instead writes public/data/ii_events_erpcore.json: the event list of every
raw P3 recording (sample index at 1024 Hz and code, as recorded, without the 26 ms shift), for the
demo that checks event counts and timing.

Licence of the underlying data: CC BY-SA 4.0, "ERP CORE by Emily S. Kappenman and Steven J. Luck"
(doi:10.18115/D5JW4R).
"""

import argparse
import json
import re
from pathlib import Path

import mne
import numpy as np
import pooch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
FILES_TS = ROOT / "src/components/demos/preproc/code/erpcoreRawFiles.ts"
CUTOFFS = [None, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0]
REFS = ["p9p10", "average"]
BASELINES = [None, (-0.2, 0.0)]
SFREQ = 256.0
N_DRAW, N_BOOT, SEED = 50, 2000, 0
WINDOW_STARTS = np.round(np.arange(0.0, 0.601, 0.05), 3)


def osf_files():
    """participant -> (OSF id of <participant>_P3.set, OSF id of <participant>_P3.fdt)."""
    text = FILES_TS.read_text()
    return {int(s): (a, b) for s, a, b in re.findall(r"(\d+): \['(\w+)', '(\w+)'\]", text)}


def load_erpcore_raw(subject, files):
    """As the code panels' loader: raw P3 recording, 1024 Hz, single-ended, EOG typed."""
    set_id, fdt_id = files[subject]
    folder = Path(pooch.os_cache("erpcore_raw"))
    for ext, osf_id in ((".fdt", fdt_id), (".set", set_id)):
        pooch.retrieve(f"https://osf.io/download/{osf_id}/", known_hash=None, fname=f"{subject}_P3{ext}", path=folder)
    raw = mne.io.read_raw_eeglab(folder / f"{subject}_P3.set", preload=True, verbose="error")
    raw.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})
    raw.set_channel_types({"HEOG_left": "eog", "HEOG_right": "eog", "VEOG_lower": "eog"})
    return raw


def stimulus_events(raw):
    """Stimulus events (codes 11-55), shifted by 26 ms; event id 1 = rare, 2 = frequent."""
    events, event_id = mne.events_from_annotations(raw, verbose="error")
    code_of = {v: int(k) for k, v in event_id.items() if k.isdigit()}
    out = []
    for sample, _, ev in events:
        code = code_of.get(ev)
        if code is None or not 11 <= code <= 55:
            continue
        out.append([sample + int(round(0.026 * raw.info["sfreq"])), 0, 1 if code // 10 == code % 10 else 2])
    return np.array(out, int)


def prepare(raw):
    """Resample to 256 Hz (polyphase) and remove each channel's median."""
    events = stimulus_events(raw)
    raw = raw.copy().pick("eeg")
    raw, events = raw.resample(SFREQ, method="polyphase", events=events)
    raw.apply_function(lambda x: x - np.median(x))
    return raw, events


def window_amplitudes(raw, events, cutoff, ref, baseline, starts):
    """Mean potential (µV) per epoch and channel in each 100 ms window: {start: (rare, frequent)}."""
    raw = raw.copy()
    if cutoff is not None:
        raw.filter(cutoff, None, method="iir", iir_params=dict(order=4, ftype="butter", output="sos"), verbose="error")
    raw.set_eeg_reference(["P9", "P10"] if ref == "p9p10" else "average", verbose="error")
    epochs = mne.Epochs(raw, events, dict(rare=1, frequent=2), tmin=-0.3, tmax=0.7, baseline=baseline, preload=True, verbose="error")
    t = epochs.times
    out = {}
    for s in starts:
        win = (t >= s - 1e-9) & (t < s + 0.1 - 1e-9)
        out[s] = tuple(epochs[c].get_data(units="uV")[:, :, win].mean(-1) for c in ("rare", "frequent"))
    return out


def percent_significant(a, b, rng):
    """Delorme's measure: mean % of channels with p < 0.05 (unpaired t-test) over draws of 50 trials per condition."""
    ia = rng.integers(0, len(a), (N_BOOT, N_DRAW))
    ib = rng.integers(0, len(b), (N_BOOT, N_DRAW))
    xa, xb = a[ia], b[ib]  # draws x trials x channels
    ma, mb = xa.mean(1), xb.mean(1)
    va, vb = xa.var(1, ddof=1), xb.var(1, ddof=1)
    sp = np.sqrt((va + vb) / 2 * (2 / N_DRAW))
    t = (ma - mb) / sp
    p = 2 * stats.t.sf(np.abs(t), 2 * N_DRAW - 2)
    return float(100 * (p < 0.05).mean())


def export_events(files, subjects, out):
    """Every event of each raw recording: sample index (1024 Hz) and numeric code, as recorded."""
    rows = []
    for subject in subjects:
        raw = load_erpcore_raw(subject, files)
        events, event_id = mne.events_from_annotations(raw, verbose="error")
        code_of = {v: int(k) for k, v in event_id.items() if k.isdigit()}
        keep = [(int(s), code_of[e]) for s, _, e in events if e in code_of]
        rows.append(dict(subject=subject, n_times=int(raw.n_times), sample=[k[0] for k in keep], code=[k[1] for k in keep]))
        print(f"participant {subject}: {len(keep)} events", flush=True)
    meta = dict(
        dataset="ERP CORE (Kappenman et al., 2021)",
        paradigm="P3 (active visual oddball)",
        licence="CC BY-SA 4.0 (License.txt shipped with the ERP CORE data)",
        attribution="ERP CORE by Emily S. Kappenman and Steven J. Luck, doi:10.18115/D5JW4R (Kappenman et al., 2021, NeuroImage 225:117465). Event lists of the raw P3 recordings.",
        sfreq=1024.0,
        codes="P3_Event_Code_Scheme.xlsx: stimulus codes 11-55, tens digit = target letter of the block (A-E = 1-5), ones digit = letter shown; 201 = correct response, 202 = incorrect response",
        timing="as recorded; the ERP CORE scripts shift stimulus codes 26 ms later for the LCD monitor delay measured with a photosensor (README_P3.txt)",
        layout="subjects[i].sample[k], subjects[i].code[k]",
        subjects=rows,
    )
    out = Path(out) / "ii_events_erpcore.json"
    out.write_text(json.dumps(meta, allow_nan=False, separators=(",", ":")))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    ap.add_argument("--subjects", default="1-40")
    ap.add_argument("--events", action="store_true", help="write the event lists instead")
    args = ap.parse_args()
    lo, hi = (int(v) for v in args.subjects.split("-"))
    files = osf_files()
    mne.set_log_level("error")
    if args.events:
        export_events(files, range(lo, hi + 1), args.out)
        return

    per_subject = []
    for subject in range(lo, hi + 1):
        raw, events = prepare(load_erpcore_raw(subject, files))
        n_rare, n_freq = int((events[:, 2] == 1).sum()), int((events[:, 2] == 2).sum())
        grid = {}
        for cutoff in CUTOFFS:
            for ref in REFS:
                for baseline in BASELINES:
                    grid[(cutoff, ref, baseline)] = window_amplitudes(raw, events, cutoff, ref, baseline, WINDOW_STARTS)
        per_subject.append((subject, n_rare, n_freq, grid))
        print(f"participant {subject}: {n_rare} rare, {n_freq} frequent", flush=True)

    # The window, chosen on 0.5 Hz high-pass data, P9/P10 reference, no baseline (as Delorme)
    medians = []
    for s in WINDOW_STARTS:
        vals = [percent_significant(*g[(0.5, "p9p10", None)][s], np.random.default_rng(SEED)) for _, _, _, g in per_subject]
        medians.append(float(np.median(vals)))
    start = float(WINDOW_STARTS[int(np.argmax(medians))])
    print("median % by window start:", dict(zip(WINDOW_STARTS.tolist(), np.round(medians, 1).tolist())), "-> window", start)

    subjects = []
    for subject, n_rare, n_freq, g in per_subject:
        pct = [[[round(percent_significant(*g[(c, r, b)][start], np.random.default_rng(SEED)), 2) for b in BASELINES] for r in REFS] for c in CUTOFFS]
        subjects.append(dict(subject=subject, n_rare=n_rare, n_frequent=n_freq, pct=pct))

    meta = dict(
        dataset="ERP CORE (Kappenman et al., 2021)",
        paradigm="P3 (active visual oddball), rare vs frequent stimuli",
        licence="CC BY-SA 4.0 (License.txt shipped with the ERP CORE data)",
        attribution="ERP CORE by Emily S. Kappenman and Steven J. Luck, doi:10.18115/D5JW4R (Kappenman et al., 2021, NeuroImage 225:117465). Raw P3 recordings, analysed with the measure of Delorme (2023).",
        method=(
            "Raw 1024 Hz recordings, resampled to 256 Hz (MNE, polyphase), channel medians removed; high-pass "
            "(4th-order Butterworth, forward and backward, MNE method='iir') or none; reference P9/P10 or average of "
            "the 30 scalp channels; epochs -0.3 to 0.7 s around every stimulus (+26 ms LCD delay); baseline none or "
            "-0.2 to 0 s. Measure: mean over 2,000 draws (with replacement) of 50 rare and 50 frequent epochs of the "
            "percentage of the 30 scalp channels with p < 0.05 (unpaired t-test) on the potential averaged over the window."
        ),
        cutoffs=CUTOFFS,
        refs=REFS,
        baselines=["none", "-200 to 0 ms"],
        window_s=[start, round(start + 0.1, 3)],
        window_medians_at_0p5hz=dict(zip([float(s) for s in WINDOW_STARTS], [round(m, 2) for m in medians])),
        n_draw=N_DRAW,
        n_boot=N_BOOT,
        seed=SEED,
        layout="subjects[i].pct[cutoff][ref][baseline], percent of 30 scalp channels",
        subjects=subjects,
    )
    out = Path(args.out) / "ii_delorme_erpcore.json"
    out.write_text(json.dumps(meta, allow_nan=False, separators=(",", ":")))
    print("wrote", out)


if __name__ == "__main__":
    main()
