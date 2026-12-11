"""Real data for the decoding and temporal-generalization pages (ERP CORE N170 and P3).

Run from the repository root with MNE-Python and scikit-learn installed (uses the ERP CORE epoch files
cached by data/scripts/make_erpcore_data.py in ~/mne_data/ERP_CORE, downloading any that are missing):
    python data/scripts/make_decoding_data.py

Processing, the same for every participant and in the pages' code panels:
  the authors' epoched, ICA-corrected, average-referenced files (28 scalp channels), epochs they flagged
  for artifacts dropped, baseline -200..0 ms (MNE apply_baseline), resampled 256 -> 50 Hz (MNE,
  polyphase), cropped (N170 -100..600 ms, P3 -100..800 ms).
Decoding: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
  5-fold stratified cross-validation with the browser's seeded fold shuffle (seed = participant number),
  ROC AUC, as mne.decoding.SlidingEstimator / GeneralizingEstimator + cross_val_multiscore.

Writes
  public/data/mv_n170_live.{json,bin}: all non-flagged faces and cars trials of 2 participants (the best
      and the median decoder; int16), so the browser can decode them itself;
  public/data/mv_group.{json,bin}: for every included participant of N170 (faces vs cars) and P3 (rare vs
      frequent): the sliding AUC time course and the temporal-generalization matrix (uint16), and for
      N170 the group means of the decoders' unit-norm weights and activation patterns at each time.
ERP CORE is CC BY-SA 4.0 (Kappenman et al., 2021); these derived files are too.
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import make_erpcore_data as mk  # noqa: E402

OUT = Path("public/data")
SFREQ = 50.0
CROP = {"N170": (-0.1, 0.6), "P3": (-0.1, 0.8)}
BINS = {"N170": (1, 2), "P3": (1, 2)}  # (class 1, class 0): faces vs cars, rare vs frequent
LABELS = {"N170": ["cars", "faces"], "P3": ["frequent", "rare"]}  # class 0, class 1
N_LIVE = 2


def mulberry32(seed):
    """The browser's PRNG (src/lib/dsp/random.ts)."""
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def stratified_folds(y, k=5, seed=0):
    """src/lib/dsp/decoding.ts stratifiedKFold(y, k, {shuffle: true, seed}): sklearn's allocation, each
    class's fold labels shuffled (Fisher-Yates from the end) with mulberry32(seed), class 0 first."""
    y = np.asarray(y).astype(int)
    ys = np.sort(y)
    alloc = [np.bincount(ys[i::k], minlength=2) for i in range(k)]
    rand = mulberry32(seed)
    test_fold = np.empty(len(y), int)
    for c in (0, 1):
        labels = [f for f in range(k) for _ in range(alloc[f][c])]
        for i in range(len(labels) - 1, 0, -1):
            j = int(rand() * (i + 1))
            labels[i], labels[j] = labels[j], labels[i]
        test_fold[y == c] = labels
    return [(np.flatnonzero(test_fold != f), np.flatnonzero(test_fold == f)) for f in range(k)]


def load(paradigm, subject, tree):
    epochs, flagged, bins, _ = mk.epochs_for(paradigm, subject, tree)
    epochs.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})
    b1, b0 = BINS[paradigm]
    in1 = np.array([b1 in b for b in bins])
    in0 = np.array([b0 in b for b in bins])
    keep = (in1 | in0) & ~flagged
    ep = epochs[np.flatnonzero(keep)].pick([mk.MNE_NAME.get(c, c) for c in mk.SCALP])
    ep.apply_baseline((-0.2, 0.0), verbose="error")
    ep.resample(SFREQ, method="polyphase", verbose="error")
    ep.crop(*CROP[paradigm], verbose="error")
    y = in1[keep].astype(int)
    return ep, y


def clf():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def quantize(X):
    """int16 with one scale per participant, as stored; decoding runs on the stored values so the
    browser reproduces the group numbers exactly."""
    scale = float(np.abs(X).max() / 32767)
    q = np.round(X / scale).astype("<i2")
    return q, scale


def auc16(a):
    return np.round(np.asarray(a) * 65535).astype("<u2").ravel().tobytes()


def decode(X, y, seed):
    folds = stratified_folds(y, 5, seed)
    sl = mne.decoding.SlidingEstimator(clf(), scoring="roc_auc", verbose="error")
    sliding = mne.decoding.cross_val_multiscore(sl, X, y, cv=folds, verbose="error").mean(0)
    ge = mne.decoding.GeneralizingEstimator(clf(), scoring="roc_auc", verbose="error")
    gen = mne.decoding.cross_val_multiscore(ge, X, y, cv=folds, verbose="error").mean(0)
    # Weights (normalized) and Haufe patterns of a decoder fitted on all trials at each time
    W, A = [], []
    for t in range(X.shape[2]):
        Xt = X[:, :, t]
        m = clf().fit(Xt, y)
        w = m[-1].coef_.ravel() / m[0].scale_
        C = np.cov(Xt.T, bias=True)
        a = C @ w / (w @ C @ w)
        W.append(w / np.linalg.norm(w))
        A.append(a)
    return X, sliding, gen, np.array(W), np.array(A)


def main():
    meta_common = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "licence": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
        "attribution": "ERP CORE by Emily S. Kappenman and Steven J. Luck (https://doi.org/10.18115/D5JW4R); "
                       "Kappenman et al. (2021), NeuroImage 225, 117465, doi:10.1016/j.neuroimage.2020.117465",
        "channels": [mk.MNE_NAME.get(c, c) for c in mk.SCALP],
        "processing": "authors' epoched, ICA-corrected, average-referenced files; flagged epochs dropped; "
                      "baseline -200..0 ms (MNE apply_baseline); resampled 256 -> 50 Hz (MNE, polyphase); "
                      "cropped",
        "decoder": "make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')); "
                   "5-fold stratified CV, folds shuffled with the browser's mulberry32(seed = participant); ROC AUC",
    }
    group = {**meta_common, "sfreq": SFREQ, "paradigms": {}}
    blobs = []
    live = {}
    for paradigm, node in (("N170", "pfde9"), ("P3", "etdkz")):
        tree = mk.osf_tree(paradigm, node)
        avg_meta = json.loads((OUT / f"erpcore_{paradigm.lower()}.json").read_text())
        subjects = avg_meta["subjects"]
        rows = []
        for s in subjects:
            ep, y = load(paradigm, s, tree)
            q, scale = quantize(ep.get_data(copy=True) * 1e6)  # µV
            X, sliding, gen, W, A = decode(q.astype(float) * scale, y, seed=s)
            rows.append(dict(subject=s, n=[int((y == 0).sum()), int((y == 1).sum())], sliding=sliding, gen=gen,
                             W=W, A=A, q=q, scale=scale, y=y, times=ep.times))
            print(paradigm, s, len(y), f"peak AUC {sliding.max():.3f} at {ep.times[sliding.argmax()]*1000:.0f} ms",
                  flush=True)
        times = rows[0]["times"]
        T = len(times)
        entry = {"labels": LABELS[paradigm], "tmin": float(times[0]), "n_times": T,
                 "times_ms": np.round(times * 1000, 3).tolist(),
                 "subjects": [r["subject"] for r in rows], "n_trials": [r["n"] for r in rows],
                 "offset_sliding": sum(len(b) for b in blobs)}
        # AUC stored as uint16: round(AUC * 65535), resolution 1.5e-5
        blobs.append(auc16([r["sliding"] for r in rows]))
        entry["offset_gen"] = sum(len(b) for b in blobs)
        blobs.append(auc16([r["gen"] for r in rows]))
        if paradigm == "N170":
            # Group means only (float32): unit-norm weights and Haufe patterns, [time][channel]
            entry["offset_weights"] = sum(len(b) for b in blobs)
            blobs.append(np.mean([r["W"] for r in rows], 0).astype("<f4").ravel().tobytes())
            entry["offset_patterns"] = sum(len(b) for b in blobs)
            blobs.append(np.mean([r["A"] for r in rows], 0).astype("<f4").ravel().tobytes())
            # Live participants: the best decoder and the median one (mean AUC 100-300 ms)
            win = (times >= 0.1) & (times <= 0.3)
            score = np.array([r["sliding"][win].mean() for r in rows])
            order = np.argsort(score)
            picks = [int(order[-1]), int(order[len(rows) // 2])][:N_LIVE]
            live = {"rows": [rows[i] for i in picks], "times": times}
        group["paradigms"][paradigm] = entry
    (OUT / "mv_group.bin").write_bytes(b"".join(blobs))
    group["layout"] = ("little-endian blocks at byte offsets: offset_sliding uint16 [subject][time] and "
                       "offset_gen uint16 [subject][train time][test time], AUC = value / 65535; N170 also "
                       "offset_weights and offset_patterns, float32 [time][channel], group means of the "
                       "unit-norm weights and of the patterns A = cov(X) w / (wᵀ cov(X) w) in µV")
    (OUT / "mv_group.json").write_text(json.dumps(group, indent=1))

    # Live file: int16 per participant with its own scale
    lrows = live["rows"]
    parts, subj = [], []
    for r in lrows:
        q, scale = r["q"], r["scale"]
        subj.append({"subject": r["subject"], "n_trials": int(len(r["y"])), "y": r["y"].tolist(),
                     "scale_uv": scale, "offset": sum(len(p) for p in parts)})
        parts.append(q.ravel().tobytes())
    (OUT / "mv_n170_live.bin").write_bytes(b"".join(parts))
    live_meta = {**meta_common, "paradigm": "N170", "labels": LABELS["N170"], "sfreq": SFREQ,
                 "tmin": float(live["times"][0]), "n_times": len(live["times"]),
                 "times_ms": np.round(live["times"] * 1000, 3).tolist(),
                 "layout": "int16 little-endian per participant at byte 'offset': trials × channels × times; "
                           "multiply by scale_uv; y: 1 = faces, 0 = cars",
                 "subjects": subj}
    (OUT / "mv_n170_live.json").write_text(json.dumps(live_meta, indent=1))
    for f in ("mv_group.bin", "mv_group.json", "mv_n170_live.bin", "mv_n170_live.json"):
        print(f, (OUT / f).stat().st_size)


if __name__ == "__main__":
    main()
