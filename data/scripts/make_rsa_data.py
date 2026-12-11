"""Real-data files for the RSA page, from the ERP CORE N170 task.

The ERP CORE N170 task (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465) shows 40
faces, 40 cars, 40 scrambled faces and 40 scrambled cars, each twice, in random order
(event codes 1-40, 41-80, 101-140 and 141-180; ERPLAB bins 1-4). This script uses the authors'
epoched, ICA-corrected files (the same ones as make_erpcore_data.py), keeps the epochs the authors
did not flag for artifacts, and for each of the 37 included participants:

  1. re-applies the authors' baseline (-200 to 0 ms) on the 256 Hz epochs, low-passes them at
     40 Hz (MNE's default zero-phase FIR) and keeps every second sample counted from 0 ms (128 Hz),
     cropped to -101.6 to 398.4 ms (65 samples);
  2. splits the trials into two folds by presentation (first vs second showing of each image) and
     averages each category within each fold: the patterns that the browser turns into
     cross-validated distances;
  3. estimates the noise covariance from the residuals (each trial minus its category-and-fold
     average, all 65 samples pooled) with Ledoit-Wolf shrinkage, for noise normalization;
  4. computes, offline, the 160 x 160 image-level RDM at every time point with the cross-validated
     Mahalanobis distance (crossnobis: whitened patterns of the first presentation against the
     second), and summarizes it (exemplar and category distances, model correlations) because the
     full time-resolved RDMs would be far too large to ship.

Run from the repository root (needs the ERP CORE N170 epoch files, downloaded and cached by
make_erpcore_data.py in ~/mne_data/ERP_CORE, and scikit-learn):

    python data/scripts/make_rsa_data.py --out public/data

Outputs:
    public/data/rsa_n170.json/.bin   fold averages, int16, layout
        [subject][fold][category][channel][time], then the noise covariances (float32,
        [subject][channel][channel]) at byte offset meta["cov_offset"]
    public/data/rsa_n170_images.json/.bin   image-level summaries (float32 blocks, offsets in JSON)

Licence: derived from ERP CORE, CC BY-SA 4.0, credited as "ERP CORE by Emily S. Kappenman and
Steven J. Luck".
"""

import argparse
import json
import re
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.stats import kendalltau, rankdata
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import PARADIGMS, SCALP, epochs_for, osf_tree  # noqa: E402

CATS = ["faces", "cars", "scrambled faces", "scrambled cars"]
CODE_RANGES = [(1, 40), (41, 80), (101, 140), (141, 180)]
TMIN_MS, TMAX_MS = -101.6, 398.5
WINDOWS = [(-100, 0), (80, 120), (140, 200), (250, 400)]


def category_of(code):
    for ci, (a, b) in enumerate(CODE_RANGES):
        if a <= code <= b:
            return ci
    return -1


def prepare(epochs, flagged):
    """Baseline, 40 Hz low-pass, decimate to 128 Hz and crop, as in the code panel."""
    ep = epochs.copy().pick(SCALP)
    ep = ep[~flagged]
    ep.apply_baseline((-0.2, 0.0), verbose="error")
    ep.filter(None, 40.0, verbose="error")
    ep.decimate(2, offset=0, verbose="error")  # offset counts from the t = 0 sample
    ep.crop(TMIN_MS / 1000, TMAX_MS / 1000)
    return ep


def image_codes(epochs):
    inv = {v: k for k, v in epochs.event_id.items()}
    return np.array([int(re.search(r"\((\d+)\)", inv[e]).group(1)) for e in epochs.events[:, 2]])


def whitener(cov):
    w, v = np.linalg.eigh(cov)
    return v @ np.diag(1 / np.sqrt(w)) @ v.T


def crossnobis_rdm(a1, a2):
    """a1, a2: conditions x channels (whitened), two independent folds. Cross-validated squared
    Euclidean distance per channel, averaged over both fold orders (it is symmetric anyway)."""
    d1 = a1[:, None, :] - a1[None, :, :]
    d2 = a2[:, None, :] - a2[None, :, :]
    return (d1 * d2).sum(-1) / a1.shape[1]


def kendall_tau_a(x, y):
    """Kendall's tau-a for a binary model y (0/1): (concordant - discordant pairs) / (n(n-1)/2).
    Pairs tied in y count as neither; for pairs that differ in y, sum sign(x_i - x_j) over
    y_i = 1, y_j = 0 equals 2U - n1*n0 (Mann-Whitney U with midranks, ties counting 0)."""
    n = len(x)
    one = y == 1
    n1, n0 = one.sum(), (~one).sum()
    r = rankdata(x)
    u = r[one].sum() - n1 * (n1 + 1) / 2
    return (2 * u - n1 * n0) / (n * (n - 1) / 2)


def tau_a_general(x, y):
    """Kendall's tau-a for any x, y, from scipy's tau-b and the tie counts."""
    n = len(x)
    n0 = n * (n - 1) / 2
    ties = lambda v: sum(t * (t - 1) / 2 for t in np.unique(v, return_counts=True)[1])
    tb = kendalltau(x, y, variant="b").statistic
    return tb * np.sqrt((n0 - ties(x)) * (n0 - ties(y))) / n0


def pooled_ranks(vs):
    """rsatoolbox pool_rdm for tau-a: rank each RDM (NaNs kept), average over participants."""
    r = np.full_like(vs, np.nan)
    for i, v in enumerate(vs):
        ok = ~np.isnan(v)
        r[i, ok] = rankdata(v[ok])
    return np.nanmean(r, 0)


def ceiling_tau_a(vs):
    """Noise ceiling (lower, upper) as rsatoolbox's boot_noise_ceiling with method='tau-a',
    each comparison on the image pairs present in that participant's RDM."""
    allp = pooled_ranks(vs)
    lo, up = [], []
    for i, v in enumerate(vs):
        others = pooled_ranks(np.delete(vs, i, 0))
        ok = ~np.isnan(v) & ~np.isnan(others)
        lo.append(tau_a_general(others[ok], v[ok]))
        ok = ~np.isnan(v)
        up.append(tau_a_general(allp[ok], v[ok]))
    return float(np.mean(lo)), float(np.mean(up))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    args = ap.parse_args()
    out = Path(args.out)
    p = PARADIGMS["N170"]
    tree = osf_tree("N170", p["node"])
    meta_n170 = json.loads((out / "erpcore_n170.json").read_text())
    subjects = meta_n170["subjects"]

    folds_all, covs, counts = [], [], []
    img_rdm_sum, img_rdm_n = None, None
    exemplar, category, model_r, n_images = [], [], [], []
    iu = None
    all_vecs = []  # participant x time x pairs, for the noise ceiling
    cat_of_img = np.repeat(np.arange(4), 40)
    models = {}
    for s in subjects:
        epochs, flagged, bins, rts = epochs_for("N170", s, tree)
        codes_all = image_codes(epochs)
        ep = prepare(epochs, flagged)
        codes = codes_all[~flagged]
        x = ep.get_data() * 1e6  # trials x channels x times, µV
        times = ep.times
        cats = np.array([category_of(c) for c in codes])
        assert (cats >= 0).all()
        # presentation number of each image (1st or 2nd showing), in recording order (all epochs,
        # so that a flagged first showing still makes the next one the second)
        seen, pres_all = {}, []
        for c in codes_all:
            seen[c] = seen.get(c, 0) + 1
            pres_all.append(seen[c])
        pres = np.array(pres_all)[~flagged]
        assert pres.max() <= 2, (s, pres.max())
        fold_avg = np.zeros((2, 4, x.shape[1], x.shape[2]))
        resid = []
        cnt = np.zeros((2, 4), int)
        for f in range(2):
            for c in range(4):
                sel = (pres == f + 1) & (cats == c)
                cnt[f, c] = sel.sum()
                fold_avg[f, c] = x[sel].mean(0)
                resid.append(x[sel] - fold_avg[f, c])
        resid = np.concatenate(resid, 0)  # trials x channels x times
        samples = resid.transpose(0, 2, 1).reshape(-1, resid.shape[1])
        cov = LedoitWolf(assume_centered=True).fit(samples).covariance_
        folds_all.append(fold_avg)
        covs.append(cov)
        counts.append(cnt.tolist())

        # Image level: crossnobis between 1st and 2nd showing, images with both showings kept
        W = whitener(cov)
        both = [c for c in range(1, 181) if c in seen and
                ((codes == c) & (pres == 1)).sum() == 1 and ((codes == c) & (pres == 2)).sum() == 1]
        img_list = [c for lo, hi in CODE_RANGES for c in range(lo, hi + 1)]
        idx = {c: i for i, c in enumerate(img_list)}
        keep = np.zeros(160, bool)
        A1 = np.full((160, x.shape[1], x.shape[2]), np.nan)
        A2 = np.full_like(A1, np.nan)
        for c in both:
            i = idx[c]
            keep[i] = True
            A1[i] = x[(codes == c) & (pres == 1)][0]
            A2[i] = x[(codes == c) & (pres == 2)][0]
        n_images.append(int(keep.sum()))
        K = np.where(keep)[0]
        rdm_t = np.full((len(times), 160, 160), np.nan)
        for ti in range(len(times)):
            a1 = A1[K, :, ti] @ W.T
            a2 = A2[K, :, ti] @ W.T
            d = crossnobis_rdm(a1, a2)
            d = (d + d.T) / 2
            sub = np.full((160, 160), np.nan)
            sub[np.ix_(K, K)] = d
            rdm_t[ti] = sub
        if img_rdm_sum is None:
            img_rdm_sum = np.zeros((len(WINDOWS), 160, 160))
            img_rdm_n = np.zeros((len(WINDOWS), 160, 160))
            iu = np.triu_indices(160, 1)
            same = cat_of_img[:, None] == cat_of_img[None, :]
            face_like = np.isin(cat_of_img, [0, 2])
            intact = np.isin(cat_of_img, [0, 1])
            models = {
                "face vs rest": ((cat_of_img[:, None] == 0) != (cat_of_img[None, :] == 0)).astype(float),
                "intact vs scrambled": (intact[:, None] != intact[None, :]).astype(float),
                "face-like vs car-like": (face_like[:, None] != face_like[None, :]).astype(float),
                "category (4)": (~same).astype(float),
            }
        for wi, (w0, w1) in enumerate(WINDOWS):
            sel = (times * 1000 >= w0 - 1e-6) & (times * 1000 <= w1 + 1e-6)
            m = np.nanmean(rdm_t[sel], 0)
            ok = ~np.isnan(m)
            img_rdm_sum[wi][ok] += m[ok]
            img_rdm_n[wi][ok] += 1
        same = cat_of_img[:, None] == cat_of_img[None, :]
        offdiag = ~np.eye(160, dtype=bool)
        ex_t, cat_t, mr_t = [], [], []
        for ti in range(len(times)):
            d = rdm_t[ti]
            within = np.nanmean(d[same & offdiag])
            between = np.nanmean(d[~same])
            ex_t.append(within)
            cat_t.append(between - within)
            v = d[iu]
            ok = ~np.isnan(v)
            mr_t.append([kendall_tau_a(v[ok], models[k][iu][ok]) for k in models])
        all_vecs.append(np.stack([rdm_t[ti][iu] for ti in range(len(times))]).astype(np.float32))
        exemplar.append(ex_t)
        category.append(cat_t)
        model_r.append(mr_t)
        print(f"subject {s}: {cnt.sum()} trials, {keep.sum()} images with both showings", flush=True)

    folds_all = np.array(folds_all)  # S x 2 x 4 x C x T
    scale = float(np.abs(folds_all).max()) / 32000.0
    ints = np.round(folds_all / scale).astype("<i2")
    covs = np.array(covs, dtype="<f4")
    blob = ints.tobytes()
    pad = (-len(blob)) % 4
    cov_offset = len(blob) + pad
    (out / "rsa_n170.bin").write_bytes(blob + b"\0" * pad + covs.tobytes())
    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "N170",
        "licence": meta_n170["licence"],
        "attribution": meta_n170["attribution"],
        "source": "authors' epoched, ICA-corrected files (as make_erpcore_data.py), epochs flagged for artifacts removed",
        "processing": ("baseline -200..0 ms on the 256 Hz epochs; 40 Hz low-pass (MNE default zero-phase FIR); "
                       "decimated by 2 from the 0 ms sample (128 Hz); cropped to -101.6..398.4 ms"),
        "folds": "fold 1 = first showing of each image, fold 2 = second showing",
        "noise_cov": "Ledoit-Wolf shrinkage of the residuals (trial minus its category-and-fold average), all 65 samples pooled, µV²",
        "layout": "int16 [subject][fold][category][channel][time] x scale_uv; then float32 covariances [subject][channel][channel] at cov_offset",
        "subjects": subjects,
        "categories": CATS,
        "channels": SCALP,
        "sfreq": 128.0,
        "tmin": float(times[0]),
        "n_times": int(len(times)),
        "scale_uv": scale,
        "cov_offset": cov_offset,
        "trial_counts": counts,
    }
    (out / "rsa_n170.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"rsa_n170.bin {(cov_offset + covs.nbytes) / 1e6:.2f} MB")

    # Image-level summaries
    group = np.where(img_rdm_n > 0, img_rdm_sum / np.maximum(img_rdm_n, 1), np.nan)
    blocks, offset, parts = {}, 0, []

    def add(name, arr, shape):
        nonlocal offset
        a = np.asarray(arr, dtype="<f4")
        blocks[name] = {"offset": offset, "shape": list(shape)}
        parts.append(a.tobytes())
        offset += a.nbytes

    add("group_rdm_windows", np.stack([g[iu] for g in group]), (len(WINDOWS), len(iu[0])))
    add("exemplar", exemplar, (len(subjects), len(times)))
    add("category", category, (len(subjects), len(times)))
    add("model_tau_a", model_r, (len(subjects), len(times), len(models)))
    all_vecs = np.array(all_vecs, dtype=np.float64)  # S x T x P
    ceil = [ceiling_tau_a(all_vecs[:, ti]) for ti in range(len(times))]
    add("ceiling_tau_a", ceil, (len(times), 2))
    (out / "rsa_n170_images.bin").write_bytes(b"".join(parts))
    meta_img = {
        "dataset": meta["dataset"], "licence": meta["licence"], "attribution": meta["attribution"],
        "description": ("crossnobis distance (whitened with each participant's noise covariance, first vs second "
                        "showing, divided by the number of channels) between the 160 images, at every time point; "
                        "images order: 40 faces, 40 cars, 40 scrambled faces, 40 scrambled cars (codes 1-40, "
                        "41-80, 101-140, 141-180); only images with both showings artifact-free enter"),
        "windows_ms": WINDOWS,
        "group_rdm": "upper triangle (numpy triu_indices(160, 1) order) of the participant-average RDM, averaged over each window",
        "exemplar": "per participant and time point: mean distance between different images of the same category",
        "category": "per participant and time point: mean distance between categories minus mean within",
        "models": list(models.keys()),
        "model_tau_a": "per participant and time point: Kendall tau-a between the participant's RDM and each model RDM",
        "ceiling_tau_a": "per time point: lower and upper noise ceiling for tau-a (rsatoolbox boot_noise_ceiling rule: ranks pooled over participants, leave-one-out for the lower bound)",
        "n_images": n_images,
        "subjects": subjects,
        "tmin": float(times[0]), "sfreq": 128.0, "n_times": int(len(times)),
        "blocks": blocks,
    }
    (out / "rsa_n170_images.json").write_text(json.dumps(meta_img, indent=1) + "\n")
    print(f"rsa_n170_images.bin {offset / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
