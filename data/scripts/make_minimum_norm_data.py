"""Real-data files for the source/minimum-norm and source/noise-covariance pages, from the ERP CORE.

Uses the authors' own epoched, ICA-corrected N170 files (the same files as make_erpcore_data.py,
cached in ~/mne_data/ERP_CORE/N170/epochs) and the fsaverage template (fetch_fsaverage).

    python data/scripts/make_minimum_norm_data.py

Outputs:
    public/data/erpcore_n170_noisecov.json/.bin
        For each of the 37 participants of public/data/erpcore_n170.json (same order): the
        single-trial noise covariance of the 28 scalp channels, average reference, estimated with
        mne.compute_covariance(epochs, tmax=0, method='empirical') from the pre-stimulus interval
        (-199 to 0 ms) of the non-flagged faces and cars epochs. float32, µV², [subject][28][28].
    public/data/erpcore_n170_baseline.json/.bin
        One participant: the pre-stimulus interval of every non-flagged faces and cars epoch
        (recording order), 28 channels, average reference. int16, [trial][channel][time].
    src/lib/dsp/__tests__/fixtures/noisecov_mne.json
        Empirical, Ledoit-Wolf and cross-validated shrunk covariances of that baseline (first 4
        epochs, and all), for src/lib/dsp/noiseCov.ts: MNE's compute_covariance, and the same
        estimators computed exactly in the rank-27 subspace (see reference_covs).
    src/lib/dsp/__tests__/fixtures/n170_dspm_mne.json
        MNE's minimum-norm estimates of the N170 grand average with the grand-average noise
        covariance (see the page), for the browser demo.

Licence: ERP CORE by Emily S. Kappenman and Steven J. Luck, CC BY-SA 4.0 (see make_erpcore_data.py).
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import make_erpcore_data as mk  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures"
SCALP_MNE = [mk.MNE_NAME.get(c, c) for c in mk.SCALP]
mne.set_log_level("error")


def subject_epochs(s, tree):
    """Non-flagged faces (bin 1) and cars (bin 2) epochs of participant s, 28 scalp channels,
    average reference (applied), plus the condition of each epoch."""
    epochs, flagged, bins, _ = mk.epochs_for("N170", s, tree)
    keep = np.array([(1 in b or 2 in b) for b in bins]) & ~flagged
    cond = np.array([1 if 1 in b else 2 for b in bins])[keep]
    ep = epochs[np.where(keep)[0]].pick(mk.SCALP)
    ep.rename_channels(mk.MNE_NAME)
    ep.set_montage("standard_1005")
    ep.set_eeg_reference("average", projection=True).apply_proj()
    # Baseline as in the published averages (mean of -199.2 to 0 ms inclusive), so that every
    # epoch has exactly zero mean over the interval used for the covariance.
    x = mk.rebaseline(ep.get_data(), ep.times * 1000, mk.PARADIGMS["N170"]["baseline"])
    ep = mne.EpochsArray(x, ep.info, tmin=ep.tmin, baseline=None)
    return ep, cond


def main():
    meta_avg = json.loads((OUT / "erpcore_n170.json").read_text())
    subjects = meta_avg["subjects"]
    tree = mk.osf_tree("N170", mk.PARADIGMS["N170"]["node"])
    avg = np.frombuffer((OUT / "erpcore_n170.bin").read_bytes(), "<i2").astype(float) * meta_avg["scale_uv"]
    avg = avg.reshape(2, len(subjects), 28, meta_avg["n_times"])

    covs, ns, noise_sd, per_subj = [], [], [], {}
    for si, s in enumerate(subjects):
        ep, cond = subject_epochs(s, tree)
        assert ep.ch_names == SCALP_MNE
        # The epoch means equal the published averages (after the same average reference).
        x = ep.get_data() * 1e6
        for ci, c in enumerate((1, 2)):
            pub = avg[ci, si] - avg[ci, si].mean(0)
            err = np.abs(x[cond == c].mean(0) - pub).max()
            assert err < 2e-2, (s, c, err)  # int16 storage of the averages
            assert (cond == c).sum() == meta_avg["n_trials_accepted"][si][ci], s
        cov = mne.compute_covariance(ep, tmax=0.0, method="empirical")
        covs.append(cov.data * 1e12)
        ns.append([int((cond == 1).sum()), int((cond == 2).sum())])
        noise_sd.append(float(np.sqrt(np.trace(cov.data * 1e12) / 28)))
        per_subj[s] = (ep, cond)
        print(f"  subject {s}: {len(ep)} epochs, baseline RMS {noise_sd[-1]:.2f} µV")
    covs = np.array(covs)

    times = per_subj[subjects[0]][0].times
    nb = int((times <= 1e-9).sum())
    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "N170",
        "about": "single-trial noise covariance per participant (pre-stimulus interval)",
        "source": "authors' epoched, ICA-corrected files <subject>_N170_..._epoch_interp_ar.set; "
                  "non-flagged epochs of bins 1 (faces) and 2 (cars)",
        "processing": f"28 scalp channels, re-referenced to their average; mne.compute_covariance(epochs, "
                      f"tmax=0, method='empirical') over the {nb} samples from {times[0] * 1000:.1f} to 0 ms "
                      "of every epoch (MNE 1.13)",
        "subjects": subjects,
        "channels": SCALP_MNE,
        "n_trials": ns,
        "n_baseline_samples": nb,
        "units": "µV²",
        "layout": "float32 little-endian, [subject][channel][channel] (order of 'subjects' and 'channels')",
        "licence": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
        "attribution": "ERP CORE by Emily S. Kappenman and Steven J. Luck (https://doi.org/10.18115/D5JW4R); "
                       "Kappenman et al. (2021), NeuroImage 225, 117465, doi:10.1016/j.neuroimage.2020.117465",
    }
    (OUT / "erpcore_n170_noisecov.bin").write_bytes(covs.astype("<f4").tobytes())
    (OUT / "erpcore_n170_noisecov.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"  erpcore_n170_noisecov.bin {covs.astype('<f4').nbytes / 1e3:.0f} kB")

    # ---- one participant's baseline epochs --------------------------------------------------
    order = np.argsort(noise_sd)
    cand = [subjects[i] for i in order if sum(ns[i]) >= 145]
    pick = cand[len(cand) // 2]
    ep, cond = per_subj[pick]
    base = ep.copy().crop(None, 0.0).get_data() * 1e6  # (n, 28, nb)
    scale = float(np.abs(base).max()) / 32000.0
    ints = np.round(base / scale).astype("<i2")
    (OUT / "erpcore_n170_baseline.bin").write_bytes(ints.tobytes())
    bmeta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "N170",
        "subject": pick,
        "why": "participant with the median baseline noise among those with at least 145 non-flagged faces and cars epochs",
        "about": "pre-stimulus interval of every non-flagged faces and cars epoch, in recording order",
        "source": meta["source"],
        "processing": f"28 scalp channels, re-referenced to their average; cropped to {times[0] * 1000:.1f} to 0 ms "
                      "(the authors' baseline interval, so every epoch has zero mean there)",
        "channels": SCALP_MNE,
        "conditions": ["faces", "cars"],
        "condition": cond.tolist(),
        "n_epochs": int(len(ep)),
        "sfreq": float(ep.info["sfreq"]),
        "tmin": float(times[0]),
        "n_times": nb,
        "units": "µV",
        "layout": "int16 little-endian, [epoch][channel][time]; multiply by scale_uv",
        "scale_uv": scale,
        "licence": meta["licence"],
        "attribution": meta["attribution"],
    }
    (OUT / "erpcore_n170_baseline.json").write_text(json.dumps(bmeta, indent=1) + "\n")
    print(f"  participant {pick}: erpcore_n170_baseline.bin {ints.nbytes / 1e3:.0f} kB")

    # ---- covariance fixtures (from the stored data, as the browser reads it) -------------------
    base_r = ints.astype(float) * scale
    base_r -= base_r.mean(1, keepdims=True)  # exact average reference, as the browser restores it
    info = mne.create_info(SCALP_MNE, ep.info["sfreq"], "eeg")
    info.set_montage("standard_1005")
    fix = {"subject": pick, "channels": SCALP_MNE}
    for key, n_ep in (("first4", 4), ("all", len(base_r))):
        e = mne.EpochsArray(base_r[:n_ep] * 1e-6, info, tmin=times[0], baseline=None)
        e.set_eeg_reference("average", projection=True).apply_proj()
        for method in ("empirical", "ledoit_wolf", "shrunk"):
            c = mne.compute_covariance(e, method=method)
            fix[f"{key}_{method}_mne"] = np.round(c.data * 1e12, 9).tolist()
        for method, (C, alpha) in reference_covs(base_r[:n_ep]).items():
            fix[f"{key}_{method}"] = np.round(C, 9).tolist()
            if alpha is not None:
                fix[f"{key}_{method}_shrinkage"] = alpha
        fix[f"{key}_n_epochs"] = n_ep
        d = {m: float(np.abs(np.array(fix[f"{key}_{m}"]) - np.array(fix[f"{key}_{m}_mne"])).max()
                      / np.abs(np.array(fix[f"{key}_{m}"])).max()) for m in ("empirical", "ledoit_wolf", "shrunk")}
        print(f"  {key}: reference vs MNE 1.13 (max rel. difference) {d}")
    FIX.mkdir(parents=True, exist_ok=True)
    (FIX / "noisecov_mne.json").write_text(json.dumps(fix) + "\n")
    print(f"  fixture noisecov_mne.json {(FIX / 'noisecov_mne.json').stat().st_size / 1e3:.0f} kB "
          f"(shrinkage: {[(k, round(v, 4)) for k, v in fix.items() if k.endswith('shrinkage')]})")

    dspm_fixture(subjects, avg, covs, ns, meta_avg)


def reference_covs(x):
    """MNE's estimators computed exactly in the rank-(p-1) subspace with scikit-learn.

    MNE 1.13's compute_covariance, for EEG-only average-referenced data, maps channel picks onto the
    reduced subspace with np.searchsorted, which duplicates the first subspace dimension when it fits
    the Ledoit-Wolf / cross-validated shrinkage (picks [0, 0, 1, ..., p-2]). The empirical estimate is
    unaffected; the shrinkage differs slightly. The browser implements the estimators without that
    duplication, so the test fixtures are computed here directly.
    """
    from sklearn.covariance import LedoitWolf, ShrunkCovariance
    from sklearn.model_selection import GridSearchCV

    X = np.hstack(x).T  # samples x channels, epoch by epoch (as MNE stacks them)
    n, p = X.shape
    w, v = np.linalg.eigh(np.eye(p) - 1.0 / p)
    B = v[:, w > 0.5]  # orthonormal basis of the zero-sum subspace
    Y = X @ B
    S = Y.T @ Y / n
    out = {"empirical": (S, None)}
    a = LedoitWolf(assume_centered=True).fit(Y).shrinkage_
    out["ledoit_wolf"] = ((1 - a) * S + a * np.trace(S) / (p - 1) * np.eye(p - 1), float(a))
    gs = GridSearchCV(ShrunkCovariance(assume_centered=True), [{"shrinkage": np.logspace(-4, 0, 30)}], cv=3).fit(Y)
    a = gs.best_estimator_.shrinkage
    out["shrunk"] = ((1 - a) * S + a * np.trace(S) / (p - 1) * np.eye(p - 1), float(a))
    return {k: (B @ C @ B.T * n / (n - 1), al) for k, (C, al) in out.items()}


def ga_noise_cov(covs, ns, contrast):
    """Noise covariance of the grand average of per-participant averages (see the page)."""
    S = len(covs)
    w = [(1 / a if contrast in ("faces", "diff") else 0) + (1 / b if contrast in ("cars", "diff") else 0)
         for a, b in ns]
    return sum(c * wi for c, wi in zip(covs, w)) / S**2


def dspm_fixture(subjects, avg, covs, ns, meta_avg):
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    info = mne.create_info(SCALP_MNE, meta_avg["sfreq"], "eeg")
    info.set_montage("colin27_1005")
    src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src,
                                    bem=fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
                                    eeg=True, meg=False, mindist=0.0)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
    times = meta_avg["tmin"] + np.arange(meta_avg["n_times"]) / meta_avg["sfreq"]
    ga = {c: avg[i].mean(0) for i, c in enumerate(("faces", "cars"))}
    ga["diff"] = ga["faces"] - ga["cars"]
    out = {"times_ms": [], "lambda2": 1 / 9}
    inv_info = mne.io.RawArray(np.zeros((28, 1)), info).set_eeg_reference(projection=True).info
    sel_t = [int(np.argmin(np.abs(times - t))) for t in (0.129, 0.168)]
    out["times_ms"] = [round(times[i] * 1000, 3) for i in sel_t]
    for contrast in ("faces", "diff"):
        C = ga_noise_cov(covs, ns, contrast)
        cov = mne.Covariance(C * 1e-12, SCALP_MNE, [], [], 1)
        ev = mne.EvokedArray((ga[contrast] - ga[contrast].mean(0)) * 1e-6, inv_info, tmin=times[0], nave=1)
        inv = mne.minimum_norm.make_inverse_operator(
            ev.info, fwd, cov, loose=0.0, fixed=True, rank={"eeg": 27},
            depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
        for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
            stc = mne.minimum_norm.apply_inverse(ev, inv, 1 / 9, method)
            d = stc.data[:, sel_t]
            for k, ti in enumerate(sel_t):
                v = d[:, k]
                j = int(np.argmax(np.abs(v)))
                out[f"{contrast}_{method}_{k}"] = {"peak_vertex": j, "peak_value": float(v[j]),
                                                    "max_abs": float(np.abs(v).max()),
                                                    "sample": [float(v[i]) for i in range(0, 5124, 97)]}
                print(f"  {contrast} {method} t={times[ti] * 1000:.1f} ms: peak {j} "
                      f"({hemi_label(src, j)}) {v[j]:.3g}")
    out["noise_cov_diff_trace"] = float(np.trace(ga_noise_cov(covs, ns, "diff")))
    (FIX / "n170_dspm_mne.json").write_text(json.dumps(out) + "\n")


def hemi_label(src, j):
    return ("lh" if j < 2562 else "rh") + f" vertex {src[0 if j < 2562 else 1]['vertno'][j % 2562]}"


if __name__ == "__main__":
    main()
