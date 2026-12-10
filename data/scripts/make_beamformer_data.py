"""Real-data file for the beamformer page: cross-spectral matrices of the EEGBCI recordings.

For the first 10 participants of the PhysioNet EEG Motor Movement/Imagery dataset, computes the
real part of the cross-spectral density (CSD) of all 64 electrodes in two bands (alpha/mu 8 to
<13 Hz and beta 13 to 30 Hz, the COBIDAS MEEG band edges) for three kinds of 3-s windows:

- rest:  0.5 to 3.5 s after each T0 (rest) cue,
- left:  0.5 to 3.5 s after each T1 cue (left fist),
- right: 0.5 to 3.5 s after each T2 cue (right fist),

separately for the motor-execution runs (3, 7, 11: open and close the fist) and the motor-imagery
runs (4, 8, 12: imagine it). The browser computes DICS filters from these matrices
(src/lib/dsp/beamformer.ts), so only 2080 numbers per matrix are shipped (upper triangle).
With the default real-valued filters (MNE's real_filter=True), the imaginary part of the CSD
does not contribute to the power and is not needed.

Run from the repository root (downloads ~150 MB from physionet.org the first time):

    python data/scripts/make_beamformer_data.py --out public/data

Outputs:
    public/data/bf_eegbci_csd.{json,bin}   int16, one scale factor per matrix (in the JSON)
    src/lib/dsp/__tests__/fixtures/beamformer_mne.json   DICS / MxNE / Gamma-MAP fixtures

Dataset: Schalk et al. (2004), doi:10.1109/TBME.2004.827072; Goldberger et al. (2000),
doi:10.1161/01.CIR.101.23.e215; Open Data Commons Attribution License v1.0.
"""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures"
SUBJECTS = list(range(1, 11))
TASKS = {"execution": [3, 7, 11], "imagery": [4, 8, 12]}
WINDOWS = {"rest": "T0", "left": "T1", "right": "T2"}
BANDS = {"alpha": (8.0, 13.0), "beta": (13.0, 30.0)}  # lower edge included, upper excluded
TMIN, TMAX = 0.5, 3.5


def montage64():
    meta = json.loads((ROOT / "public" / "data" / "src_mesh.json").read_text())
    return meta["montages"]["64"]


def load_lf_fixed():
    meta = json.loads((ROOT / "public" / "data" / "src_lf_fixed.json").read_text())
    b = meta["blocks"]["G"]
    G = np.fromfile(ROOT / "public" / "data" / "src_lf_fixed.bin", dtype="<f4",
                    count=int(np.prod(b["shape"])), offset=b["offset"]).reshape(b["shape"])
    return meta["channels"], G.astype(np.float64)


def load_task(subject, runs, chans):
    files = eegbci.load_data(subject, runs, update_path=False, verbose="error")
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)
    raw.set_montage("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages()
                    else "standard_1005")
    raw.pick(chans)
    raw.set_eeg_reference("average", projection=False, verbose="error")
    raw.filter(1.0, 40.0, verbose="error")
    return raw


def band_csd(epochs, fmin, fmax):
    """Real part of the multitaper CSD averaged over the frequency bins of [fmin, fmax)."""
    csd = mne.time_frequency.csd_multitaper(epochs, fmin=fmin, fmax=fmax - 1e-6, tmin=TMIN,
                                            tmax=TMAX - 1.0 / epochs.info["sfreq"],
                                            bandwidth=2.0, verbose="error")
    return csd.mean().get_data().real, csd


def main(out):
    chans = montage64()
    mats, scales, ntr = [], [], {}
    order = []
    for s in SUBJECTS:
        for task, runs in TASKS.items():
            raw = load_task(s, runs, chans)
            events, ev_id = mne.events_from_annotations(raw, verbose="error")
            for win, code in WINDOWS.items():
                ep = mne.Epochs(raw, events, event_id={code: ev_id[code]}, tmin=0.0, tmax=TMAX,
                                baseline=None, preload=True, verbose="error")
                ntr[f"{s}/{task}/{win}"] = len(ep)
                for band, (f0, f1) in BANDS.items():
                    C, _ = band_csd(ep, f0, f1)
                    C = C * 1e12  # V² -> µV²
                    iu = np.triu_indices(len(chans))
                    v = C[iu]
                    sc = np.abs(v).max() / 32767.0
                    mats.append(np.round(v / sc).astype("<i2"))
                    scales.append(float(sc))
                    order.append([s, task, win, band])
            print(f"subject {s}: done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate(mats).tofile(out / "bf_eegbci_csd.bin")
    meta = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb 1.0.0)",
        "about": "Real part of the cross-spectral density (µV²) of 64 electrodes, average reference, "
                 "1-40 Hz band-pass, multitaper (2 Hz bandwidth) over 3-s windows (0.5-3.5 s after the cue), "
                 "averaged over the frequency bins of each band (see data/scripts/make_beamformer_data.py)",
        "channels": chans,
        "subjects": SUBJECTS,
        "tasks": list(TASKS),
        "runs": TASKS,
        "windows": list(WINDOWS),
        "window_codes": WINDOWS,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "n_trials": ntr,
        "layout": "int16 little-endian, upper triangle (row-major, numpy triu_indices) of each matrix, "
                  "matrices in the order [subject][task][window][band]; multiply by scales[i]",
        "scales": scales,
        "licence": "Open Data Commons Attribution License v1.0",
        "attribution": "Schalk et al. (2004), doi:10.1109/TBME.2004.827072; Goldberger et al. (2000), "
                       "doi:10.1161/01.CIR.101.23.e215",
    }
    (out / "bf_eegbci_csd.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {(out / 'bf_eegbci_csd.bin').stat().st_size / 1e3:.0f} kB")


def load_csd_file(out):
    """The matrices as the browser reads them (dequantised), keyed by (subject, task, window, band)."""
    meta = json.loads((out / "bf_eegbci_csd.json").read_text())
    raw = np.fromfile(out / "bf_eegbci_csd.bin", dtype="<i2")
    n = len(meta["channels"])
    m = n * (n + 1) // 2
    iu = np.triu_indices(n)
    keys = [(s, t, w, b) for s in meta["subjects"] for t in meta["tasks"] for w in meta["windows"]
            for b in meta["bands"]]
    mats = {}
    for i, k in enumerate(keys):
        C = np.zeros((n, n))
        C[iu] = raw[i * m:(i + 1) * m] * meta["scales"][i]
        mats[k] = C + C.T - np.diag(np.diag(C))
    return meta, mats


def ico3_forward(chans, G):
    """An MNE forward (fixed orientation, ico-3 sources of fsaverage) holding the browser's numbers:
    the shared leadfield (float32, µV per nA·m) at the ico-3 sources, average-referenced."""
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    src = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=fs_dir.parent,
                                 add_dist=False, verbose=False)
    info = mne.create_info(chans, 1000.0, "eeg")
    info.set_montage("colin27_1005")
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src,
                                    bem=fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
                                    eeg=True, meg=False, mindist=0.0, verbose=False)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True,
                                       verbose=False)
    assert fwd["nsource"] == G.shape[1]
    n = len(chans)
    fwd["sol"]["data"] = (np.eye(n) - 1.0 / n) @ G
    info = mne.io.RawArray(np.zeros((n, 1)), info, verbose=False).set_eeg_reference(
        projection=True, verbose=False).info
    return fwd, info


def make_fixtures(out):
    """MNE results for the browser code: DICS on real CSDs, MxNE and Gamma-MAP on simulated data."""
    lf_ch, G4 = load_lf_fixed()
    mesh = json.loads((ROOT / "public" / "data" / "src_mesh.json").read_text())
    b = mesh["blocks"]["ico3"]
    ico3 = np.fromfile(ROOT / "public" / "data" / "src_mesh.bin", dtype=b["dtype"],
                       count=int(np.prod(b["shape"])), offset=b["offset"])
    fix = {}

    # --- DICS: participant 1, execution, right fist vs rest, alpha band, common filter --------
    meta, mats = load_csd_file(out)
    chans = meta["channels"]
    G = G4[np.ix_([lf_ch.index(c) for c in chans], ico3)].astype(np.float32).astype(np.float64)
    fwd, info = ico3_forward(chans, G)
    n = len(chans)
    Ca, Cr = mats[(1, "execution", "right", "alpha")], mats[(1, "execution", "rest", "alpha")]

    def csd_obj(C):
        return mne.time_frequency.CrossSpectralDensity(C[np.triu_indices(n)].astype(complex), chans,
                                                       frequencies=[10.0], n_fft=480)
    filt = mne.beamformer.make_dics(info, fwd, csd_obj((Ca + Cr) / 2), reg=0.05,
                                    weight_norm="unit-noise-gain", real_filter=True, depth=None,
                                    rank={"eeg": n - 1}, verbose=False)
    pa, _ = mne.beamformer.apply_dics_csd(csd_obj(Ca), filt, verbose=False)
    pr, _ = mne.beamformer.apply_dics_csd(csd_obj(Cr), filt, verbose=False)
    fix["dics"] = {"subject": 1, "task": "execution", "hand": "right", "band": "alpha", "reg": 0.05,
                   "power_active": pa.data[:, 0].tolist(), "power_rest": pr.data[:, 0].tolist()}

    # --- MxNE and Gamma-MAP: ERP CORE montage, two sources, 20 time points ------------------
    chans = mesh["montages"]["erpcore"]
    G = G4[np.ix_([lf_ch.index(c) for c in chans], ico3)].astype(np.float32).astype(np.float64)
    fwd, info = ico3_forward(chans, G)
    n = len(chans)
    P = np.eye(n) - 1.0 / n
    Gp = P @ G
    rng = np.random.default_rng(11)
    A = Gp[:, rng.choice(G.shape[1], 40, replace=False)] * rng.normal(0, 3.0, 40)
    C = P @ (A @ A.T + np.diag(rng.uniform(1.0, 3.0, n))) @ P
    T = 20
    t = np.arange(T) / 100.0
    srcs = [300, 1000]
    S = np.array([30 * np.sin(2 * np.pi * 5 * t), 25 * np.exp(-((t - 0.1) / 0.04) ** 2)])
    X = Gp[:, srcs] @ S + P @ np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ rng.normal(0, 1, (n, T))
    X = P @ X
    evoked = mne.EvokedArray(X * 1.0, info, tmin=0.0, nave=1, verbose=False)
    noise_cov = mne.Covariance(C, chans, [], [], 1)
    fix["sparse"] = {"channels": chans, "noise_cov": C.tolist(), "data": X.tolist(), "true": srcs}
    for alpha, debias in ((30.0, True), (60.0, True), (30.0, False)):
        stc = mne.inverse_sparse.mixed_norm(evoked, fwd, noise_cov, alpha=alpha, loose=0.0,
                                            depth=0.8, maxit=20000, tol=1e-10, active_set_size=10,
                                            debias=debias, rank={"eeg": n - 1}, verbose=False)
        act = np.concatenate([stc.vertices[0], stc.vertices[1] + 0])
        # map vertices back to ico-3 indices (0..1283)
        idx = [list(fwd["src"][0]["vertno"]).index(v) for v in stc.vertices[0]] + \
              [len(fwd["src"][0]["vertno"]) + list(fwd["src"][1]["vertno"]).index(v)
               for v in stc.vertices[1]]
        fix["sparse"][f"mxne_{alpha:g}" + ("" if debias else "_nodebias")] = {"active": idx, "X": stc.data.tolist()}
    stc = mne.inverse_sparse.gamma_map(evoked, fwd, noise_cov, alpha=0.5, loose=0.0, depth=0.8,
                                       tol=1e-6, maxit=10000, rank={"eeg": n - 1}, verbose=False)
    idx = [list(fwd["src"][0]["vertno"]).index(v) for v in stc.vertices[0]] + \
          [len(fwd["src"][0]["vertno"]) + list(fwd["src"][1]["vertno"]).index(v)
           for v in stc.vertices[1]]
    fix["sparse"]["gammamap_0.5"] = {"active": idx, "X": stc.data.tolist()}

    def rnd(v):
        if isinstance(v, list):
            return [rnd(a) for a in v]
        if isinstance(v, dict):
            return {k: rnd(a) for k, a in v.items()}
        return float(f"{v:.9g}") if isinstance(v, float) else v

    FIX.mkdir(parents=True, exist_ok=True)
    (FIX / "beamformer_mne.json").write_text(json.dumps(rnd(fix)) + "\n")
    print(f"fixture {(FIX / 'beamformer_mne.json').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "public" / "data")
    ap.add_argument("--fixtures-only", action="store_true")
    args = ap.parse_args()
    if not args.fixtures_only:
        main(args.out)
    make_fixtures(args.out)
