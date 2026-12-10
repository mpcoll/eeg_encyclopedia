"""ICA decomposition of the 'typical' ERP CORE raw excerpt for preprocessing/compare-artifact-strategies.

Reads public/data/erpcore_raw_typical.{json,bin} (participant 13, P3 task, 150 s, 256 Hz; built by
make_erpcore_raw_data.py), re-references the scalp channels to the mean of P9/P10, high-pass
filters a copy at 1 Hz, fits MNE's ICA (FastICA) and marks EOG components with find_bads_eog on
the bipolar VEOG (VEOG_lower - FP2) and HEOG (HEOG_left - HEOG_right). Writes
public/data/artifact_compare_ica.json with the combined unmixing and mixing matrices, so that the
browser can remove components from the 0.1 Hz high-passed data exactly as ica.apply() does:

    X_clean = X - A[:, exclude] @ (U[exclude] @ (X - mean[:, None]))

The script checks that formula against ica.apply() on the 0.1 Hz high-passed data.

Run with MNE 1.13 and scikit-learn:  python data/scripts/make_artifact_compare_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public" / "data"


def load_typical():
    meta = json.loads((DATA / "erpcore_raw_typical.json").read_text())
    ints = np.fromfile(DATA / "erpcore_raw_typical.bin", dtype="<i2").reshape(len(meta["channels"]), -1)
    x = ints * np.asarray(meta["scale_uv"])[:, None] + np.asarray(meta["offset_uv"])[:, None]
    return meta, x


def main():
    meta, x = load_typical()
    ch = meta["channels"]
    scalp = ch[:30]
    sfreq = meta["sfreq"]
    ref = (x[ch.index("P9")] + x[ch.index("P10")]) / 2
    eeg = x[:30] - ref
    veog = x[ch.index("VEOG_lower")] - x[ch.index("FP2")]
    heog = x[ch.index("HEOG_left")] - x[ch.index("HEOG_right")]
    names = meta["channels_mne"][:30] + ["VEOG", "HEOG"]
    info = mne.create_info(names, sfreq, ["eeg"] * 30 + ["eog"] * 2)
    raw = mne.io.RawArray(np.vstack([eeg, veog, heog]) * 1e-6, info, verbose=False)
    raw.set_montage("colin27_1005", verbose=False)

    # MNE's default IIR filter (4th-order Butterworth, applied forwards and backwards)
    iir = dict(order=4, ftype="butter")
    raw_fit = raw.copy().filter(1.0, None, method="iir", iir_params=iir, verbose=False)
    raw_01 = raw.copy().filter(0.1, None, method="iir", iir_params=iir, verbose=False)

    ica = mne.preprocessing.ICA(n_components=0.999, method="fastica", rng=97, max_iter=1000)
    ica.fit(raw_fit, picks="eeg", verbose=False)
    eog_inds, scores = ica.find_bads_eog(raw_fit, ch_name=["VEOG", "HEOG"], verbose=False)
    ica.exclude = list(eog_inds)

    # combined matrices in µV: S = U @ (X - mean), X_clean = X - A[:, exclude] @ S[exclude]
    # (MNE divides each channel by pre_whitener_ and then subtracts pca_mean_, in volts)
    n = ica.n_components_
    pw = ica.pre_whitener_[:, 0]
    U = (ica.unmixing_matrix_ @ ica.pca_components_[:n]) / pw[None, :] * 1e-6
    A = (ica.pca_components_[:n].T @ ica.mixing_matrix_) * pw[:, None] * 1e6
    mean = ica.pca_mean_ * pw * 1e6

    X = raw_01.get_data(picks="eeg") * 1e6
    S = U @ (X - mean[:, None])
    ours = X - A[:, ica.exclude] @ S[ica.exclude]
    ref_apply = ica.apply(raw_01.copy(), verbose=False).get_data(picks="eeg") * 1e6
    err = np.abs(ours - ref_apply).max()
    print(f"components: {n}, excluded: {ica.exclude}, max |ours - ica.apply| = {err:.2e} µV")
    assert err < 1e-6

    r_v = [float(np.corrcoef(s, raw_01.get_data(picks="VEOG")[0])[0, 1]) for s in S]
    r_h = [float(np.corrcoef(s, raw_01.get_data(picks="HEOG")[0])[0, 1]) for s in S]
    out = {
        "source": "public/data/erpcore_raw_typical (ERP CORE participant 13, P3 task, 150 s, 256 Hz)",
        "processing": "scalp channels re-referenced to mean(P9, P10); ICA fitted on a copy high-passed at 1 Hz "
        "(4th-order Butterworth, forward-backward); mne.preprocessing.ICA(n_components=0.999, method='fastica', "
        "rng=97), MNE " + mne.__version__ + "; EOG components from ica.find_bads_eog(ch_name=['VEOG', 'HEOG']) "
        "on the bipolar VEOG (VEOG_lower - FP2) and HEOG (HEOG_left - HEOG_right).",
        "apply": "X_clean = X - A[:, exclude] @ (U[exclude] @ (X - mean)), X = scalp channels in µV, "
        "same reference; checked against ica.apply() on the 0.1 Hz high-passed data.",
        "channels": scalp,
        "n_components": int(n),
        "exclude": [int(i) for i in ica.exclude],
        "eog_scores": {"VEOG": [round(float(v), 4) for v in scores[0]], "HEOG": [round(float(v), 4) for v in scores[1]]},
        "corr_veog": [round(v, 4) for v in r_v],
        "corr_heog": [round(v, 4) for v in r_h],
        "explained_var_ratio": round(float(ica.pca_explained_variance_[:n].sum() / ica.pca_explained_variance_.sum()), 6),
        "U": [[float(f"{v:.8g}") for v in row] for row in U],
        "A": [[float(f"{v:.8g}") for v in row] for row in A],
        "mean_uv": [float(f"{v:.8g}") for v in mean],
    }
    (DATA / "artifact_compare_ica.json").write_text(json.dumps(out, allow_nan=False))
    print("wrote", DATA / "artifact_compare_ica.json")


if __name__ == "__main__":
    main()
