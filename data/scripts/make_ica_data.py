"""ICA of one raw ERP CORE recording, for the real-data demo on the preprocessing/ica page.

Participant 13's raw continuous P3 recording (the 'typical' excerpt of make_erpcore_raw_data.py
comes from it) is processed as the page recommends:

  1. the whole recording, per-channel median removed, resampled 1024 -> 256 Hz (as the excerpts);
  2. re-referenced to the average of the 30 scalp channels;
  3. a copy band-pass filtered 1-100 Hz (FIR, MNE defaults), the conditions ICLabel was trained on;
  4. ICA on that copy: MNE's Picard with ortho=False, extended=True (equivalent to extended
     Infomax), n_components=None (99.9999% of the variance: 29 components, because the average
     reference removes one dimension), rng=97;
  5. ICLabel probabilities with mne-icalabel; correlations of each component with the bipolar
     VEOG (VEOG_lower - FP2) and HEOG (HEOG_left - HEOG_right), filtered 1-100 Hz; power
     spectrum of each component (Welch, 2-s windows) on the filtered copy.

The browser applies the decomposition to the unfiltered, average-referenced 'typical' excerpt
(public/data/erpcore_raw_typical.*). The exported matrices are MNE's own, folded together:

    sources = unmixing @ (x - mean)          (x: 30 scalp channels, µV, average reference)
    x_clean = x - mixing[:, drop] @ sources[drop]

which is what ICA.apply does when every PCA component is kept (n_pca_components=None). Each
component is scaled to unit variance on the filtered copy, so a column of 'mixing' is the
component's scalp pattern in µV per standard deviation of its time course.

Run from the repository root with a Python that has mne 1.13, mne-icalabel (onnxruntime backend)
and python-picard (raw file: ~67 MB, cached in ~/mne_data/ERP_CORE):

    python data/scripts/make_ica_data.py

Outputs:
    public/data/erpcore_ica.json                   the decomposition and per-component features
    src/lib/dsp/__tests__/fixtures/ica_apply.json  2 s of the excerpt, cleaned by ICA.apply
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np
from mne.preprocessing import ICA
from mne_icalabel.iclabel import iclabel_label_components
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import PARADIGMS, osf_tree  # noqa: E402
from make_erpcore_raw_data import ALL, EEG, EXCERPTS, SFREQ, load_window, raw_path  # noqa: E402

SUBJECT = 13
RNG = 97
ICLABEL_CLASSES = ["brain", "muscle", "eye", "heart", "line noise", "channel noise", "other"]
OUT = Path("public/data/erpcore_ica.json")
FIXTURE = Path("src/lib/dsp/__tests__/fixtures/ica_apply.json")


def load_full(tree):
    raw = mne.io.read_raw_eeglab(raw_path(SUBJECT, tree), preload=True, verbose="error")
    assert raw.ch_names == ALL and raw.info["sfreq"] == 1024
    raw.apply_function(lambda x: x - np.median(x))
    raw.resample(SFREQ, verbose="error")
    raw.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})
    raw.set_channel_types({"HEOG_left": "eog", "HEOG_right": "eog", "VEOG_lower": "eog"})
    raw.set_montage("colin27_1005")
    raw.info["line_freq"] = 60.0
    return raw


def main():
    tree = osf_tree("P3", PARADIGMS["P3"]["node"])
    raw = load_full(tree)
    # Bipolar EOG from the single-ended recording (before re-referencing the scalp channels).
    bip = raw.copy().pick(["VEOG_lower", "Fp2", "HEOG_left", "HEOG_right"]).get_data()
    bip = mne.filter.filter_data(np.array([bip[0] - bip[1], bip[2] - bip[3]]), raw.info["sfreq"],
                                 1.0, 100.0, verbose="error")
    veog, heog = bip
    raw.set_eeg_reference("average", verbose="error")
    filt = raw.copy().filter(1.0, 100.0, verbose="error")

    ica = ICA(n_components=None, method="picard", fit_params=dict(ortho=False, extended=True),
              max_iter="auto", rng=RNG, verbose="error")
    ica.fit(filt, picks="eeg", verbose="error")
    n = ica.n_components_
    probs = iclabel_label_components(filt, ica, backend="onnx")

    # Fold MNE's pre-whitening, PCA and unmixing into one affine map (see ICA.apply).
    pre = ica.pre_whitener_[:, 0]
    pca = ica.pca_components_[:n]
    unmix = ica.unmixing_matrix_ @ pca / pre[None, :]               # sources = unmix @ (x - mean)
    mix = pre[:, None] * (pca.T @ ica.mixing_matrix_)                 # x = mix @ sources (+ rest)
    mean = pre * ica.pca_mean_
    xf = filt.get_data(picks="eeg")
    sd = (unmix @ (xf - mean[:, None])).std(axis=1)
    unmix /= sd[:, None]
    mix *= sd[None, :]
    src = unmix @ (xf - mean[:, None])
    assert np.allclose(src, ica.get_sources(filt).get_data() / sd[:, None], atol=1e-6)

    # Check the folded map against ICA.apply on the filtered copy, dropping two components.
    drop = [0, 1]
    ref = ica.apply(filt.copy(), exclude=drop, verbose="error").get_data(picks="eeg")
    mine = xf - mix[:, drop] @ src[drop]
    assert np.abs(ref - mine).max() < 1e-12, np.abs(ref - mine).max()

    r_veog = [float(np.corrcoef(s, veog)[0, 1]) for s in src]
    r_heog = [float(np.corrcoef(s, heog)[0, 1]) for s in src]
    evr = [float(ica.get_explained_variance_ratio(filt, components=[k], ch_type="eeg")["eeg"])
           for k in range(n)]
    f, pxx = welch(src, fs=SFREQ, nperseg=2 * SFREQ)
    keep = (f >= 1) & (f <= 80)

    # The excerpt as the browser has it (before int16 quantization), average reference.
    e = EXCERPTS["typical"]
    x, _, _ = load_window(e["subject"], e["tmin"], e["tmax"], tree)
    xe = x[: len(EEG)] - x[: len(EEG)].mean(axis=0)
    s_ex = unmix @ (xe * 1e-6 - mean[:, None])

    labels = [ICLABEL_CLASSES[i] for i in probs.argmax(axis=1)]
    meta = {
        "source": ("ERP CORE (Kappenman et al., 2021), participant 13, raw continuous P3 recording; "
                   "CC BY-SA 4.0, 'ERP CORE by Emily S. Kappenman and Steven J. Luck', doi:10.18115/D5JW4R"),
        "processing": ("whole recording: per-channel median removed, resampled 1024 -> 256 Hz, average "
                       "reference (30 scalp channels); fitted copy band-pass filtered 1-100 Hz (MNE FIR "
                       "defaults); ICA method='picard', fit_params=dict(ortho=False, extended=True), "
                       f"n_components=None, max_iter='auto', rng={RNG}; MNE {mne.__version__}, "
                       "mne-icalabel ICLabel (onnx backend)"),
        "fit_duration_s": round(float(filt.times[-1]), 2),
        "n_components": int(n),
        "channels": EEG,
        "formula": "sources = unmixing @ (x - mean_uv); x_clean = x - mixing[:, drop] @ sources[drop]; x in µV, average reference",
        "unmixing": np.round(unmix * 1e-6, 9).tolist(),  # per µV
        "mixing": np.round(mix * 1e6, 5).tolist(),       # µV per SD
        "mean_uv": np.round(mean * 1e6, 5).tolist(),
        "explained_variance": np.round(evr, 5).tolist(),
        "iclabel_classes": ICLABEL_CLASSES,
        "iclabel": np.round(probs, 4).tolist(),
        "iclabel_label": labels,
        "r_veog": np.round(r_veog, 4).tolist(),
        "r_heog": np.round(r_heog, 4).tolist(),
        "psd_freqs": f[keep].tolist(),
        "psd_db": np.round(10 * np.log10(pxx[:, keep]), 2).tolist(),  # dB re 1 SD^2/Hz
        "excerpt": "erpcore_raw_typical",
    }
    OUT.write_text(json.dumps(meta, allow_nan=False) + "\n")
    print(f"{OUT}: {OUT.stat().st_size / 1e3:.0f} kB, {n} components, fitted on "
          f"{meta['fit_duration_s']} s")
    for k in range(n):
        print(f"  IC{k:02d} {labels[k]:>13} p={probs[k].max():.2f}  evr={evr[k]:.3f}  "
              f"rV={r_veog[k]:+.2f} rH={r_heog[k]:+.2f}  ex-sd={s_ex[k].std():.2f}")

    # Fixture: 2 s of the excerpt with a blink, cleaned by ICA.apply (components labelled eye).
    eye = [k for k in range(n) if labels[k] == "eye"]
    i0 = int(round(19.0 * SFREQ))
    seg = xe[:, i0 : i0 + 2 * SFREQ]
    info = mne.create_info([c if c not in ("FP1", "FP2") else c[0] + c[1].lower() + c[2:] for c in EEG],
                           SFREQ, "eeg")
    clean = ica.apply(mne.io.RawArray(seg * 1e-6, info, verbose="error"), exclude=eye,
                      verbose="error").get_data() * 1e6
    FIXTURE.write_text(json.dumps({"start_s": 19.0, "drop": eye, "x": np.round(seg, 6).tolist(),
                                   "clean": np.round(clean, 6).tolist()}, allow_nan=False) + "\n")
    print(f"{FIXTURE}: drop {eye}, max change {np.abs(seg - clean).max():.1f} µV")


if __name__ == "__main__":
    main()
