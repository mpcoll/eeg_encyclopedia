"""Reference values for src/lib/dsp/microstates.ts, computed with pycrostates.

Runs on the demo recording stored in public/data/ms_eegbci.{json,bin} (the
data the browser demo uses), so the test checks the exact numbers of the page.

- GFP and GFP peaks (scipy.signal.find_peaks, distance=2) of the good samples,
  concatenated as in pycrostates.extract_gfp_peaks(reject_by_annotation=True).
- Modified k-means runs from fixed initial peaks (ModKMeans._compute_maps with
  a RandomState whose choice() returns the given indices) and their GEV.
- A full pycrostates fit (n_init=100, random_state=42) for comparison with the
  browser's own initialisations.
- Back-fitting through the public API (ModKMeans.predict on a RawArray with
  BAD annotations, factor=10, half_window_size=5, reject_edges=True), then
  compute_parameters(norm_gfp=True) and compute_transition_matrix.

Usage: python data/scripts/make_microstates_fixtures.py
Requires mne, pycrostates 0.7.0, scipy.
"""

import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import find_peaks

from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from pycrostates.utils.utils import _compute_gev

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/lib/dsp/__tests__/fixtures/microstates_pycrostates.json"


class FixedChoice(np.random.RandomState):
    """RandomState whose choice() returns preset indices (to fix the k-means start)."""

    def __init__(self, idx):
        super().__init__(0)
        self._idx = np.asarray(idx)

    def choice(self, *args, **kwargs):  # noqa: D102
        return self._idx.copy()


def load_demo():
    meta = json.loads((ROOT / "public/data/ms_eegbci.json").read_text())
    raw = np.fromfile(ROOT / "public/data/ms_eegbci.bin", dtype="<i2")
    n_ch, n_t = len(meta["channels"]), meta["n_times"]
    raw = raw.reshape(len(meta["conditions"]), n_ch, n_t).astype(float)
    data = {}
    for ci, cond in enumerate(meta["conditions"]):
        scale = np.asarray(meta["scale_uv"][cond])[:, None]
        data[cond] = raw[ci] * scale  # microvolts
    return meta, data


def good_mask(n_t, bad):
    mask = np.ones(n_t, bool)
    for a, b in bad:
        mask[a:b] = False
    return mask


def main():
    meta, data = load_demo()
    sfreq = meta["sfreq"]
    cases = []
    for cond in meta["conditions"]:
        x = data[cond]
        mask = good_mask(x.shape[1], meta["bad_intervals"][cond])
        good = x[:, mask]
        gfp = good.std(axis=0)
        peaks, _ = find_peaks(gfp, distance=2)
        peak_idx = np.flatnonzero(mask)[peaks]
        X = good[:, peaks]  # channels x peaks

        runs = []
        rs = np.random.RandomState(7)
        for k in (3, 4, 6):
            init = rs.choice(X.shape[1], size=k, replace=False)
            maps, conv = ModKMeans._compute_maps(X, k, 300, FixedChoice(init), 1e-6)
            seg = np.argmax(np.abs(maps @ X), axis=0)
            gev = _compute_gev(X, maps, seg, "eeg")
            runs.append(dict(k=k, init=init.tolist(), maps=maps.tolist(), converged=bool(conv), gev=gev))

        # full fit, as a user would run it
        info = mne.create_info(meta["channels"], sfreq, "eeg")
        km = ModKMeans(n_clusters=4, n_init=100, max_iter=300, tol=1e-6, random_state=42)
        km.fit(ChData(X * 1e-6, info), verbose="error")
        full = dict(maps=km.cluster_centers_.tolist(), gev=float(km.GEV_))

        # back-fit the k=4 fixed-start maps through the public API
        raw = mne.io.RawArray(x * 1e-6, info, verbose="error")
        bad = meta["bad_intervals"][cond]
        raw.set_annotations(
            mne.Annotations([a / sfreq for a, _ in bad], [(b - a) / sfreq for a, b in bad], ["BAD_gfp"] * len(bad))
        )
        maps4 = np.asarray(runs[1]["maps"])
        km._cluster_centers_ = maps4.copy()
        km._cluster_names = ["0", "1", "2", "3"]
        segm = km.predict(raw, factor=10, half_window_size=5, reject_edges=True, reject_by_annotation=True,
                          verbose="error")
        labels = segm.labels
        params = segm.compute_parameters(norm_gfp=True)
        trans = segm.compute_transition_matrix(stat="probability", ignore_repetitions=True)
        segm0 = km.predict(raw, factor=0, reject_edges=False, reject_by_annotation=True, verbose="error")

        cases.append(dict(
            cond=cond,
            gfp_good=gfp.tolist(),
            peaks=peak_idx.tolist(),
            runs=runs,
            full=full,
            labels=labels.tolist(),
            labels_nosmooth=segm0.labels.tolist(),
            params={s: {p: float(params[f"{s}_{p}"]) for p in ("meandurs", "occurrences", "timecov", "mean_corr", "gev")}
                    for s in "0123"},
            transitions=trans.tolist(),
        ))
        print(cond, "peaks", len(peaks), "gev", [round(r["gev"], 4) for r in runs], "full", round(full["gev"], 4))
    OUT.write_text(json.dumps(dict(cases=cases)))
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
