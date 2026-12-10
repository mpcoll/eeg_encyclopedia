"""MNE-Python reference results for src/lib/dsp/sourceAnalysis.ts (ROI, cluster helpers).

Writes src/lib/dsp/__tests__/fixtures/source_analysis_mne.json with:
  - label vertex sets, label_sign_flip and extract_label_time_course ('mean', 'mean_flip',
    'pca_flip', 'max') for four Desikan-Killiany labels on the fsaverage ico-4 source space;
  - the edges of mne.spatial_src_adjacency for the ico-3 source space;
  - t_obs, clusters and cluster statistics of mne.stats.permutation_cluster_1samp_test on
    deterministic data over the ico-3 sources.

Usage:  python data/scripts/make_source_analysis_fixtures.py   (MNE >= 1.13; fsaverage via
mne.datasets.fetch_fsaverage, as in make_source_model_data.py)
"""
import json
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "source_analysis_mne.json"

mne.set_log_level("error")
subjects_dir = mne.datasets.fetch_fsaverage().parent
src4 = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
vertno4 = [s["vertno"] for s in src4]
n_lh = len(vertno4[0])
n4 = n_lh + len(vertno4[1])

# Deterministic source time courses (5124 x 20)
v = np.arange(n4)[:, None]
t = np.arange(20)[None, :]
data = np.sin(0.013 * v * (t + 1)) + np.cos(0.0031 * v) * (t - 7) / 10
stc = mne.SourceEstimate(data, vertno4, tmin=0, tstep=0.01, subject="fsaverage")

labels = {lab.name: lab for lab in mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)}
out_labels = []
for name in ("fusiform-lh", "superiortemporal-rh", "precentral-lh", "lateraloccipital-rh"):
    lab = labels[name]
    hemi = 0 if lab.hemi == "lh" else 1
    sel = np.flatnonzero(np.isin(vertno4[hemi], lab.vertices)) + hemi * n_lh  # ico-4 indices
    flip = mne.label_sign_flip(lab, src4)
    modes = {m: mne.extract_label_time_course(stc, lab, src4, mode=m)[0].tolist()
             for m in ("mean", "mean_flip", "pca_flip", "max")}
    out_labels.append({"name": name.split("-")[0], "hemi": hemi, "verts": sel.tolist(),
                       "flip": flip.tolist(), **modes})

# ico-3 adjacency (indices into the 1284 ico-3 sources, lh first)
adj = mne.spatial_src_adjacency(src3).tocoo()
edges = sorted({(int(a), int(b)) for a, b in zip(adj.row, adj.col) if a < b})

# Cluster test on deterministic data: 12 "subjects" x 1284 sources, a positive and a negative blob
rr = np.concatenate([s["rr"][s["vertno"]] for s in src3])
rng = np.random.default_rng(0)
X = rng.standard_normal((12, len(rr)))
for centre, amp in ((rr[100], 1.6), (rr[900], -1.4)):
    X += amp * np.exp(-np.sum((rr - centre) ** 2, axis=1) / (2 * 0.02 ** 2))[None, :]
X = np.round(X, 5)
t_obs, clusters, pv, H0 = mne.stats.permutation_cluster_1samp_test(
    X, threshold=2.5, adjacency=mne.spatial_src_adjacency(src3), tail=0, n_permutations=200, seed=0, out_type="indices")
out_clusters = [{"idx": sorted(int(i) for i in c[0]), "stat": float(t_obs[c[0]].sum()), "p": float(p)}
                for c, p in zip(clusters, pv)]

FIX.write_text(json.dumps({
    "about": "MNE-Python reference results for sourceAnalysis.ts (make_source_analysis_fixtures.py)",
    "mne_version": mne.__version__,
    "stc_formula": "data[v, t] = sin(0.013 v (t + 1)) + cos(0.0031 v) (t - 7) / 10, v = ico-4 index, t = 0..19",
    "labels": out_labels,
    "ico3_edges": edges,
    "cluster": {"X": X.tolist(), "threshold": 2.5, "t_obs": t_obs.tolist(), "clusters": out_clusters},
}))
print("wrote", FIX, FIX.stat().st_size // 1024, "KB")
