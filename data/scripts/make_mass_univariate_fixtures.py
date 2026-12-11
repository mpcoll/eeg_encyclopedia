"""Reference results for src/lib/dsp/massUnivariate.ts (MNE-Python 1.13, statsmodels, scipy).

Writes src/lib/dsp/__tests__/fixtures/mass_univariate.json with:
  - point-wise corrections: statsmodels multipletests (bonferroni, holm, fdr_bh, fdr_by) and
    MNE's fdr_correction / bonferroni_correction on fixed p-values (with ties);
  - one-sample, paired and independent t (scipy) and point-wise p-values;
  - mne.stats.permutation_t_test (maxT) with exact sign flips (n = 10), tails 0, 1, -1. Exact
    tests need n_permutations > 2^(n - (tail == 0)) - 1: MNE's n_permutations="all" draws one
    pattern fewer at random, so it is not used here;
  - mne.stats.permutation_cluster_1samp_test on 1D (time) and 2D (frequency x time) data, and
    spatio_temporal_cluster_1samp_test on channel x time data with the ERP CORE channel
    adjacency from mne.channels.find_ch_adjacency, all with exact sign flips (n = 10, so 512
    permutations for tail 0), cluster mass (t_power=1) and extent (t_power=0);
  - the ERP CORE channel adjacency itself (edges).

Usage:  python data/scripts/make_mass_univariate_fixtures.py
        (MNE >= 1.13, statsmodels, scipy)
"""
import json
from pathlib import Path

import mne
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "mass_univariate.json"
mne.set_log_level("error")
rng = np.random.default_rng(7)
r = lambda a: np.round(np.asarray(a, float), 10).tolist()  # noqa: E731

out = {}

# ---- point-wise corrections -------------------------------------------------------------------
p = np.round(np.concatenate([rng.uniform(0, 0.05, 15), rng.uniform(0, 1, 45), [0.01, 0.01, 0.2, 0.2]]), 10)
corr = {"p": r(p)}
for m in ("bonferroni", "holm", "fdr_bh", "fdr_by"):
    rej, padj, _, _ = multipletests(p, alpha=0.05, method=m)
    corr[m] = {"reject": rej.astype(int).tolist(), "pAdj": r(padj)}
rej, padj = mne.stats.fdr_correction(p, 0.05, method="indep")
corr["mne_fdr_indep"] = {"reject": rej.astype(int).tolist(), "pAdj": r(padj)}
rej, padj = mne.stats.fdr_correction(p, 0.05, method="negcorr")
corr["mne_fdr_negcorr"] = {"reject": rej.astype(int).tolist(), "pAdj": r(padj)}
out["corrections"] = corr

# ---- t statistics -----------------------------------------------------------------------------
A = rng.standard_normal((12, 9)) + np.linspace(0, 1.2, 9)
B = rng.standard_normal((12, 9))
C = rng.standard_normal((15, 9)) * 1.3
A, B, C = (np.round(a, 10) for a in (A, B, C))  # inputs exactly as stored
t1 = stats.ttest_1samp(A, 0)
tp = stats.ttest_rel(A, B)
ti = stats.ttest_ind(A, C)
out["tstats"] = {
    "A": r(A), "B": r(B), "C": r(C),
    "t1": r(t1.statistic), "p1": r(t1.pvalue),
    "p1_greater": r(stats.ttest_1samp(A, 0, alternative="greater").pvalue),
    "p1_less": r(stats.ttest_1samp(A, 0, alternative="less").pvalue),
    "tpaired": r(tp.statistic), "tind": r(ti.statistic), "pind": r(ti.pvalue),
}

# ---- maxT (exact) -----------------------------------------------------------------------------
n = 10
X = rng.standard_normal((n, 25))
X[:, 8:14] += 1.1
X = np.round(X, 10)
maxt = {"X": r(X)}
for tail in (0, 1, -1):
    T, pv, H0 = mne.stats.permutation_t_test(X, n_permutations=100000, tail=tail)
    maxt[str(tail)] = {"t": r(T), "p": r(pv), "H0": r(H0)}
out["maxt"] = maxt


def clusters_json(t_obs, clusters, pv, H0, flat_index):
    cl = []
    for c, pval in zip(clusters, pv):
        idx = sorted(int(i) for i in flat_index(c))
        cl.append({"idx": idx, "p": float(pval)})
    return {"t": r(np.ravel(t_obs) if t_obs.ndim == 1 else t_obs), "clusters": cl, "H0": r(H0)}


# ---- 1D cluster test (time) -------------------------------------------------------------------
X1 = rng.standard_normal((n, 60)) * 1.0
X1[:, 20:32] += 0.9
X1[:, 45:50] -= 1.0
X1 = np.round(X1, 10)
one_d = {"X": r(X1)}
for tail, thr in ((0, 2.0), (1, 1.8), (-1, 1.8)):
    for tp_ in (1, 0):
        res = mne.stats.permutation_cluster_1samp_test(
            X1, threshold=thr if tail >= 0 else -thr, n_permutations=100000, tail=tail,
            t_power=tp_, out_type="indices")
        T, cl, pv, H0 = res
        one_d[f"{tail}_{tp_}"] = {
            "threshold": thr, "t": r(T),
            "clusters": [{"idx": sorted(int(i) for i in c[0]), "p": float(q)} for c, q in zip(cl, pv)],
            "H0": r(H0)}
out["cluster1d"] = one_d

# ---- 2D cluster test (frequency x time), no adjacency -> ndimage 4-neighbour -----------------
nf, nt = 8, 20
X2 = rng.standard_normal((n, nf, nt))
X2[:, 2:5, 6:12] += 1.0
X2 = np.round(X2, 10)
T, cl, pv, H0 = mne.stats.permutation_cluster_1samp_test(
    X2, threshold=2.0, n_permutations=100000, tail=0, out_type="indices")
out["cluster2d"] = {
    "nFreqs": nf, "nTimes": nt, "threshold": 2.0,
    "X": r(X2.reshape(n, -1)),  # f * nt + t
    "t": r(T.ravel()),
    "clusters": [{"idx": sorted(int(f) * nt + int(t) for f, t in zip(*c)), "p": float(q)} for c, q in zip(cl, pv)],
    "H0": r(H0)}

# ---- channel x time (ERP CORE montage) --------------------------------------------------------
meta = json.loads((ROOT / "public" / "data" / "erpcore_n400.json").read_text())
chs = meta["channels_mne"] if "channels_mne" in meta else meta["channels"]
info = mne.create_info(chs, 256.0, "eeg")
info.set_montage("standard_1005", match_case=False)
adj, names = mne.channels.find_ch_adjacency(info, "eeg")
adj = adj.tocoo()
edges = sorted({(int(a), int(b)) for a, b in zip(adj.row, adj.col) if a < b})
nc, nt3 = len(chs), 30
X3 = rng.standard_normal((n, nt3, nc))  # MNE layout: (obs, time, channel)
post = [chs.index(c) for c in ("CPz", "Pz", "P3", "P4", "Cz", "PO3", "PO4")]
X3[:, 10:20, :][:, :, post] -= 1.0
X3 = np.round(X3, 10)
st = {"channels": chs, "edges": edges, "nTimes": nt3}
st["X"] = r(X3.transpose(0, 2, 1).reshape(n, -1))  # ours: c * nTimes + t
for tail, tp_ in ((0, 1), (-1, 1), (0, 0)):
    thr = 2.0 if tail == 0 else -2.0
    T, cl, pv, H0 = mne.stats.spatio_temporal_cluster_1samp_test(
        X3, threshold=thr, adjacency=adj, n_permutations=100000, tail=tail, t_power=tp_,
        out_type="indices")
    st[f"{tail}_{tp_}"] = {
        "threshold": abs(thr),
        "t": r(T.T.ravel()),
        "clusters": [{"idx": sorted(int(c_) * nt3 + int(t_) for t_, c_ in zip(*c)), "p": float(q)}
                     for c, q in zip(cl, pv)],
        "H0": r(H0)}
out["clusterST"] = st

FIX.write_text(json.dumps(out))
print(f"wrote {FIX} ({FIX.stat().st_size / 1e3:.0f} kB); ERP CORE adjacency: {len(edges)} edges")
