"""Test fixtures for src/lib/dsp/rsa.ts, computed with rsatoolbox 1.0.

    pip install rsatoolbox
    python data/scripts/make_rsa_fixtures.py --out src/lib/dsp/__tests__/fixtures/rsa_rsatoolbox.json
"""

import argparse
import json
import warnings

import numpy as np
import rsatoolbox
from rsatoolbox.data import Dataset
from rsatoolbox.inference import boot_noise_ceiling
from rsatoolbox.rdm import RDMs, calc_rdm, compare

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="src/lib/dsp/__tests__/fixtures/rsa_rsatoolbox.json")
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    K, C, F = 5, 8, 3  # conditions, channels, folds
    folds = rng.normal(size=(F, K, C)) + rng.normal(size=(1, K, C))  # shared signal + fold noise
    A = rng.normal(size=(C, C))
    cov = A @ A.T / C + np.eye(C)
    mean_pat = folds.mean(0)

    def ds(x, fold=None):
        desc = {"conds": np.tile(np.arange(K), 1 if fold is None else F)}
        if fold is not None:
            desc["fold"] = np.repeat(np.arange(F), K)
        return Dataset(x, obs_descriptors=desc)

    out = {"rsatoolbox": rsatoolbox.__version__, "K": K, "C": C, "folds": folds.tolist(), "cov": cov.tolist()}
    out["correlation"] = calc_rdm(ds(mean_pat), method="correlation", descriptor="conds").get_vectors()[0].tolist()
    out["euclidean"] = calc_rdm(ds(mean_pat), method="euclidean", descriptor="conds").get_vectors()[0].tolist()
    out["mahalanobis"] = calc_rdm(ds(mean_pat), method="mahalanobis", descriptor="conds",
                                  noise=np.linalg.inv(cov)).get_vectors()[0].tolist()
    out["crossnobis"] = calc_rdm(ds(folds.reshape(F * K, C), fold=True), method="crossnobis", descriptor="conds",
                                 cv_descriptor="fold", noise=np.linalg.inv(cov)).get_vectors()[0].tolist()

    # RDM comparisons and noise ceilings on a set of noisy RDMs (with ties in the model)
    P = K * (K - 1) // 2
    base = rng.normal(size=P)
    rdms = base + 0.8 * rng.normal(size=(10, P))
    model = (np.arange(P) % 3 == 0).astype(float)
    out["rdms"] = rdms.tolist()
    out["model"] = model.tolist()
    R = RDMs(rdms)
    M = RDMs(model[None])
    for m, key in (("corr", "pearson"), ("spearman", "spearman"), ("tau-a", "tau-a")):
        out[f"compare_{key}"] = compare(M, R, method=m)[0].tolist()
        lo, up = boot_noise_ceiling(R, method=m)
        out[f"ceiling_{key}"] = [float(lo), float(up)]
    out["n170"] = n170_fixture()
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


def n170_fixture(t_index=32):
    """rsatoolbox on the shipped ERP CORE N170 file (public/data/rsa_n170.bin), at one time point
    (index 32 = 148.4 ms): the four distances for every participant, and the group model fits and
    noise ceilings, to check src/components/demos/mvpa/rsaReal.ts."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "public" / "data"
    meta = json.loads((root / "rsa_n170.json").read_text())
    raw = (root / "rsa_n170.bin").read_bytes()
    S, C, T = len(meta["subjects"]), len(meta["channels"]), meta["n_times"]
    folds = np.frombuffer(raw[: meta["cov_offset"]], "<i2")[: S * 2 * 4 * C * T].reshape(S, 2, 4, C, T) * meta["scale_uv"]
    covs = np.frombuffer(raw[meta["cov_offset"]:], "<f4").reshape(S, C, C).astype(float)
    desc = {"cat": np.tile(np.arange(4), 2), "fold": np.repeat([0, 1], 4)}
    rdms = {}
    for dist in ("correlation", "euclidean", "mahalanobis", "crossnobis"):
        v = []
        for s in range(S):
            ds = Dataset(folds[s, :, :, :, t_index].reshape(8, C), obs_descriptors=desc)
            kw = dict(method=dist, descriptor="cat")
            if dist in ("mahalanobis", "crossnobis"):
                kw["noise"] = np.linalg.inv(covs[s])
            if dist == "crossnobis":
                kw["cv_descriptor"] = "fold"
            v.append(calc_rdm(ds, **kw).get_vectors()[0])
        rdms[dist] = np.array(v)
    models = [[1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 0], [1, 0, 1, 1, 0, 1]]
    res = {"t_index": t_index, "rdms": {k: v.tolist() for k, v in rdms.items()}, "fits": {}, "ceiling": {}}
    R = RDMs(rdms["crossnobis"])
    for m, key in (("corr", "pearson"), ("spearman", "spearman"), ("tau-a", "tau-a")):
        res["fits"][key] = [compare(RDMs(np.array([mod], float)), R, method=m)[0].tolist() for mod in models]
        res["ceiling"][key] = [float(x) for x in boot_noise_ceiling(R, method=m)]
    return res


if __name__ == "__main__":
    main()
