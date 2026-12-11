"""Reference values for the small-studies, reliability and multiverse pages (statistics section).

Writes src/lib/dsp/__tests__/fixtures/stats_z.json, checked by reliability.test.ts,
multiverse.test.ts and smallStudies.test.ts:

- reliability: pingouin ICCs (all six Shrout & Fleiss forms; pingouin 0.7 labels ICC2 as ICC(A,1)
  and ICC3 as ICC(C,1)) and Cronbach's alpha of a fixed
  matrix; the analytic SME and odd-even split-half reliability of N170 mean amplitudes
  (PO8, 110-150 ms) from the ERP CORE single trials used by the demos (numpy).
- multiverse: d_z, t and p of every specification of the N170 multiverse (both contrasts), with
  the low-pass filters applied by MNE (filter_data, method='iir', 4th-order Butterworth,
  phase='zero') and the t-tests by scipy.
- small studies: power, type S and type M by numerical integration (scipy.integrate.quad) and
  the critical d of a two-sample t-test (scipy.stats.t).

Run from the repository root with MNE-Python, scipy and pingouin installed:
    python data/scripts/make_stats_z_fixtures.py
"""

import json
from pathlib import Path

import mne
import numpy as np
import pingouin as pg
import pandas as pd
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public" / "data"
OUT = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "stats_z.json"


def nearest(times, ms):
    return int(np.argmin(np.abs(times * 1000 - ms)))


# ---------------------------------------------------------------- reliability
rng = np.random.default_rng(7)
true = rng.normal(0, 1, 20)
mat = true[:, None] + rng.normal(0, 0.7, (20, 4)) + np.array([0.0, 0.3, 0.5, 0.2])
long = pd.DataFrame(
    [(i, j, mat[i, j]) for i in range(20) for j in range(4)], columns=["subject", "session", "score"]
)
iccs = pg.intraclass_corr(long, targets="subject", raters="session", ratings="score").set_index("Type")["ICC"]
wide = pd.DataFrame(mat)
alpha = pg.cronbach_alpha(data=wide)[0]

meta = json.loads((DATA / "erpcore_n170_trials.json").read_text())
ints = np.fromfile(DATA / "erpcore_n170_trials.bin", dtype="<i2")
times = meta["tmin"] + np.arange(meta["n_times"]) / meta["sfreq"]
i0, i1 = nearest(times, 110), nearest(times, 150)
o = 0
amps = []  # per subject: {cond: mean amplitudes of the accepted trials}
for s in meta["subjects"]:
    rec = {}
    for cond in meta["conditions"]:
        n = s[cond]["n"]
        x = ints[o : o + n * meta["n_times"]].reshape(n, meta["n_times"]) * meta["scale_uv"]
        o += n * meta["n_times"]
        keep = ~np.asarray(s[cond]["flagged"], dtype=bool)
        rec[cond] = x[keep, i0 : i1 + 1].mean(axis=1)
    amps.append(rec)
assert o == ints.size

sme = {c: [float(a[c].std(ddof=1) / np.sqrt(a[c].size)) for a in amps] for c in ("faces", "cars")}


def odd_even(score):
    h = np.array([score(a) for a in amps])
    r = np.corrcoef(h[:, 0], h[:, 1])[0, 1]
    return float(r), float(2 * r / (1 + r))


halves = lambda x: (x[0::2].mean(), x[1::2].mean())
oe = {
    "faces": odd_even(lambda a: halves(a["faces"])),
    "cars": odd_even(lambda a: halves(a["cars"])),
    "diff": odd_even(lambda a: tuple(np.subtract(halves(a["faces"]), halves(a["cars"])))),
}

reliability = {
    "matrix": mat.tolist(),
    "icc": {k: float(iccs[v]) for k, v in [("icc1", "ICC(1,1)"), ("icc2", "ICC(A,1)"), ("icc3", "ICC(C,1)"),
                                             ("icc1k", "ICC(1,k)"), ("icc2k", "ICC(A,k)"), ("icc3k", "ICC(C,k)")]},
    "alpha": float(alpha),
    "n170_sme": sme,
    "n170_odd_even": {k: {"r": v[0], "rSB": v[1]} for k, v in oe.items()},
    "n170_mean_faces": [float(a["faces"].mean()) for a in amps],
}

# ---------------------------------------------------------------- multiverse
am = json.loads((DATA / "erpcore_n170.json").read_text())
ai = np.fromfile(DATA / "erpcore_n170.bin", dtype="<i2")
nC, nS, nCh, nT = len(am["conditions"]), len(am["subjects"]), len(am["channels"]), am["n_times"]
avg = ai.reshape(nC, nS, nCh, nT) * am["scale_uv"]
atimes = am["tmin"] + np.arange(nT) / am["sfreq"]
ch = {c: i for i, c in enumerate(am["channels"])}
SITES = {"PO8": (["PO8"], ["PO7"]), "P8": (["P8"], ["P7"]), "PO8P8": (["PO8", "P8"], ["PO7", "P7"]), "O2": (["O2"], ["O1"])}
WINDOWS = ["110-150", "120-170", "100-200", "140-180"]
HALF = 3


def wave(cond, names, ref):
    x = avg[cond][:, [ch[n] for n in names]].mean(axis=1)
    if ref == "Cz":
        x = x - avg[cond][:, ch["Cz"]]
    return x  # subjects x times


def measure(x, win, kind):
    j0, j1 = nearest(atimes, win[0]), nearest(atimes, win[1])
    seg = x[:, j0 : j1 + 1]
    if kind == "mean":
        return seg.mean(axis=1)
    ip = j0 + seg.argmin(axis=1)
    if kind == "peak":
        return x[np.arange(len(x)), ip]
    return np.array([x[k, p - HALF : p + HALF + 1].mean() for k, p in enumerate(ip)])


multiverse = {}
for effect in ["category", "lateral"]:
    res = {}
    for ref in ["average", "Cz"]:
        for site, (right, left) in SITES.items():
            a = wave(0, right, ref)
            b = wave(1, right, ref) if effect == "category" else wave(0, left, ref)
            raw = a - b
            for lp in ["none", "30", "20"]:
                if lp == "none":
                    filt = raw
                else:
                    filt = mne.filter.filter_data(
                        raw, am["sfreq"], None, float(lp), method="iir",
                        iir_params=dict(order=4, ftype="butter", output="sos"), phase="zero", verbose="error",
                    )
                for bl in ["200", "100"]:
                    b0, b1 = nearest(atimes, -float(bl)), nearest(atimes, 0)
                    w = filt - filt[:, b0 : b1 + 1].mean(axis=1, keepdims=True)
                    for win in WINDOWS:
                        for kind in ["mean", "peak", "adaptive"]:
                            sc = measure(w, [float(v) for v in win.split("-")], kind)
                            t, p = stats.ttest_1samp(sc, 0.0)
                            key = "|".join([ref, lp, bl, site, win, kind])
                            res[key] = [float(sc.mean() / sc.std(ddof=1)), float(t), float(p), float(sc[0])]
    multiverse[effect] = res
authors = np.array(am["authors_scores"]["mean_amp_diff"])

# ---------------------------------------------------------------- small studies
def design_numeric(D, s, zc=stats.norm.ppf(0.975)):
    mu = D / s
    f = lambda z: stats.norm.pdf(z, mu, 1)
    hi = integrate.quad(f, zc, np.inf)[0]
    lo = integrate.quad(f, -np.inf, -zc)[0]
    ehi = integrate.quad(lambda z: z * f(z), zc, np.inf)[0]
    elo = integrate.quad(lambda z: -z * f(z), -np.inf, -zc)[0]
    power = hi + lo
    return {"D": D, "s": s, "power": power, "typeS": lo / power, "typeM": (ehi + elo) / (power * mu)}


small = {
    "design": [design_numeric(D, s) for D, s in [(0.2, np.sqrt(2 / 14)), (0.5, np.sqrt(2 / 20)), (0.1, 0.3), (2.0, 0.5)]],
    "critical_d": [{"n": n, "d": float(stats.t.ppf(0.975, 2 * n - 2) * np.sqrt(2 / n))} for n in (5, 14, 50, 200)],
}

OUT.write_text(json.dumps({"reliability": reliability, "multiverse": multiverse,
                           "authors_mean_amp_diff": authors.tolist(), "small": small}))
print("wrote", OUT, OUT.stat().st_size, "bytes")
print("ICC", reliability["icc"], "alpha", alpha)
print("odd-even", oe)
au = multiverse["category"]["average|none|200|PO8|110-150|mean"]
print("authors spec dz, t, p, first score:", au, "authors first:", authors[0])
