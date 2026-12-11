"""Reference values for the plan-flexibility demo on reporting/open-science.

Rebuilds the scores of the 576 specifications of the N170 multiverse (faces - cars) from the ERP CORE
averages shipped with the site, exactly as data/scripts/make_stats_z_fixtures.py does (MNE-Python
filter_data for the low-pass filters), then runs the sign-flip null studies of src/lib/dsp/planFlex.ts
with the same random numbers (a port of the mulberry32 generator of src/lib/dsp/random.ts) and scipy's
critical t. Writes src/lib/dsp/__tests__/fixtures/plan_flex.json, checked by planFlex.test.ts.

Run from the repository root with MNE-Python and scipy installed:
    python data/scripts/make_open_science_fixtures.py
"""

import itertools
import json
from pathlib import Path

import mne
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public" / "data"
OUT = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "plan_flex.json"

# ---------------------------------------------------------------- the multiverse scores
am = json.loads((DATA / "erpcore_n170.json").read_text())
ai = np.fromfile(DATA / "erpcore_n170.bin", dtype="<i2")
nC, nS, nCh, nT = len(am["conditions"]), len(am["subjects"]), len(am["channels"]), am["n_times"]
avg = ai.reshape(nC, nS, nCh, nT) * am["scale_uv"]
atimes = am["tmin"] + np.arange(nT) / am["sfreq"]
ch = {c: i for i, c in enumerate(am["channels"])}
CHOICES = {
    "ref": ["average", "Cz"],
    "lowpass": ["none", "30", "20"],
    "baseline": ["200", "100"],
    "site": ["PO8", "P8", "PO8P8", "O2"],
    "window": ["110-150", "120-170", "100-200", "140-180"],
    "measure": ["mean", "peak", "adaptive"],
}
KEYS = list(CHOICES)
SITES = {"PO8": ["PO8"], "P8": ["P8"], "PO8P8": ["PO8", "P8"], "O2": ["O2"]}
HALF = 3


def nearest(times, ms):
    return int(np.argmin(np.abs(times * 1000 - ms)))


def wave(cond, names, ref):
    x = avg[cond][:, [ch[n] for n in names]].mean(axis=1)
    return x - avg[cond][:, ch["Cz"]] if ref == "Cz" else x


def measure(x, win, kind):
    j0, j1 = nearest(atimes, win[0]), nearest(atimes, win[1])
    seg = x[:, j0 : j1 + 1]
    if kind == "mean":
        return seg.mean(axis=1)
    ip = j0 + seg.argmin(axis=1)
    if kind == "peak":
        return x[np.arange(len(x)), ip]
    return np.array([x[k, p - HALF : p + HALF + 1].mean() for k, p in enumerate(ip)])


specs, scores = [], []
for ref, lp, bl, site in itertools.product(CHOICES["ref"], CHOICES["lowpass"], CHOICES["baseline"], CHOICES["site"]):
    raw = wave(0, SITES[site], ref) - wave(1, SITES[site], ref)
    filt = raw if lp == "none" else mne.filter.filter_data(
        raw, am["sfreq"], None, float(lp), method="iir",
        iir_params=dict(order=4, ftype="butter", output="sos"), phase="zero", verbose="error")
    b0, b1 = nearest(atimes, -float(bl)), nearest(atimes, 0)
    w = filt - filt[:, b0 : b1 + 1].mean(axis=1, keepdims=True)
    for win, kind in itertools.product(CHOICES["window"], CHOICES["measure"]):
        specs.append(dict(ref=ref, lowpass=lp, baseline=bl, site=site, window=win, measure=kind))
        scores.append(measure(w, [float(v) for v in win.split("-")], kind))
S = np.array(scores)  # specs x subjects
C = S - S.mean(axis=1, keepdims=True)  # the null is true for every path
n = C.shape[1]


# ---------------------------------------------------------------- mulberry32, as in src/lib/dsp/random.ts
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def sign_flips(n_sim, n, seed):
    r = mulberry32(seed)
    return np.array([[-1 if r() < 0.5 else 1 for _ in range(n)] for _ in range(n_sim)])


PLAN = dict(ref="average", lowpass="none", baseline="200", site="PO8", window="110-150", measure="mean")


def allowed(open_keys):
    own = [i for i, s in enumerate(specs) if all(s[k] == PLAN[k] for k in KEYS)]
    rest = [i for i, s in enumerate(specs) if all(k in open_keys or s[k] == PLAN[k] for k in KEYS) and i not in own]
    return own + rest


def flex(open_keys, n_sim, seed):
    paths = allowed(open_keys)
    F = sign_flips(n_sim, n, seed)  # sims x subjects
    X = C[paths]  # paths x subjects
    m = F @ X.T / n  # sims x paths
    ss = (X**2).sum(axis=1)
    t = m / np.sqrt((ss - n * m**2) / (n - 1) / n)
    sig = np.abs(t) > stats.t.ppf(0.975, n - 1)
    any_ = sig.any(axis=1)
    return dict(open=sorted(open_keys), n_paths=len(paths), fpr=float(any_.mean()), fpr_single=float(sig[:, 0].mean()),
                mean_hits=float(sig[any_].sum(axis=1).mean()) if any_.any() else 0.0)


cases = [
    ([], 2000, 11),
    (["window"], 2000, 11),
    (["site", "window"], 2000, 11),
    (["site", "window", "measure"], 2000, 11),
    (KEYS, 2000, 11),
    (["ref", "lowpass", "baseline"], 2000, 11),
    (["ref", "lowpass", "baseline"], 1000, 5),
]
first_draws = mulberry32(11)
fixture = {
    "n": n,
    "first_draws_seed11": [first_draws() for _ in range(5)],
    "centered_first_spec": C[0].tolist(),
    "cases": [dict(flex(set(o), ns, sd), n_sim=ns, seed=sd) for o, ns, sd in cases],
}
OUT.write_text(json.dumps(fixture, indent=1))
for c in fixture["cases"]:
    print(c)
