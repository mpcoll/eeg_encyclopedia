"""Reference values for the toy family of z-tests on statistics/fdr-bonferroni (src/lib/dsp/fdrToy.ts).

Draws the same z statistics as the browser (a port of the mulberry32 generator and Box-Muller
transform of src/lib/dsp/random.ts), computes two-sided p-values with scipy and applies statsmodels'
multipletests (bonferroni, holm, fdr_bh, fdr_by), then the familywise error rate, false discovery
rate and power over a run of simulated experiments. Writes
src/lib/dsp/__tests__/fixtures/fdr_toy.json, checked by fdrToy.test.ts.

Run from the repository root with numpy, scipy and statsmodels installed:
    python data/scripts/make_fdr_toy_fixtures.py
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "fdr_toy.json"
PROCS = ["none", "bonferroni", "holm", "fdr_bh", "fdr_by"]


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


def gaussian(rand):
    spare = None

    def g():
        nonlocal spare
        if spare is not None:
            s, spare = spare, None
            return s
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = math.sqrt(-2 * math.log(u))
        spare = r * math.sin(2 * math.pi * v)
        return r * math.cos(2 * math.pi * v)

    return g


def draw_z(m, k, delta, g):
    return np.array([(delta if i < k else 0.0) + g() for i in range(m)])


def p_two_sided(z):
    return np.minimum(1.0, 2 * stats.norm.sf(np.abs(z)))


def reject(p, proc, alpha):
    if proc == "none":
        return p <= alpha
    return multipletests(p, alpha=alpha, method=proc)[0]


def experiment_case(m, k, delta, seed, alpha):
    z = draw_z(m, k, delta, gaussian(mulberry32(seed)))
    p = p_two_sided(z)
    is_true = np.arange(m) < k
    out = dict(m=m, k=k, delta=delta, seed=seed, alpha=alpha, z=z.tolist(), p=p.tolist(), outcomes={})
    for q in PROCS:
        r = reject(p, q, alpha)
        out["outcomes"][q] = dict(R=int(r.sum()), V=int((r & ~is_true).sum()))
    return out


def rates_case(m, k, delta, n_exp, alpha, seed):
    g = gaussian(mulberry32(seed))
    is_true = np.arange(m) < k
    acc = {q: dict(fwer=0.0, fdr=0.0, power=0.0, meanR=0.0) for q in PROCS}
    for _ in range(n_exp):
        p = p_two_sided(draw_z(m, k, delta, g))
        for q in PROCS:
            r = reject(p, q, alpha)
            R, V = int(r.sum()), int((r & ~is_true).sum())
            a = acc[q]
            a["fwer"] += V > 0
            a["fdr"] += V / R if R else 0.0
            a["power"] += (R - V) / k if k else 0.0
            a["meanR"] += R
    for q in PROCS:
        a = acc[q]
        for key in a:
            a[key] /= n_exp
        if not k:
            a["power"] = None
    return dict(m=m, k=k, delta=delta, n_exp=n_exp, alpha=alpha, seed=seed, rates=acc)


def main():
    out = dict(
        experiments=[
            experiment_case(100, 20, 3.0, 1, 0.05),
            experiment_case(100, 0, 3.0, 2, 0.05),
            experiment_case(1000, 300, 2.5, 3, 0.05),
            experiment_case(20, 10, 4.0, 4, 0.01),
        ],
        rates=[
            rates_case(100, 20, 3.0, 400, 0.05, 11),
            rates_case(100, 0, 3.0, 400, 0.05, 12),
            rates_case(200, 100, 2.0, 200, 0.05, 13),
        ],
    )
    for r in out["rates"]:
        print(r["m"], r["k"], r["delta"], {q: {k: (round(v, 3) if v is not None else None) for k, v in a.items()} for q, a in r["rates"].items()})
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
