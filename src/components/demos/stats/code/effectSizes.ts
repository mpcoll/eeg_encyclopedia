/**
 * Python code for the effect-sizes-and-power page demos. src/lib/dsp/effectSize.ts is checked against
 * SciPy (noncentral t) and statsmodels (TTestPower) in data/scripts/make_stats_y_fixtures.py.
 */

export function esTrialsCode(): string {
  return `import json
from urllib.request import urlopen
import numpy as np
import pandas as pd

# Single-trial N170 amplitudes (PO8, 110-150 ms), from data/scripts/make_mixed_models_data.py
meta = json.load(urlopen("https://mpcoll.github.io/eeg_encyclopedia/data/mm_n170_items.json"))
df = pd.DataFrame(meta["rows"], columns=meta["columns"])
df["car"] = df["item"] >= 40
cells = [[g[g.car == c]["amp"].to_numpy() for c in (False, True)] for _, g in df.groupby("s")]
rng = np.random.default_rng(1)


def d_z(k):
    """faces - cars per participant from k random trials per condition -> mean, SD, d_z"""
    d = np.array([rng.choice(f, k, replace=False).mean() - rng.choice(c, k, replace=False).mean()
                  for f, c in cells])
    return d.mean(), d.std(ddof=1), d.mean() / d.std(ddof=1)


for k in (2, 4, 6, 8, 12, 16, 24, 32, 48):
    m, sd, dz = np.mean([d_z(k) for _ in range(40)], axis=0)
    print(f"k = {k:2d}: mean {m:.2f} uV, SD {sd:.2f}, d_z {dz:.2f}")

# Variance components: trial variance pooled within cells, between-participant variance of the true effect
s2w = sum(((x - x.mean()) ** 2).sum() for f, c in cells for x in (f, c)) / sum(x.size - 1 for f, c in cells for x in (f, c))
d_all = np.array([f.mean() - c.mean() for f, c in cells])
s2b = d_all.var(ddof=1) - s2w * np.mean([1 / f.size + 1 / c.size for f, c in cells])
for k in (8, 48, np.inf):
    print(f"predicted d_z with {k} trials: {d_all.mean() / np.sqrt(s2b + 2 * s2w / k):.2f}")`;
}

export function esPlannerCode(p: { d: number; alpha: number; power: number }): string {
  return `import json
from urllib.request import urlopen
import numpy as np
from scipy import optimize, special, stats
from statsmodels.stats.power import TTestPower

# Sample size of a paired (one-sample) t-test
n = TTestPower().solve_power(effect_size=${p.d.toFixed(2)}, alpha=${p.alpha}, power=${p.power}, alternative="two-sided")
print(f"N = {np.ceil(n):.0f} (exact {n:.2f})")
print("power if the effect is half as large:", TTestPower().power(${(p.d / 2).toFixed(3)}, np.ceil(n), ${p.alpha}))

# ERP CORE effects: d_z, its CI (noncentral t), d_av, Hedges' g_av, d_rm, partial eta squared
effects = json.load(urlopen("https://mpcoll.github.io/eeg_encyclopedia/data/stats_effects.json"))["effects"]  # data/scripts/make_stats_effects_data.py
for e in effects:
    if e["source"] != "authors":
        continue
    x1, x2 = np.array(e["x1"]), np.array(e["x2"])
    d = x1 - x2
    n, df = d.size, d.size - 1
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    dz = d.mean() / d.std(ddof=1)
    dav = d.mean() / ((x1.std(ddof=1) + x2.std(ddof=1)) / 2)
    J = np.exp(special.gammaln(df / 2) - 0.5 * np.log(df / 2) - special.gammaln((df - 1) / 2))
    r = np.corrcoef(x1, x2)[0, 1]
    lo = optimize.brentq(lambda nc: stats.nct.cdf(t, df, nc) - 0.975, t - 6, t + 6) / np.sqrt(n)
    hi = optimize.brentq(lambda nc: stats.nct.cdf(t, df, nc) - 0.025, t - 6, t + 6) / np.sqrt(n)
    ci = stats.t.interval(0.95, df, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
    n_req = TTestPower().solve_power(effect_size=abs(dz), alpha=${p.alpha}, power=${p.power})
    print(f"{e['label']}: {d.mean():.2f} uV [{ci[0]:.2f}, {ci[1]:.2f}], d_z {dz:.2f} [{lo:.2f}, {hi:.2f}], "
          f"d_av {dav:.2f}, g_av {dav * J:.2f}, d_rm {dz * np.sqrt(2 * (1 - r)):.2f}, "
          f"partial eta2 {t**2 / (t**2 + df):.2f}, N = {np.ceil(n_req):.0f}")`;
}
