/**
 * Python code for the Bayesian page demos. The browser's JZS Bayes factor
 * (src/lib/dsp/bayesStats.ts) is checked against pingouin.bayesfactor_ttest in
 * data/scripts/make_stats_y_fixtures.py.
 */

const LOAD = `import json
from urllib.request import urlopen
import numpy as np
import pingouin as pg
from scipy import stats, integrate

# Per-participant mean amplitudes of the two conditions (µV), from the ERP CORE authors' scores and
# per-participant averages: data/scripts/make_stats_effects_data.py (the file the demo loads)
effects = {e["id"]: e for e in json.load(urlopen("https://mpcoll.github.io/eeg_encyclopedia/data/stats_effects.json"))["effects"]}`;

export function bayesRealCode(p: { id: string; label: string; r: number; rope: number; n: number }): string {
  return `${LOAD}

e = effects["${p.id}"]  # ${p.label}
d = (np.array(e["x1"]) - np.array(e["x2"]))[:${p.n}]
n = d.size
t, pval = stats.ttest_1samp(d, 0)
R = ${p.r.toFixed(2)}    # Cauchy prior width on delta
ROPE = ${p.rope.toFixed(2)}
bf10 = pg.bayesfactor_ttest(t, n, r=R)   # JZS Bayes factor (Rouder et al., 2009)
print(f"t({n - 1}) = {t:.3f}, p = {pval:.2g}, BF10 = {bf10:.4g}, BF01 = {1 / bf10:.4g}")

# Posterior of delta: likelihood = noncentral t density of the observed t, prior = Cauchy(0, R)
grid = np.linspace(t / np.sqrt(n) - 3, t / np.sqrt(n) + 3, 4001)
post = stats.nct.pdf(t, n - 1, grid * np.sqrt(n)) * stats.cauchy.pdf(grid, 0, R)
post /= integrate.trapezoid(post, grid)
cdf = integrate.cumulative_trapezoid(post, grid, initial=0)
lo, med, hi = np.interp([0.025, 0.5, 0.975], cdf, grid)
in_rope = np.abs(grid) < ROPE
print(f"delta: median {med:.2f}, 95% CrI [{lo:.2f}, {hi:.2f}], "
      f"P(|delta| < ROPE) = {integrate.trapezoid(post[in_rope], grid[in_rope]):.2f}")

# Sensitivity of the Bayes factor to the prior width
for r in (0.2, 0.5, 0.707, 1.0, 1.414, 2.0):
    print(f"r = {r}: BF10 = {pg.bayesfactor_ttest(t, n, r=r):.4g}")`;
}

export function bayesSeqCode(p: { id: string; label: string; delta: number; nMax: number }): string {
  return `${LOAD}

# Bayes factor and p-value as participants are added (file order)
e = effects["${p.id}"]  # ${p.label}
d = np.array(e["x1"]) - np.array(e["x2"])
for n in range(3, d.size + 1):
    t, pval = stats.ttest_1samp(d[:n], 0)
    print(n, f"BF10 = {pg.bayesfactor_ttest(t, n):.3g}", f"p = {pval:.3g}")

# Sequential designs, simulated: look after every participant from n = 10 to N_MAX
rng = np.random.default_rng(1)
DELTA, N_MAX, N_SIM = ${p.delta.toFixed(2)}, ${p.nMax}, 1000
p_stop = bf_h1 = bf_h0 = 0
for _ in range(N_SIM):
    x = rng.normal(DELTA, 1, N_MAX)
    p_done = bf_done = False
    for n in range(10, N_MAX + 1):
        t, pval = stats.ttest_1samp(x[:n], 0)
        if not p_done and pval < 0.05:
            p_stop, p_done = p_stop + 1, True
        if not bf_done:
            bf = pg.bayesfactor_ttest(t, n)
            if bf >= 10:
                bf_h1, bf_done = bf_h1 + 1, True
            elif bf <= 1 / 10:
                bf_h0, bf_done = bf_h0 + 1, True
        if p_done and bf_done:
            break
print(f"p < .05 at some look: {p_stop / N_SIM:.1%}; BF10 >= 10: {bf_h1 / N_SIM:.1%}; BF10 <= 1/10: {bf_h0 / N_SIM:.1%}")`;
}
