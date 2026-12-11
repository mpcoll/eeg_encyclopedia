/**
 * Python code for the small-studies page, built from the demo's controls. Mirrors
 * src/lib/dsp/smallStudies.ts (design analysis checked against scipy in
 * data/scripts/make_stats_z_fixtures.py).
 */
export function funnelCode(p: { d: number; count: number; nMin: number; nMax: number; seed: number }): string {
  return `import numpy as np
from scipy import stats

D_TRUE, N_STUDIES, N_MIN, N_MAX = ${p.d}, ${p.count}, ${p.nMin}, ${p.nMax}
rng = np.random.default_rng(${p.seed})


def design(D, s, alpha=0.05):
    """Power, type S and type M (exaggeration ratio) for an estimate ~ N(D, s^2) (Gelman & Carlin, 2014)."""
    z = stats.norm.ppf(1 - alpha / 2)
    mu = D / s
    p_hi, p_lo = stats.norm.sf(z - mu), stats.norm.cdf(-z - mu)
    power = p_hi + p_lo
    e_abs = mu * p_hi + stats.norm.pdf(z - mu) + stats.norm.pdf(z + mu) - mu * p_lo  # E|Z| beyond +-z
    return power, p_lo / power, e_abs / (power * mu)


# A literature of two-group studies, n per group spread log-uniformly between N_MIN and N_MAX
studies = []
for _ in range(N_STUDIES):
    n = int(round(np.exp(rng.uniform(np.log(N_MIN), np.log(N_MAX)))))
    a, b = rng.standard_normal(n) + D_TRUE, rng.standard_normal(n)
    t, p = stats.ttest_ind(a, b)
    d = t * np.sqrt(2 / n)  # Cohen's d with the pooled SD
    se = np.sqrt(2 / n + d**2 / (4 * n))
    studies.append((n, d, p, se))
n, d, p, se = map(np.array, zip(*studies))
sig = p < 0.05


def fixed_effect(d, se):
    w = 1 / se**2
    return np.sum(w * d) / np.sum(w)


print(f"significant: {sig.mean():.0%} ({np.sum(sig & (d < 0))} with the wrong sign)")
print(f"meta-analysis of all studies:         d = {fixed_effect(d, se):.3f}")
print(f"meta-analysis of significant studies: d = {fixed_effect(d[sig], se[sig]):.3f}  (true {D_TRUE})")
# Egger's test: regress d / se on 1 / se; an intercept far from 0 means an asymmetric funnel
egger = stats.linregress(1 / se[sig], d[sig] / se[sig])
t_int = egger.intercept / egger.intercept_stderr
print(f"Egger intercept (significant only): {egger.intercept:.2f}, p = {2 * stats.t.sf(abs(t_int), sig.sum() - 2):.3g}")
for n_group in (10, 20, 50, 100, 200):
    power, type_s, type_m = design(D_TRUE, np.sqrt(2 / n_group))
    print(f"n = {n_group:3d} per group: power {power:.2f}, type S {type_s:.3f}, type M {type_m:.2f}")`;
}
