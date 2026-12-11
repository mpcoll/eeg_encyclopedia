/**
 * Python code for the mixed-models page demos. The browser fits (src/lib/dsp/crossedLmm.ts) are
 * checked against statsmodels MixedLM in data/scripts/make_stats_y_fixtures.py.
 */

const LOAD_ITEMS = `import json
from urllib.request import urlopen
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# Single-trial N170 amplitudes (PO8, 110-150 ms) with the image shown on each trial, made from the
# ERP CORE epochs by data/scripts/make_mixed_models_data.py (the file the demo loads)
meta = json.load(urlopen("https://mpcoll.github.io/eeg_encyclopedia/data/mm_n170_items.json"))
df = pd.DataFrame(meta["rows"], columns=meta["columns"])  # s, item, amp, pos
df["c"] = np.where(df["item"] >= 40, 0.5, -0.5)           # cars +0.5, faces -0.5
df["g"] = 1                                               # one group: crossed effects as variance components`;

export function mmItemsCode(): string {
  return `${LOAD_ITEMS}

# By participant (F1) and by image (F2)
f1 = df.groupby(["s", "c"])["amp"].mean().unstack()
print("F1:", stats.ttest_rel(f1[0.5], f1[-0.5]))
f2 = df.groupby("item")["amp"].mean()
print("F2:", stats.ttest_ind(f2[f2.index >= 40], f2[f2.index < 40]))

# Mixed models with independent variance components. Participants only: group by participant.
# Crossed participants and images: one group, every effect a variance component.
models = {
    "(1 | participant)": dict(groups="s"),
    "(1 + cond || participant)": dict(groups="s", re_formula="1", vc_formula={"sc": "0 + c"}),
    "(1 + cond || participant) + (1 | image)": dict(
        groups="g", re_formula="0", vc_formula={"s": "0 + C(s)", "sc": "0 + C(s):c", "i": "0 + C(item)"}),
}
for name, kw in models.items():
    fit = smf.mixedlm("amp ~ c", df, **kw).fit(reml=True)
    # likelihood-ratio test of the condition effect: ML fits with and without it
    ml1 = smf.mixedlm("amp ~ c", df, **kw).fit(reml=False)
    ml0 = smf.mixedlm("amp ~ 1", df, **kw).fit(reml=False)
    chi2 = 2 * (ml1.llf - ml0.llf)
    sds = {"re": np.sqrt(np.diag(fit.cov_re)).round(2), "vc": np.sqrt(fit.vcomp).round(2)}
    print(name, "beta = %.3f, SE = %.2f" % (fit.fe_params["c"], fit.bse_fe["c"]),
          "chi2(1) = %.2f, p = %.1e" % (chi2, stats.chi2.sf(chi2, 1)), sds, "resid %.2f" % np.sqrt(fit.scale))

# The same models in R (lme4 + lmerTest):
#   lmer(amp ~ c + (1 + c || s) + (1 | item), data = df, REML = TRUE)
#   anova(m0, m1)   # likelihood-ratio test with REML = FALSE fits`;
}

export function mmFalsePosCode(p: { nSubj: number; nItems: number; sdItem: number; sdSlope: number }): string {
  return `import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

rng = np.random.default_rng(1)
N, M = ${p.nSubj}, ${p.nItems}          # participants, images per condition
SD_ITEM, SD_SLOPE = ${p.sdItem}, ${p.sdSlope}
SD_INTERCEPT, SD_RESID = 3.0, 6.0


def simulate():
    """One experiment with no true condition effect: every participant sees every image once."""
    s, item = np.meshgrid(np.arange(N), np.arange(2 * M), indexing="ij")
    s, item = s.ravel(), item.ravel()
    c = np.where(item < M, -0.5, 0.5)
    b_item = rng.normal(0, SD_ITEM, 2 * M)
    b0, b1 = rng.normal(0, SD_INTERCEPT, N), rng.normal(0, SD_SLOPE, N)
    amp = b0[s] + b1[s] * c + b_item[item] + rng.normal(0, SD_RESID, s.size)
    return pd.DataFrame({"s": s, "item": item, "c": c, "amp": amp, "g": 1})


def lrt(df, vc):
    ml1 = smf.mixedlm("amp ~ c", df, groups="g", vc_formula=vc, re_formula="0").fit(reml=False, method="lbfgs")
    ml0 = smf.mixedlm("amp ~ 1", df, groups="g", vc_formula=vc, re_formula="0").fit(reml=False, method="lbfgs")
    return stats.chi2.sf(2 * (ml1.llf - ml0.llf), 1)


df = simulate()
cell = df.groupby(["s", "c"])["amp"].mean().unstack()
p = {
    "F1 paired t": stats.ttest_rel(cell[0.5], cell[-0.5]).pvalue,
    "(1 | participant)": lrt(df, {"s": "0 + C(s)"}),
    "(1 + c || participant)": lrt(df, {"s": "0 + C(s)", "sc": "0 + C(s):c"}),
    "... + (1 | image)": lrt(df, {"s": "0 + C(s)", "sc": "0 + C(s):c", "i": "0 + C(item)"}),
}
print(p)
# Repeat simulate() and the tests a few hundred times and count p < 0.05 for the false-positive rates
# (slow in statsmodels: lme4 in R, or the demo's own fitter, is much faster for this).`;
}
