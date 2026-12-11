"""Fixtures for the mixed-models, Bayesian and effect-size pages (statistics section).

Writes src/lib/dsp/__tests__/fixtures/stats_y.json with
  * statsmodels MixedLM fits (independent variance components) on the real N170 item data
    (public/data/mm_n170_items.json): participant intercept + slope, and crossed with items;
  * a small simulated crossed data set with a dense NumPy reference likelihood (direct GLS on the
    n × n covariance, independent of the lme4 algebra) at fixed θ and at the optimum, ML and REML;
  * pingouin.bayesfactor_ttest over a grid of t, n and prior widths, plus the real ERP CORE
    mean-amplitude effects;
  * scipy noncentral t CDFs and t quantiles;
  * statsmodels TTestPower power and solve_power;
  * paired effect sizes (d_z, d_av, g_av, d_rm, partial η², CIs) of the ERP CORE authors' scores.

Requires numpy, scipy, statsmodels, pingouin.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
import scipy.optimize as so
import scipy.special as sp
import scipy.stats as ss
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestPower

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/lib/dsp/__tests__/fixtures/stats_y.json"
PARADIGMS = ["n170", "mmn", "n2pc", "n400", "p3", "lrp", "ern"]


def mixedlm_fit(df, vc, reml=True):
    md = smf.mixedlm("amp ~ c", df, groups="g", vc_formula=vc, re_formula="0")
    best = None
    for method in (["lbfgs"], ["bfgs"], ["powell", "lbfgs"]):
        try:
            r = md.fit(reml=reml, method=method)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.llf > best.llf:
            best = r
    names = list(best.model.exog_vc.names)
    return {
        "beta": [float(v) for v in best.fe_params],
        "se": [float(v) for v in best.bse_fe],
        "vc_names": names,
        "vc": [float(v) for v in best.vcomp],
        "scale": float(best.scale),
        "llf": float(best.llf),
    }


def n170_fixtures():
    meta = json.loads((ROOT / "public/data/mm_n170_items.json").read_text())
    rows = np.array(meta["rows"], dtype=float)
    df = pd.DataFrame(rows[:, :3], columns=["s", "item", "amp"])
    df["s"] = df["s"].astype(int)
    df["item"] = df["item"].astype(int)
    # cars +0.5, faces −0.5 (items 0–39 are faces)
    df["c"] = np.where(df["item"] >= 40, 0.5, -0.5)
    df["g"] = 1
    slope = {"s": "0 + C(s)", "sc": "0 + C(s):c"}
    crossed = {"i": "0 + C(item)", "s": "0 + C(s)", "sc": "0 + C(s):c"}
    # participant intercept only: statsmodels' grouped form (its one-group variance-component form fails to converge here)
    ri = smf.mixedlm("amp ~ c", df, groups="s").fit(reml=True)
    m1 = smf.mixedlm("amp ~ c", df, groups="s").fit(reml=False)
    m0 = smf.mixedlm("amp ~ 1", df, groups="s").fit(reml=False)
    out = {
        "n": len(df),
        "int_reml": {"beta": [float(v) for v in ri.fe_params], "se": [float(v) for v in ri.bse_fe],
                     "vc": [float(ri.cov_re.values[0, 0])], "scale": float(ri.scale)},
        "int_lrt": {"chi2": float(2 * (m1.llf - m0.llf)), "llf1": float(m1.llf), "llf0": float(m0.llf)},
        "slope_reml": mixedlm_fit(df, slope, True),
        "crossed_reml": mixedlm_fit(df, crossed, True),
        "slope_ml": mixedlm_fit(df, slope, False),
        "crossed_ml": mixedlm_fit(df, crossed, False),
    }
    # by-participant (F1) and by-item (F2) paired / independent t
    f1 = df.groupby(["s", "c"])["amp"].mean().unstack()
    t1 = ss.ttest_rel(f1[0.5], f1[-0.5])
    f2 = df.groupby("item")["amp"].mean()
    t2 = ss.ttest_ind(f2[f2.index >= 40], f2[f2.index < 40])
    out["f1"] = {"t": float(t1.statistic), "p": float(t1.pvalue), "diff": float((f1[0.5] - f1[-0.5]).mean())}
    out["f2"] = {"t": float(t2.statistic), "p": float(t2.pvalue)}
    return out


def dense_deviance(y, X, Zs, theta, reml):
    """−2 log L (or −2 restricted log L) with σ² profiled out, from the dense covariance."""
    n, p = X.shape
    V0 = np.eye(n)
    for Z, th in zip(Zs, theta):
        V0 = V0 + th**2 * Z @ Z.T
    Vi = np.linalg.inv(V0)
    XtViX = X.T @ Vi @ X
    beta = np.linalg.solve(XtViX, X.T @ Vi @ y)
    r = y - X @ beta
    rss = float(r @ Vi @ r)
    _, ld = np.linalg.slogdet(V0)
    nu = n - p if reml else n
    dev = ld + nu * (1 + np.log(2 * np.pi * rss / nu))
    if reml:
        dev += np.linalg.slogdet(XtViX)[1]
    sigma2 = rss / nu
    se = np.sqrt(np.diag(np.linalg.inv(XtViX)) * sigma2)
    return float(dev), beta, sigma2, se


def simulated_fixtures():
    rs = np.random.default_rng(2024)
    nS, nI = 12, 16  # 16 items, 8 per condition, every participant sees every item once
    s = np.repeat(np.arange(nS), nI)
    item = np.tile(np.arange(nI), nS)
    c = np.where(item >= nI // 2, 0.5, -0.5)
    b_s = rs.normal(0, 1.5, nS)
    b_sc = rs.normal(0, 1.0, nS)
    b_i = rs.normal(0, 0.8, nI)
    y = 2 + 0.6 * c + b_s[s] + b_sc[s] * c + b_i[item] + rs.normal(0, 2, len(s))
    n = len(y)
    X = np.column_stack([np.ones(n), c])
    Zs_ = np.eye(nS)[s]
    Zsc = Zs_ * c[:, None]
    Zi = np.eye(nI)[item]
    Zs = [Zs_, Zsc, Zi]
    fixed = [[1.0, 0.5, 0.4], [0.2, 0.0, 1.3]]
    out = {"y": y.tolist(), "s": s.tolist(), "item": item.tolist(), "c": c.tolist(), "fixed_theta": fixed}
    for reml in (True, False):
        key = "reml" if reml else "ml"
        out[f"dev_{key}_fixed"] = [dense_deviance(y, X, Zs, th, reml)[0] for th in fixed]
        best = None
        for x0 in ([1, 1, 1], [0.3, 0.3, 0.3], [0.05, 0.5, 0.2]):
            r = so.minimize(lambda th: dense_deviance(y, X, Zs, np.abs(th), reml)[0], x0, method="Nelder-Mead",
                            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000})
            if best is None or r.fun < best.fun:
                best = r
        th = np.abs(best.x)
        dev, beta, sigma2, se = dense_deviance(y, X, Zs, th, reml)
        out[f"opt_{key}"] = {"theta": th.tolist(), "deviance": dev, "beta": beta.tolist(), "sigma2": sigma2,
                             "se": se.tolist()}
        # intercept-only reduced model for the LRT on c (ML) / variance comparisons
    # ML fit without the fixed effect of c (for the LRT)
    X0 = X[:, :1]
    best = None
    for x0 in ([1, 1, 1], [0.3, 0.3, 0.3]):
        r = so.minimize(lambda th: dense_deviance(y, X0, Zs, np.abs(th), False)[0], x0, method="Nelder-Mead",
                        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    out["opt_ml_null"] = {"deviance": float(best.fun)}
    lr = out["opt_ml"]["deviance"] * -1 + best.fun
    out["lrt"] = {"chi2": float(lr), "p": float(ss.chi2.sf(lr, 1))}
    return out


def authors_scores():
    res = {}
    for p in PARADIGMS:
        m = json.loads((ROOT / f"public/data/erpcore_{p}.json").read_text())
        a = m["authors_scores"]
        par = np.array(a["mean_amp_parents"], dtype=float)  # n × 2
        res[p] = {"x1": par[:, 0].tolist(), "x2": par[:, 1].tolist()}
    return res


def paired_effects(scores):
    out = {}
    for p, v in scores.items():
        x1, x2 = np.array(v["x1"]), np.array(v["x2"])
        d = x1 - x2
        n = len(d)
        df = n - 1
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
        sd1, sd2 = x1.std(ddof=1), x2.std(ddof=1)
        r = np.corrcoef(x1, x2)[0, 1]
        dz = d.mean() / d.std(ddof=1)
        dav = d.mean() / ((sd1 + sd2) / 2)
        J = np.exp(sp.gammaln(df / 2) - 0.5 * np.log(df / 2) - sp.gammaln((df - 1) / 2))
        tc = ss.t.ppf(0.975, df)
        se = d.std(ddof=1) / np.sqrt(n)
        lo = so.brentq(lambda nc: ss.nct.cdf(t, df, nc) - 0.975, t - 6, t + 6)
        hi = so.brentq(lambda nc: ss.nct.cdf(t, df, nc) - 0.025, t - 6, t + 6)
        out[p] = {
            "n": n, "mean": float(d.mean()), "t": float(t), "p": float(2 * ss.t.sf(abs(t), df)), "r": float(r),
            "dz": float(dz), "dav": float(dav), "gav": float(dav * J), "drm": float(dz * np.sqrt(2 * (1 - r))),
            "eta2p": float(t**2 / (t**2 + df)), "ci_mean": [float(d.mean() - tc * se), float(d.mean() + tc * se)],
            "ci_dz": [float(lo / np.sqrt(n)), float(hi / np.sqrt(n))],
            "pg_cohen": float(pg.compute_effsize(x1, x2, paired=True, eftype="cohen")),
            "bf10": float(pg.bayesfactor_ttest(t, n, paired=True)),
            "bf10_r1": float(pg.bayesfactor_ttest(t, n, paired=True, r=1.0)),
            "n80": float(TTestPower().solve_power(effect_size=abs(dz), alpha=0.05, power=0.8)),
            "n90": float(TTestPower().solve_power(effect_size=abs(dz), alpha=0.05, power=0.9)),
        }
    return out


def bayes_grid():
    rows = []
    for t in (0.0, 0.5, 1.2, 2.0, 2.5, 3.5, 6.0, -4.2, 12.0):
        for n in (5, 12, 30, 80):
            for r in (0.5, 0.707, 1.0, 1.414):
                bf = float(pg.bayesfactor_ttest(t, n, r=r))
                rows.append([t, n, r, bf])
    return rows


def nct_grid():
    rows = []
    for t in (-3.0, -0.5, 0.0, 0.7, 1.96, 2.5, 4.0, 9.0):
        for df in (3, 9, 29, 60):
            for nc in (0.0, 0.5, 2.0, 3.5, -1.0, 8.0):
                v = float(ss.nct.cdf(t, df, nc))
                if np.isfinite(v):  # SciPy returns NaN far in the lower tail for large nc
                    rows.append([t, df, nc, v])
    tq = [[p, df, float(ss.t.ppf(p, df))] for p in (0.6, 0.9, 0.975, 0.995) for df in (2, 9, 33, 100)]
    return rows, tq


def power_grid():
    tp = TTestPower()
    power = [[d, n, a, float(tp.power(effect_size=d, nobs=n, alpha=a))]
             for d in (0.2, 0.5, 0.8, 1.2) for n in (8, 20, 40) for a in (0.05, 0.01)]
    solve = [[d, pw, a, float(tp.solve_power(effect_size=d, alpha=a, power=pw))]
             for d in (0.3, 0.5, 1.0, 1.86) for pw in (0.8, 0.9, 0.95) for a in (0.05, 0.005)]
    power = [r for r in power if np.isfinite(r[3])]  # NaN when SciPy's nct lower tail fails
    return power, solve


def main():
    scores = authors_scores()
    nct, tq = nct_grid()
    power, solve = power_grid()
    fx = {
        "n170_lmm": n170_fixtures(),
        "sim_lmm": simulated_fixtures(),
        "bayes_grid": bayes_grid(),
        "nct_cdf": nct,
        "t_ppf": tq,
        "power": power,
        "solve_power": solve,
        "paired": paired_effects(scores),
    }
    OUT.write_text(json.dumps(fx, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
