"""Test fixtures for src/lib/dsp/trf.ts and src/lib/dsp/mixedModel.ts.

TRF part: small synthetic stimulus/response trials (generated here with NumPy and stored in the
fixture), fitted with mTRFpy (package ``mtrf``): leave-one-trial-out cross-validated r for several
regularization values, forward weights, a backward model and its Haufe forward transform.

Single-trial part: the ERP CORE P3 trials shipped in public/data/erpcore_p3_trials.{json,bin}
(rare and frequent letters at Pz, with response times), the design used by the demos
(src/components/demos/glm/stData.ts), per-participant OLS, group summaries (mean and 20% trimmed
mean with Yuen's standard error) and a linear mixed model fitted with statsmodels MixedLM (REML,
L-BFGS: statsmodels' default BFGS stops early on these data).

Run with a Python that has numpy, scipy, pandas, statsmodels and mtrf:
    python data/scripts/make_single_trial_trf_fixtures.py
Writes src/lib/dsp/__tests__/fixtures/single_trial_trf.json.
"""
import json
import warnings
from pathlib import Path

import mtrf
import mtrf.stats
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/lib/dsp/__tests__/fixtures/single_trial_trf.json"


def trf_part():
    rng = np.random.default_rng(7)
    fs, n, n_trials = 64, 640, 4
    kern_t = np.arange(0, 26) / fs
    kern = np.exp(-0.5 * ((kern_t - 0.1) / 0.03) ** 2) - 0.5 * np.exp(-0.5 * ((kern_t - 0.2) / 0.04) ** 2)
    stim, resp = [], []
    for _ in range(n_trials):
        s = np.convolve(rng.standard_normal(n), np.ones(6) / 6, mode="same")
        r1 = np.convolve(s, kern)[:n]
        y = np.c_[r1 + 0.8 * rng.standard_normal(n), 0.5 * r1 + rng.standard_normal(n), rng.standard_normal(n)]
        stim.append(s[:, None])
        resp.append(y)
    lambdas = [0.01, 1.0, 100.0]
    tmin, tmax = -0.1, 0.3
    fwd = mtrf.TRF(direction=1)
    cv = fwd.train(stim, resp, fs, tmin, tmax, lambdas, k=-1, verbose=False)
    nested_r, nested_lambda = mtrf.stats.nested_crossval(mtrf.TRF(direction=1), stim, resp, fs, tmin, tmax, lambdas, k=-1, verbose=False)
    fwd1 = mtrf.TRF(direction=1)
    fwd1.train(stim, resp, fs, tmin, tmax, 1.0)
    bwd = mtrf.TRF(direction=-1)
    bwd.train(stim, resp, fs, 0.0, 0.25, 1.0)
    pred, r_bwd = bwd.predict(stimulus=stim, response=resp)
    fw = bwd.to_forward(resp)
    return {
        "fs": fs,
        "tmin": tmin,
        "tmax": tmax,
        "lambdas": lambdas,
        "stimulus": [s[:, 0].round(10).tolist() for s in stim],
        "response": [[y[:, c].round(10).tolist() for c in range(y.shape[1])] for y in resp],
        "cv_r": np.asarray(cv).tolist(),
        "nested_r": np.asarray(nested_r).ravel().tolist(),
        "nested_lambda": np.asarray(nested_lambda).ravel().tolist(),
        "fwd_bias": np.asarray(fwd1.bias).ravel().tolist(),
        # weights[feature, lag, channel]
        "fwd_weights": np.asarray(fwd1.weights)[0].tolist(),
        "fwd_times": np.asarray(fwd1.times).tolist(),
        "bwd_weights": np.asarray(bwd.weights)[:, :, 0].tolist(),  # [channel][lag]
        "bwd_times": np.asarray(bwd.times).tolist(),
        "bwd_r": float(np.asarray(r_bwd).ravel()[0]),
        "bwd_pred0": np.asarray(pred[0])[:50, 0].tolist(),
        "fwd_pattern": np.asarray(fw.weights)[0].tolist(),  # [lag][channel]
        "fwd_pattern_times": np.asarray(fw.times).tolist(),
    }


def load_p3():
    meta = json.loads((ROOT / "public/data/erpcore_p3_trials.json").read_text())
    ints = np.fromfile(ROOT / "public/data/erpcore_p3_trials.bin", dtype="<i2")
    n_t, o, subs = meta["n_times"], 0, []
    for s in meta["subjects"]:
        d = {"subject": s["subject"]}
        for c in meta["conditions"]:
            info = s[c]
            x = ints[o : o + info["n"] * n_t].reshape(info["n"], n_t) * meta["scale_uv"]
            o += info["n"] * n_t
            d[c] = (x, np.array(info["flagged"], bool), np.array([np.nan if r is None else r for r in info["rt_ms"]]))
        subs.append(d)
    times = meta["tmin"] + np.arange(n_t) / meta["sfreq"]
    return subs, times


def design(s):
    xs, cond, rtc = [], [], []
    for c, code in (("rare", 0.5), ("frequent", -0.5)):
        x, flag, rt = s[c]
        ok = ~flag & np.isfinite(rt)
        xs.append(x[ok])
        cond += [code] * ok.sum()
        rtc += list((rt[ok] - rt[ok].mean()) / 100)
    cond, rtc = np.array(cond), np.array(rtc)
    X = np.c_[np.ones(len(cond)), cond, rtc, cond * rtc]
    return np.vstack(xs), X


def win_mean(x, times, win):
    tm = times * 1000
    i0, i1 = np.argmin(abs(tm - win[0])), np.argmin(abs(tm - win[1]))
    return x[:, i0 : i1 + 1].mean(axis=1)


def yuen(x, g=0.2):
    x = np.sort(np.asarray(x))
    n = len(x)
    k = int(np.floor(g * n))
    tm = x[k : n - k].mean()
    w = np.clip(x, x[k], x[n - k - 1])
    se = w.std(ddof=1) / ((1 - 2 * g) * np.sqrt(n))
    df = n - 2 * k - 1
    tc = stats.t.ppf(0.975, df)
    return {"estimate": tm, "se": se, "df": df, "ci": [tm - tc * se, tm + tc * se]}


def gls_se(df, cov_re, scale):
    """sqrt(diag((Σ XᵀV⁻¹X)⁻¹)) at the estimates, the usual (lme4-style) fixed-effect standard error.
    statsmodels' bse_fe inverts the observed Hessian of all parameters jointly, which differs
    slightly (≈1% here for the RT slope)."""
    A = np.zeros((4, 4))
    for _, d in df.groupby("subj"):
        X = np.c_[np.ones(len(d)), d.cond, d.rtc, d.cond * d.rtc]
        Z = np.c_[np.ones(len(d)), d.rtc]
        V = Z @ cov_re @ Z.T + scale * np.eye(len(d))
        A += X.T @ np.linalg.solve(V, X)
    return np.sqrt(np.diag(np.linalg.inv(A))).tolist()


def single_trial_part():
    subs, times = load_p3()
    t_idx = [int(np.argmin(abs(times * 1000 - ms))) for ms in (300, 500)]
    betas = []  # [subject][time][4]
    for s in subs:
        Y, X = design(s)
        b = np.linalg.lstsq(X, Y, rcond=None)[0]  # 4 × n_times
        betas.append(b[:, t_idx].T)
    betas = np.array(betas)
    rt_300 = betas[:, 0, 2]
    res = stats.ttest_1samp(rt_300, 0)
    tc = stats.t.ppf(0.975, len(rt_300) - 1)
    se = rt_300.std(ddof=1) / np.sqrt(len(rt_300))
    # mixed model: window amplitude ~ cond * rtc, random intercept and rtc slope per participant
    rows = []
    for s in subs:
        Y, X = design(s)
        y = win_mean(Y, times, (250, 350))
        rows += [(s["subject"], c, r, v) for c, r, v in zip(X[:, 1], X[:, 2], y)]
    df = pd.DataFrame(rows, columns=["subj", "cond", "rtc", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm("y ~ cond * rtc", df, groups="subj", re_formula="~rtc").fit(reml=True, method="lbfgs")
        md_ml = smf.mixedlm("y ~ cond * rtc", df, groups="subj", re_formula="~rtc").fit(reml=False, method="lbfgs")
    re = md.random_effects
    first = [re[s["subject"]].values.tolist() for s in subs[:3]]
    # OLS of one participant on the window amplitude, with statsmodels-equivalent standard errors
    Y0, X0 = design(subs[0])
    y0 = win_mean(Y0, times, (250, 350))
    b0, rss = np.linalg.lstsq(X0, y0, rcond=None)[:2]
    s2 = rss[0] / (len(y0) - 4)
    se0 = np.sqrt(np.diag(s2 * np.linalg.inv(X0.T @ X0)))
    return {
        "times_idx": t_idx,
        "subjects": [s["subject"] for s in subs],
        "betas": betas.tolist(),
        "group_mean_rt300": {"estimate": rt_300.mean(), "se": se, "t": float(res.statistic), "ci": [rt_300.mean() - tc * se, rt_300.mean() + tc * se]},
        "group_trimmed_rt300": yuen(rt_300),
        "ols_s0": {"beta": b0.tolist(), "se": se0.tolist()},
        "lmm": {
            "fe": md.fe_params.values.tolist(),
            "bse": md.bse_fe.values.tolist(),
            "gls_se": gls_se(df, md.cov_re.values, md.scale),
            "cov_re": md.cov_re.values.tolist(),
            "scale": float(md.scale),
            "re_first3": first,
            "converged": bool(md.converged),
        },
        "lmm_ml": {"fe": md_ml.fe_params.values.tolist(), "bse": md_ml.bse_fe.values.tolist(), "gls_se": gls_se(df, md_ml.cov_re.values, md_ml.scale), "cov_re": md_ml.cov_re.values.tolist(), "scale": float(md_ml.scale)},
    }


def main():
    out = {"trf": trf_part(), "single_trial": single_trial_part()}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
