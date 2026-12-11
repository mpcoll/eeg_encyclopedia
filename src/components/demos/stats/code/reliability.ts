/**
 * Python code for the reliability page, built from each demo's controls. Mirrors
 * src/lib/dsp/reliability.ts (checked against numpy and pingouin in
 * data/scripts/make_stats_z_fixtures.py).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';

/** RLRealData: SME and split-half reliability of N170 mean amplitudes (PO8, 110–150 ms). */
export function reliabilityRealCode(p: { subjects: number[]; nTrials: number | null; nSplits: number }): string {
  return `${erpcoreLoader('N170', p.subjects)}

SUBJECTS = [${p.subjects.join(', ')}]
N_TRIALS = ${p.nTrials ?? 'None'}  # accepted trials per condition and participant (None: all)
N_SPLITS = ${p.nSplits}
rng = np.random.default_rng(1)

# Single-trial mean amplitude at PO8, 110-150 ms, for the accepted trials of each condition
amps = []
for s in SUBJECTS:
    epochs, bins, flagged = load_erpcore("N170", s)
    epochs.apply_baseline((-0.2, 0.0))
    x = epochs.get_data(picks="PO8", tmin=0.110, tmax=0.150)[:, 0].mean(axis=1) * 1e6  # µV per trial
    rec = {}
    for cond, b in (("faces", 1), ("cars", 2)):
        keep = np.array([b in bb for bb in bins]) & ~flagged
        v = x[keep]
        if N_TRIALS is not None:
            v = rng.choice(v, N_TRIALS, replace=False)
        rec[cond] = v
    amps.append(rec)


def sme(v):
    """Analytic SME of a mean amplitude: SD of the single-trial values / sqrt(N)."""
    return v.std(ddof=1) / np.sqrt(v.size)


def split_half(score, n_splits=N_SPLITS):
    """Permutation split-half: random halves of each participant's trials, Spearman-Brown corrected."""
    out = []
    for _ in range(n_splits):
        h = []
        for a in amps:
            halves = {}
            for c, v in a.items():
                p = rng.permutation(v.size)
                k = v.size // 2
                halves[c] = (v[p[:k]].mean(), v[p[k : 2 * k]].mean())
            h.append(score(halves))
        h = np.array(h)
        r = np.corrcoef(h[:, 0], h[:, 1])[0, 1]
        out.append(2 * r / (1 + r))
    out = np.array(out)
    return out.mean(), np.percentile(out, [2.5, 97.5])


scores = {
    "faces": (lambda a: a["faces"].mean(), lambda a: sme(a["faces"]), lambda h: h["faces"]),
    "cars": (lambda a: a["cars"].mean(), lambda a: sme(a["cars"]), lambda h: h["cars"]),
    "faces - cars": (lambda a: a["faces"].mean() - a["cars"].mean(),
                     lambda a: np.hypot(sme(a["faces"]), sme(a["cars"])),
                     lambda h: np.subtract(h["faces"], h["cars"])),
}
for name, (score, sme_of, half) in scores.items():
    obs = np.array([score(a) for a in amps])
    smes = np.array([sme_of(a) for a in amps])
    rel_sme = 1 - np.mean(smes**2) / obs.var(ddof=1)  # share of variance that is not measurement error
    est, (lo, hi) = split_half(half)
    print(f"{name:13s} mean {obs.mean():6.2f} ± {obs.std(ddof=1):.2f} µV  RMS(SME) {np.sqrt(np.mean(smes**2)):.2f}"
          f"  1 - MS(SME)/var {rel_sme:.2f}  split-half {est:.2f} [{lo:.2f}, {hi:.2f}]")`;
}

/** RLAttenuation: how unreliable scores attenuate a brain–behaviour correlation. */
export function attenuationCode(p: { rTrue: number; relX: number; relY: number; n: number; nStudies: number }): string {
  return `import numpy as np
from scipy import stats

R_TRUE, REL_EEG, REL_Q, N, N_STUDIES = ${p.rTrue}, ${p.relX}, ${p.relY}, ${p.n}, ${p.nStudies}
rng = np.random.default_rng(0)

r_obs, p_obs = [], []
for _ in range(N_STUDIES):
    # true scores with correlation R_TRUE, then measurement error that sets each reliability
    t = rng.multivariate_normal([0, 0], [[1, R_TRUE], [R_TRUE, 1]], size=N)
    eeg = np.sqrt(REL_EEG) * t[:, 0] + np.sqrt(1 - REL_EEG) * rng.standard_normal(N)
    q = np.sqrt(REL_Q) * t[:, 1] + np.sqrt(1 - REL_Q) * rng.standard_normal(N)
    r, p = stats.pearsonr(eeg, q)
    r_obs.append(r)
    p_obs.append(p)
r_obs, p_obs = np.array(r_obs), np.array(p_obs)
sig = p_obs < 0.05
print(f"expected observed r = {R_TRUE * np.sqrt(REL_EEG * REL_Q):.3f}; mean observed r = {r_obs.mean():.3f}")
print(f"significant: {sig.mean():.0%}; mean r of the significant studies = {r_obs[sig].mean():.3f}")
print(f"disattenuated mean r = {r_obs.mean() / np.sqrt(REL_EEG * REL_Q):.3f}")`;
}

/** RLIcc: test–retest ICCs with pingouin. */
export function iccCode(p: { n: number; errSd: number; shift: number; seed: number }): string {
  return `import numpy as np
import pandas as pd
import pingouin as pg

N, ERROR_SD, SHIFT = ${p.n}, ${p.errSd}, ${p.shift}  # true-score SD = 1
rng = np.random.default_rng(${p.seed})
true = rng.standard_normal(N)
s1 = true + ERROR_SD * rng.standard_normal(N)
s2 = true + SHIFT + ERROR_SD * rng.standard_normal(N)  # session 2: everyone shifted by SHIFT

df = pd.DataFrame({"subject": np.tile(np.arange(N), 2), "session": np.repeat([1, 2], N),
                   "score": np.concatenate([s1, s2])})
icc = pg.intraclass_corr(df, targets="subject", raters="session", ratings="score")
print(icc[["Type", "Description", "ICC", "CI95"]])  # ICC(A,1) = ICC(2,1), ICC(C,1) = ICC(3,1)
print("Pearson r =", round(np.corrcoef(s1, s2)[0, 1], 3))
print("population reliability = 1 / (1 + ERROR_SD**2) =", round(1 / (1 + ERROR_SD**2), 3))`;
}
