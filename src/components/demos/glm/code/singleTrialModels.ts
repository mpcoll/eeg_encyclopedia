/**
 * Python (MNE + NumPy / statsmodels) equivalents of the single-trial-models demos. They rebuild the
 * demo file from the authors' ERP CORE P3 epochs (Pz, 128 Hz, rare and frequent letters, response
 * times) and run the same models. Checked on the cached participants against the browser numbers.
 */
import { erpcoreLoader } from '../../erp/code/erpcore';

const P3_TRIALS = `
SFREQ = 128.0  # as the demo file


def p3_trials(subject):
    """Non-flagged rare and frequent trials at Pz with a response inside the epoch.

    Returns x (trials × times, µV), cond (+0.5 rare, -0.5 frequent), rt (ms), rtc (RT centred
    within condition, per 100 ms) and the time axis (s). Rare trials first, in recording order.
    """
    epochs, bins, flagged = load_erpcore("P3", subject)
    eeg = loadmat(next(Path(pooch.os_cache("erpcore")).glob(f"{subject}_P3_*.set")),
                  squeeze_me=True, struct_as_record=False)["EEG"]
    # response time: the first event after the stimulus within the epoch
    rt = np.array([next((l for l in np.atleast_1d(e.eventlatency).astype(float) if l > 0), np.nan)
                   for e in eeg.epoch]).round(1)
    x = epochs.copy().apply_baseline(BASELINE["P3"]).get_data(picks="Pz")[:, 0] * 1e6
    x = mne.filter.resample(x, down=256 / SFREQ, npad="auto")
    t = epochs.tmin + np.arange(x.shape[1]) / SFREQ
    keep_t = (t >= -0.2 - 1e-9) & (t <= 0.8 + 1e-9)
    xs, cond, rts, rtc = [], [], [], []
    for erplab_bin, code in ((1, 0.5), (2, -0.5)):  # ERPLAB bins: 1 = rare, 2 = frequent
        sel = np.array([erplab_bin in b for b in bins]) & ~flagged & np.isfinite(rt)
        xs.append(x[sel][:, keep_t])
        cond += [code] * sel.sum()
        rts.append(rt[sel])
        rtc.append((rt[sel] - rt[sel].mean()) / 100)
    return np.vstack(xs), np.array(cond), np.concatenate(rts), np.concatenate(rtc), t[keep_t]


def mean_in(y, times_ms, win):  # samples nearest to the window edges, inclusive
    i0, i1 = (np.argmin(abs(times_ms - w)) for w in win)
    return y[..., i0 : i1 + 1].mean(axis=-1)
`;

export type PyModel = 'cond' | 'cond+rt' | 'cond*rt';

const DESIGN: Record<PyModel, string> = {
  cond: 'np.c_[np.ones_like(cond), cond]',
  'cond+rt': 'np.c_[np.ones_like(cond), cond, rtc]',
  'cond*rt': 'np.c_[np.ones_like(cond), cond, rtc, cond * rtc]',
};

const YUEN = `

def trimmed_t(b, gamma=0.2):
    """20% trimmed mean, its standard error (Tukey-McLaughlin, from the winsorized variance) and df."""
    n = b.shape[0]
    g = int(np.floor(gamma * n))
    s = np.sort(b, axis=0)
    w = np.clip(b, s[g], s[n - g - 1])
    se = w.std(axis=0, ddof=1) / ((1 - 2 * gamma) * np.sqrt(n))
    return stats.trim_mean(b, gamma, axis=0), se, n - 2 * g - 1
`;

export function twoStageCode(p: { subjects: number[]; model: PyModel; term: number; termName: string; trimmed: boolean }): string {
  return `${erpcoreLoader('P3', p.subjects)}
from scipy import stats
${P3_TRIALS}${p.trimmed ? YUEN : ''}
SUBJECTS = [${p.subjects.join(', ')}]

# first level: one regression per participant and time point (lstsq solves all time points at once)
betas = []
for subject in SUBJECTS:  # downloads about 8 MB per participant
    x, cond, rt, rtc, t = p3_trials(subject)
    X = ${DESIGN[p.model]}
    b, *_ = np.linalg.lstsq(X, x, rcond=None)  # predictors × times
    betas.append(b)
betas = np.array(betas)  # participants × predictors × times
t_ms = t * 1000

# second level: the ${p.termName} coefficient across participants, at every time point
b = betas[:, ${p.term}]
${
  p.trimmed
    ? `est, se, df = trimmed_t(b)`
    : `est, se, df = b.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(len(b)), len(b) - 1`
}
tval = est / se
lo, hi = est - stats.t.ppf(0.975, df) * se, est + stats.t.ppf(0.975, df) * se
k = np.argmax(abs(tval))
print(f"largest |t|: t({df}) = {tval[k]:.2f} at {t_ms[k]:.0f} ms, "
      f"estimate {est[k]:.2f} µV [{lo[k]:.2f}, {hi[k]:.2f}]")
for w in [(250, 350), (300, 600), (500, 700)]:
    m = mean_in(b, t_ms, w)  # per-participant window means of the coefficient
    print(f"{w[0]}-{w[1]} ms: mean {m.mean():.2f} µV, t({len(m) - 1}) = {stats.ttest_1samp(m, 0).statistic:.2f}")
`;
}

export function poolingCode(p: { subjects: number[]; win: [number, number] }): string {
  return `${erpcoreLoader('P3', p.subjects)}
import pandas as pd
import statsmodels.formula.api as smf
${P3_TRIALS}
SUBJECTS = [${p.subjects.join(', ')}]
WIN = (${p.win[0]}, ${p.win[1]})  # ms

rows = []
for subject in SUBJECTS:  # downloads about 8 MB per participant
    x, cond, rt, rtc, t = p3_trials(subject)
    y = mean_in(x, t * 1000, WIN)  # one amplitude per trial
    rows.append(pd.DataFrame({"subject": subject, "cond": cond, "rtc": rtc, "y": y}))
df = pd.concat(rows, ignore_index=True)

# the RT slope ("rtc") is the average of the rare and frequent slopes (condition coded ±0.5)
# no pooling: one regression per participant, then the mean of the slopes (two-stage)
slopes = np.array([smf.ols("y ~ cond * rtc", d).fit().params["rtc"] for _, d in df.groupby("subject", sort=False)])
print(f"two-stage RT slope: {slopes.mean():.3f} µV per 100 ms, SE {slopes.std(ddof=1) / np.sqrt(len(slopes)):.3f}")

# complete pooling: one regression on all trials, ignoring who produced them (SE too small)
pooled = smf.ols("y ~ cond * rtc", df).fit()
print(f"complete pooling: {pooled.params['rtc']:.3f}, naive SE {pooled.bse['rtc']:.3f}")

# partial pooling: random intercept and random RT slope per participant (REML).
# statsmodels' default optimizer (BFGS) stops early on these data: use L-BFGS and check convergence.
lmm = smf.mixedlm("y ~ cond * rtc", df, groups="subject", re_formula="~rtc").fit(reml=True, method="lbfgs")
assert lmm.converged
print(lmm.summary())
blup = lmm.params["rtc"] + np.array([lmm.random_effects[s]["rtc"] for s in SUBJECTS])
# bse_fe inverts the observed Hessian of all parameters jointly; the demo reports the usual
# sqrt(diag((sum X'V^-1 X)^-1)) (as lme4), which is about 0.5% smaller here with all 34 participants.
print(f"mixed model: {lmm.fe_params['rtc']:.3f}, SE {lmm.bse_fe['rtc']:.3f}; "
      f"slope SD across participants {np.sqrt(lmm.cov_re.loc['rtc', 'rtc']):.2f}")
print("shrunken (BLUP) slopes:", np.round(blup, 2))
`;
}

export function kutasCode(p: { subjects: number[]; nBins: number }): string {
  return `${erpcoreLoader('P3', p.subjects)}
${P3_TRIALS}
SUBJECTS = [${p.subjects.join(', ')}]
N_BINS = ${p.nBins}

xs, rts = [], []
for subject in SUBJECTS:  # downloads about 8 MB per participant
    x, cond, rt, rtc, t = p3_trials(subject)
    xs.append(x[cond > 0])  # rare trials only
    rts.append(rt[cond > 0])
x, rt = np.vstack(xs), np.concatenate(rts)
order = np.argsort(rt, kind="stable")
x, rt = x[order], rt[order]
t_ms = t * 1000

# ERP image: trials sorted by RT, smoothed over neighbouring trials
#   import matplotlib.pyplot as plt
#   from scipy.ndimage import uniform_filter1d
#   plt.imshow(uniform_filter1d(x, 40, axis=0), aspect="auto", origin="lower", cmap="RdBu_r",
#              extent=[t_ms[0], t_ms[-1], 0, len(x)]); plt.plot(rt, np.arange(len(x)) + 0.5, "k")

# averages of RT bins: P3 peak latency (200-700 ms) against median RT
win = (t_ms >= 200) & (t_ms <= 700)
for idx in np.array_split(np.arange(len(rt)), N_BINS):
    avg = x[idx].mean(axis=0)
    k = np.argmax(avg[win])
    print(f"median RT {np.median(rt[idx]):4.0f} ms: P3 peak {avg[win][k]:5.2f} µV at {t_ms[win][k]:.0f} ms")
`;
}
