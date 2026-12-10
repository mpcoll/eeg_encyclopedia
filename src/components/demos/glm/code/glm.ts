/** Python code panels for the mass-univariate GLM and overlap-correction pages. */
import { erpcoreLoader } from '../../erp/code/erpcore';
import type { Coding } from '../../../../lib/dsp/glm';
import type { Model } from '../glmData';

const CODING_PY: Record<Coding, string> = {
  dummy: `X = np.column_stack([rare, 1 - rare])  # dummy (cell means): betas = the two averages
    names = ["rare", "frequent"]`,
  treatment: `X = np.column_stack([np.ones(len(rare)), rare])  # treatment: intercept = frequent, slope = rare - frequent
    names = ["intercept", "rare - frequent"]`,
  effect: `X = np.column_stack([np.ones(len(rare)), np.where(rare == 1, 1.0, -1.0)])  # effect (sum) coding: +1 rare, -1 frequent
    names = ["intercept", "rare (effect)"]`,
};

function modelLines(model: Model, coding: Coding): string {
  if (model === 'cond') return '';
  const rt = `rt_c = (rt - rt.mean()) / 100  # centred, per 100 ms`;
  if (model === 'cond+rt') return `    ${rt}\n    X = np.column_stack([X, rt_c])\n    names = names + ["RT (per 100 ms)"]\n`;
  if (coding === 'dummy')
    return `    ${rt}\n    X = np.column_stack([X, X[:, 0] * rt_c, X[:, 1] * rt_c])  # one RT slope per condition\n    names = names + ["rare x RT", "frequent x RT"]\n`;
  return `    ${rt}\n    X = np.column_stack([X, rt_c, X[:, 1] * rt_c])  # common slope and its change with condition\n    names = names + ["RT (per 100 ms)", names[1] + " x RT"]\n`;
}

/** Regression ERPs on the ERP CORE P3 trials at Pz, per participant, then across participants. */
export function rerpCode(p: { subjects: number[]; model: Model; coding: Coding }): string {
  return `${erpcoreLoader('P3', p.subjects)}
from scipy import stats

SUBJECTS = [${p.subjects.join(', ')}]
SFREQ = 128.0  # as the demo file


def p3_trials(subject):
    """Non-flagged trials at Pz (µV, 128 Hz, -200..800 ms), rare (1) or frequent (0), and RT (ms)."""
    epochs, bins, flagged = load_erpcore("P3", subject)
    eeg = loadmat(next(Path(pooch.os_cache("erpcore")).glob(f"{subject}_P3_*.set")),
                  squeeze_me=True, struct_as_record=False)["EEG"]
    rt = np.array([next((l for l in np.atleast_1d(e.eventlatency).astype(float) if l > 0), np.nan)
                   for e in eeg.epoch]).round(1)  # first event after the stimulus = the response
    x = epochs.copy().apply_baseline(BASELINE["P3"]).get_data(picks="Pz")[:, 0] * 1e6
    x = mne.filter.resample(x, down=256 / SFREQ, npad="auto")
    t = epochs.tmin + np.arange(x.shape[1]) / SFREQ
    keep_t = (t >= -0.2 - 1e-9) & (t <= 0.8 + 1e-9)
    rare = np.array([1 in b for b in bins], float)
    sel = (np.array([(1 in b) or (2 in b) for b in bins]) & ~flagged & np.isfinite(rt))
    return x[sel][:, keep_t], rare[sel], rt[sel], t[keep_t]


betas = []
for subject in SUBJECTS:  # downloads about 8 MB per participant
    y, rare, rt, t = p3_trials(subject)
    ${CODING_PY[p.coding]}
${modelLines(p.model, p.coding)}    info = mne.create_info(["Pz"], SFREQ, "eeg")
    epochs = mne.EpochsArray(y[:, None, :] * 1e-6, info, tmin=t[0], verbose=False)
    lm = mne.stats.linear_regression(epochs, X, names)  # OLS at every time point
    betas.append([lm[n].beta.data[0] * 1e6 for n in names])

betas = np.array(betas)  # participants x predictors x times
mean = betas.mean(axis=0)
tval = stats.ttest_1samp(betas, 0, axis=0).statistic  # second level: t across participants
for j, name in enumerate(names):
    k = np.argmax(abs(mean[j]))
    print(f"{name:>22}: largest mean beta {mean[j, k]:6.2f} at {t[k] * 1000:4.0f} ms, t({len(SUBJECTS) - 1}) = {tval[j, k]:5.2f}")
`;
}

/** Collinearity simulation (NumPy). */
export function collinearCode(p: { r: number; nTrials: number; beta2: number; model: 'both' | 'x1'; seed: number }): string {
  return `import numpy as np

rng = np.random.default_rng(${p.seed})
R, N, BETA2 = ${p.r}, ${p.nTrials}, ${p.beta2}  # predictor correlation, trials, true effect of x2 (µV)
t = np.arange(-0.2, 0.8, 0.01)
effect = 2.0 * np.exp(-((t - 0.3) ** 2) / (2 * 0.06**2))  # x1's true effect: 2 µV at 300 ms

z1, z2 = rng.standard_normal((2, N))
x1 = z1
x2 = R * z1 + np.sqrt(1 - R**2) * z2  # correlated with x1 by R (in the population)
y = np.outer(x1, effect) + np.outer(x2, BETA2 * effect / 2) + 3.0 * rng.standard_normal((N, len(t)))

X = np.column_stack([np.ones(N), x1${p.model === 'both' ? ', x2' : ''}])
beta, rss, *_ = np.linalg.lstsq(X, y, rcond=None)
xtx_inv = np.linalg.inv(X.T @ X)
se = np.sqrt(rss / (N - X.shape[1]))[None, :] * np.sqrt(np.diag(xtx_inv))[:, None]
k = np.argmin(abs(t - 0.3))
print(f"sample r(x1, x2) = {np.corrcoef(x1, x2)[0, 1]:.2f}")
print(f"beta of x1 at 300 ms: {beta[1, k]:.2f} µV (true 2.00), SE {se[1, k]:.2f}")
# NumPy's random draws differ from the browser's, so the numbers differ by sampling noise.
${p.model === 'both' ? 'vif = 1 / (1 - np.corrcoef(x1, x2)[0, 1] ** 2)\nprint(f"VIF = {vif:.1f}: the SE is {np.sqrt(vif):.1f} times what it would be with uncorrelated predictors")\nprint(f"beta of x2 at 300 ms: {beta[2, k]:.2f} µV (true {BETA2:.2f})")' : '# x2 left out: its effect is absorbed by x1 in proportion to their correlation'}
`;
}

/** Simulated overlap: averaging vs deconvolution with MNE's linear_regression_raw. */
export function overlapSimCode(p: { soaMs: number; jitterMs: number; noiseUv: number; nEvents: number; seed: number; baseline: boolean }): string {
  return `import mne
import numpy as np

SF = 100.0
SOA, JITTER, NOISE, N_EVENTS = ${p.soaMs / 1000}, ${p.jitterMs / 1000}, ${p.noiseUv}, ${p.nEvents}
rng = np.random.default_rng(${p.seed})


def true_response(t):  # P1, N1 and a broad positivity, 0-800 ms (µV)
    g = lambda mu, sd, a: a * np.exp(-((t - mu) ** 2) / (2 * sd * sd))
    r = g(0.1, 0.02, 2) + g(0.17, 0.03, -4) + g(0.38, 0.1, 6) - g(0.65, 0.12, 1.5) * (t > 0.3)
    return np.where(t < 0, 0, r)


soas = SOA + (rng.random(N_EVENTS) - 0.5) * JITTER  # uniform jitter around the mean SOA
onsets = int(SF) + np.concatenate([[0], np.cumsum(np.maximum(1, np.round(soas[:-1] * SF)))]).astype(int)
n = onsets[-1] + int(SF * (soas[-1] + 1.0))
lags = np.arange(-20, 81)  # -200..800 ms
truth = true_response(lags / SF)
y = np.zeros(n)
for o in onsets:
    y[o + lags] += truth
ar = np.zeros(n)  # noise: white plus a slow AR(1) part
e = rng.standard_normal(n)
for i in range(1, n):
    ar[i] = 0.95 * ar[i - 1] + np.sqrt(1 - 0.95**2) * e[i]
y += NOISE * (0.6 * rng.standard_normal(n) + 0.8 * ar)

raw = mne.io.RawArray(y[None] * 1e-6, mne.create_info(["sim"], SF, "eeg"), verbose=False)
events = np.column_stack([onsets, np.zeros_like(onsets), np.ones_like(onsets)])
epochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8, baseline=${p.baseline ? '(-0.2, 0)' : 'None'}, preload=True, verbose=False)
average = epochs.average().data[0] * 1e6
rerp = mne.stats.linear_regression_raw(raw, events, dict(stim=1), tmin=-0.2, tmax=0.8)["stim"]
deconvolved = rerp.data[0] * 1e6${p.baseline ? '\ndeconvolved -= deconvolved[:21].mean()  # same baseline, -200..0 ms' : ''}

rms = lambda x: np.sqrt(np.mean((x - truth) ** 2))
print(f"RMS error: average {rms(average):.2f} µV, deconvolution {rms(deconvolved):.2f} µV")
# The random draws differ from the browser's, so the numbers differ a little.
`;
}

/** Real data: deconvolving the ERP CORE P3 at Pz for one participant. */
export function overlapRealCode(p: { subject: number; setUrl: string; fdtUrl: string; rejectPz: number; rejectVeog: number | null }): string {
  const rej = p.rejectVeog === null ? `dict(eeg=${p.rejectPz}e-6)` : `dict(eeg=${p.rejectPz}e-6, eog=${p.rejectVeog}e-6)`;
  const picks = p.rejectVeog === null ? `["Pz"]` : `["Pz", "VEOG"]`;
  return `from pathlib import Path

import mne
import numpy as np
import pooch

# ERP CORE (Kappenman et al., 2021; CC BY-SA 4.0, "ERP CORE by Emily S. Kappenman and Steven J. Luck"):
# the raw P3 recording of participant ${p.subject} (BioSemi, 1024 Hz, about 30 MB).
folder = Path(pooch.os_cache("erpcore"))
for url, ext in (("${p.fdtUrl}", "fdt"), ("${p.setUrl}", "set")):
    pooch.retrieve(url, known_hash=None, fname=f"${p.subject}_P3.{ext}", path=folder)
raw = mne.io.read_raw_eeglab(folder / "${p.subject}_P3.set", preload=True, verbose="error")

x = raw.get_data(picks=["Pz", "P9", "P10", "VEOG_lower", "FP2"]) * 1e6
x -= np.median(x, axis=1, keepdims=True)  # DC offsets of the single-ended recording
pz = x[0] - (x[1] + x[2]) / 2  # the authors' P3 reference: mean of P9 and P10
veog = x[3] - x[4]
r = mne.io.RawArray(np.vstack([pz, veog]) * 1e-6, mne.create_info(["Pz", "VEOG"], 1024.0, ["eeg", "eog"]), verbose=False)
r.resample(128.0, verbose=False)
r.filter(0.1, None, method="iir", iir_params=dict(order=2, ftype="butter"), phase="zero", picks="all", verbose=False)

# Events: stimuli shifted 26 ms later (LCD delay, as the authors); 11/22/33/44/55 = rare
ev, eid = mne.events_from_annotations(raw, verbose=False)
inv = {v: int(k) for k, v in eid.items()}
rows = []
for s, _, c in ev:
    code, t = inv[c], s / 1024
    if 11 <= code <= 55:
        rows.append((round((t + 0.026) * 128), 1 if code // 10 == code % 10 else 2))
    elif code in (201, 202):
        rows.append((round(t * 128), 3))
events = np.array([(s, 0, k) for s, k in sorted(rows) if 0 < s < r.n_times])

rerp = mne.stats.linear_regression_raw(
    r, events, dict(rare=1, frequent=2, resp=3),
    tmin=dict(rare=-0.2, frequent=-0.2, resp=-0.5), tmax=dict(rare=0.8, frequent=0.8, resp=0.5),
    reject=${rej}, tstep=1.0, picks=${picks})
epochs = mne.Epochs(r, events, dict(rare=1), tmin=-0.2, tmax=0.8, baseline=(-0.2, 0), picks="Pz",
                    reject=None, preload=True, verbose=False)
for name, evk in rerp.items():
    d = evk.data[0] * 1e6
    if name != "resp":
        d -= d[evk.times <= 0].mean()  # baseline -200..0 ms, as in the demo
    k = np.argmax(d)
    print(f"deconvolved {name:>8}: peak {d[k]:5.2f} µV at {evk.times[k] * 1000:4.0f} ms")
# Note: the demo's averages skip epochs touching a rejected 1-s window; this plain average does not.
avg = epochs.average().data[0] * 1e6
print(f"stimulus-locked rare average (no rejection): peak {avg.max():5.2f} µV at {epochs.times[avg.argmax()] * 1000:4.0f} ms")
`;
}
