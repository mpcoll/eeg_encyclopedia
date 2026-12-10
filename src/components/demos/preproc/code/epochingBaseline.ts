/**
 * MNE-Python code panels for preprocessing/epoching-baseline.
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { ERPCORE_FILES } from '../../erp/code/erpcoreFiles';
import type { ErpcoreParadigm } from '../../../../lib/data/erpcore';
import { EB_AR, EB_FS, EB_NOISE_SD, EB_N_TRIALS, EB_OFFSET_SD, EB_TMAX, EB_TMIN, EB_WINDOW, type PreKind } from '../ebSim';

const py = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(Number(v.toFixed(4))));

export function baselineSimCode(o: { kind: PreKind; amp: number; effect: number; base: [number, number] }): string {
  return `import mne
import numpy as np

rng = np.random.default_rng(1)
sfreq, tmin, tmax = ${EB_FS}, ${EB_TMIN}, ${EB_TMAX}
n_trials = ${EB_N_TRIALS}  # per condition
KIND = "${o.kind}"  # pre-stimulus activity of condition A: "ends" at onset or "persists"
AMP = ${py(o.amp)}  # its size (µV)
EFFECT = ${py(o.effect)}  # true evoked difference A - B in the window (µV)
BASELINE = (${py(o.base[0])}, ${py(o.base[1])})  # s
WINDOW = (${EB_WINDOW[0]}, ${EB_WINDOW[1]})  # s, measurement window

times = tmin + np.arange(round((tmax - tmin) * sfreq) + 1) / sfreq
p3 = 6 * np.exp(-((times - 0.35) ** 2) / (2 * 0.08**2))
if KIND == "persists":
    pre = np.full_like(times, AMP)
else:  # ramp from -500 ms to the stimulus, back to zero by 150 ms
    pre = np.interp(times, [-0.5, 0.0, 0.15], [0.0, AMP, 0.0], left=0.0, right=0.0)


def simulate(signal):
    """Trials = signal + a random offset per trial + AR(1) background noise, in volts."""
    offset = ${EB_OFFSET_SD} * rng.standard_normal((n_trials, 1))
    noise = np.empty((n_trials, times.size))
    noise[:, 0] = ${EB_NOISE_SD} * rng.standard_normal(n_trials)
    innov = ${EB_NOISE_SD} * np.sqrt(1 - ${EB_AR}**2)
    for i in range(1, times.size):
        noise[:, i] = ${EB_AR} * noise[:, i - 1] + innov * rng.standard_normal(n_trials)
    return ((signal + offset + noise) * 1e-6)[:, np.newaxis, :]


info = mne.create_info(["Cz"], sfreq, "eeg")
epochs = {
    "A": mne.EpochsArray(simulate(p3 * (1 + EFFECT / 6) + pre), info, tmin=tmin, baseline=None),
    "B": mne.EpochsArray(simulate(p3), info, tmin=tmin, baseline=None),
}


def window_mean(ep, win):
    """Mean amplitude per trial (µV) over a window, both ends included."""
    return ep.copy().crop(*win).get_data(picks="eeg")[:, 0].mean(axis=1) * 1e6


def diff_se(a, b):
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)


y = {c: window_mean(ep, WINDOW) for c, ep in epochs.items()}
base = {c: window_mean(ep, BASELINE) for c, ep in epochs.items()}
corrected = {c: window_mean(ep.copy().apply_baseline(BASELINE, verbose="error"), WINDOW)
             for c, ep in epochs.items()}  # MNE's baseline subtraction

print("no correction:       %+.2f µV (SE %.2f)" % diff_se(y["A"], y["B"]))
print("baseline subtracted: %+.2f µV (SE %.2f)" % diff_se(corrected["A"], corrected["B"]))

# Regression on the baseline (Alday, 2019): amplitude ~ condition + baseline, fitted over trials
X = np.column_stack([np.ones(2 * n_trials), np.r_[np.ones(n_trials), np.zeros(n_trials)],
                     np.r_[base["A"], base["B"]]])
(b0, effect, slope), *_ = np.linalg.lstsq(X, np.r_[y["A"], y["B"]], rcond=None)
print(f"regression:          {effect:+.2f} µV (baseline slope {slope:.2f})")
sd = lambda d: np.sqrt((d["A"].var(ddof=1) + d["B"].var(ddof=1)) / 2)
print(f"trial SD of the window amplitude: {sd(y):.1f} µV uncorrected, {sd(corrected):.1f} µV subtracted")
`;
}

export function baselineRealCode(
  pyParadigm: ErpcorePythonParadigm,
  paradigm: ErpcoreParadigm,
  base: [number, number],
  win: [number, number],
  lateralLeft?: string,
): string {
  const subjects = Object.keys(ERPCORE_FILES[pyParadigm]).map(Number).sort((a, b) => a - b).slice(0, 3);
  const s = (ms: number) => String(ms / 1000);
  const pairs: Record<string, string> = { PO7: 'PO8', C3: 'C4' };
  const waves = lateralLeft
    ? `def two_waves(subject):
    """Contralateral and ipsilateral waves (bin 1 = left, bin 2 = right), in µV."""
    left, right = (ev.copy().pick(["${lateralLeft}", "${pairs[lateralLeft]}"]).get_data() * 1e6
                   for ev in (erpcore_average(PARADIGM, subject, b) for b in (1, 2)))
    contra = (left[1] + right[0]) / 2
    ipsi = (left[0] + right[1]) / 2
    return contra, ipsi`
    : `CHANNEL = "${paradigm === 'n170' ? 'PO8' : paradigm === 'p3' ? 'Pz' : paradigm === 'n400' ? 'CPz' : 'FCz'}"


def two_waves(subject):
    """Bin 1 and bin 2 at the authors' channel, in µV."""
    return [erpcore_average(PARADIGM, subject, b).get_data(picks=[CHANNEL])[0] * 1e6 for b in (1, 2)]`;
  return `${erpcoreLoader(pyParadigm, subjects)}


from scipy import stats

PARADIGM = "${pyParadigm}"
SUBJECTS = [${subjects.join(', ')}]  # add participants for the group statistics
INTERVAL = (${s(base[0])}, ${s(base[1])})  # s, the baseline tried (the authors' is BASELINE[PARADIGM])
WINDOW = (${s(win[0])}, ${s(win[1])})  # s, the authors' measurement window
times = erpcore_average(PARADIGM, SUBJECTS[0], 1).times


${waves}


def window_mean(x, win):  # ERPLAB: nearest samples, both ends included
    i0, i1 = (int(np.argmin(np.abs(times - t))) for t in win)
    return x[i0:i1 + 1].mean()


base_diff, effect = [], []
for subject in SUBJECTS:
    a, b = two_waves(subject)
    ba, bb = window_mean(a, INTERVAL), window_mean(b, INTERVAL)
    base_diff.append(ba - bb)  # condition difference that the correction subtracts
    effect.append((window_mean(a, WINDOW) - ba) - (window_mean(b, WINDOW) - bb))

for name, x in (("difference inside the baseline", base_diff), ("effect in the window", effect)):
    x = np.array(x)
    t, p = stats.ttest_1samp(x, 0)
    print(f"{name}: {x.mean():+.2f} µV, dz = {x.mean() / x.std(ddof=1):.2f}, t = {t:.2f}, p = {p:.3g}")
`;
}
