/**
 * MNE-Python code panels for preprocessing/epoching-baseline.
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { ERPCORE_FILES } from '../../erp/code/erpcoreFiles';
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';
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
    "A": mne.EpochsArray(simulate(p3 * (1 + EFFECT / 6) + pre), info, tmin=tmin, baseline=None, verbose="error"),
    "B": mne.EpochsArray(simulate(p3), info, tmin=tmin, baseline=None, verbose="error"),
}


def window_mean(ep, win):
    """Mean amplitude per trial (µV) over the samples inside a window, ends included."""
    inside = (ep.times >= win[0] - 1e-9) & (ep.times <= win[1] + 1e-9)
    return ep.get_data(picks="eeg")[:, 0, inside].mean(axis=1) * 1e6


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

export function epocherCode(o: { ch: string; filt: boolean; shift: boolean; useBase: boolean; tmin: number; tmax: number }): string {
  const { subject, tmin: r0, tmax: r1 } = ERPCORE_RAW_EXCERPTS.typical;
  const ch = o.ch === 'FP1' ? 'Fp1' : o.ch;
  const base = !o.useBase ? 'None' : o.tmin <= -0.2 ? '(-0.2, 0.0)' : '(None, 0.0)';
  return `${erpcoreRawLoader([subject])}


raw = erpcore_excerpt(${subject}, ${r0}, ${r1})  # the demo's 150 s at 256 Hz, as recorded
raw.set_eeg_reference(["P9", "P10"])  # the authors' reference for the P3
${o.filt ? '' : '# '}raw.filter(0.1, 30.0)  # on the continuous data, before epoching

# Event markers (EEGLAB events, read as annotations): stimulus codes 11-55, rare when both
# digits are equal (the target letter of the block); 201/202 = responses
sfreq = raw.info["sfreq"]
ann = raw.annotations
code = np.array([int(d) if d.isdigit() else 0 for d in ann.description])
onset = np.round(ann.onset * 1024) / 1024  # events sit on samples of the 1024 Hz recording
sample = raw.first_samp + np.round((onset - raw.first_time) * sfreq).astype(int)  # nearest 256 Hz sample
is_stim = (code >= 11) & (code <= 55)
stim = np.column_stack([sample[is_stim], np.zeros(is_stim.sum(), int),
                        np.where(code[is_stim] % 11 == 0, 1, 2)])  # 1 = rare, 2 = frequent
SHIFT = ${o.shift ? 'True' : 'False'}  # the monitor showed each stimulus 26 ms after its code
if SHIFT:
    stim[:, 0] += round(0.026 * raw.info["sfreq"])

TMIN, TMAX = ${o.tmin}, ${o.tmax}
epochs = mne.Epochs(raw, stim, dict(rare=1, frequent=2), tmin=TMIN, tmax=TMAX, picks=["${ch}"],
                    baseline=${base}, preload=True, reject_by_annotation=False, verbose="error")
print(f"epochs: {len(epochs['rare'])} rare, {len(epochs['frequent'])} frequent, "
      f"{len(stim) - len(epochs)} of {len(stim)} dropped")

# How many epochs contain another stimulus?
onsets = sample[is_stim]
others = [np.sum((onsets > s + TMIN * sfreq) & (onsets < s + TMAX * sfreq)) - 1
          for s in onsets[epochs.selection]]
print("epochs that contain another stimulus:", int(np.sum(np.array(others) > 0)))

diff = mne.combine_evoked([epochs["rare"].average(), epochs["frequent"].average()], weights=[1, -1])
t, d = diff.times, diff.data[0] * 1e6
p3 = d[(t >= 0.3) & (t <= 0.6)].mean()  # samples inside 300-600 ms
peak = t[(t >= 0.25) & (t <= 0.7)][d[(t >= 0.25) & (t <= 0.7)].argmax()]
print(f"rare - frequent, 300-600 ms: {p3:.3f} µV; largest at {peak * 1000:.0f} ms")
`;
}

export function overlapCode(o: { soaMin: number; soaMax: number; base: boolean }): string {
  const f = (v: number) => String(Number(v.toFixed(3)));
  return `import mne
import numpy as np

rng = np.random.default_rng(0)
sfreq = 250
SOA_A = (${f(o.soaMin)}, ${f(o.soaMax)})  # s, uniform jitter between the two values
SOA_B = (1.6, 1.8)
BASELINE = ${o.base ? '(-0.2, 0.0)' : 'None'}
n_stim = 3000  # per condition


def response(t):
    """Response to one stimulus (µV): P1, N1 and a P3-like positivity."""
    g = lambda mu, sd: np.exp(-((t - mu) ** 2) / (2 * sd**2))
    r = 2 * g(0.1, 0.02) - 4 * g(0.17, 0.025) + 6 * g(0.35, 0.08)
    return np.where((t >= 0) & (t <= 1.2), r, 0.0)


def average(soa):
    """Continuous recording with a response at every stimulus, epoched and averaged."""
    onsets = 2.0 + np.cumsum(rng.uniform(*soa, n_stim))
    samples = np.round(onsets * sfreq).astype(int)
    x = np.zeros(samples[-1] + 2 * sfreq)
    kernel = response(np.arange(int(1.2 * sfreq) + 1) / sfreq)
    for s in samples:  # responses add up where they overlap
        x[s:s + kernel.size] += kernel
    raw = mne.io.RawArray(x[np.newaxis] * 1e-6, mne.create_info(["Cz"], sfreq, "eeg"), verbose="error")
    events = np.column_stack([samples, np.zeros_like(samples), np.ones_like(samples)])
    epochs = mne.Epochs(raw, events, tmin=-0.3, tmax=0.8, baseline=None, preload=True,
                        verbose="error")
    return epochs.average()


evoked_a, evoked_b = average(SOA_A), average(SOA_B)
t = evoked_a.times
pre = (t >= -0.2) & (t <= 0)  # the response itself is zero here: anything else is overlap
print(f"overlap in A's average from -200 to 0 ms: {evoked_a.data[0, pre].mean() * 1e6:.2f} µV")
if BASELINE is not None:
    evoked_a.apply_baseline(BASELINE, verbose="error")
    evoked_b.apply_baseline(BASELINE, verbose="error")
win = (t >= 0.3) & (t <= 0.5)
diff = (evoked_a.data[0] - evoked_b.data[0]) * 1e6
print(f"A - B, 300-500 ms: {diff[win].mean():.3f} µV (the true difference is 0)")
mne.viz.plot_compare_evokeds(dict(A=evoked_a, B=evoked_b), picks="Cz")
`;
}
