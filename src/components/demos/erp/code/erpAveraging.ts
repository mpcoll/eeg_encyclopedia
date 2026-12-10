/**
 * MNE-Python code for the demos on the analysis/erp-averaging page, built from each demo's current
 * controls. Simulated demos are reproduced with NumPy and mne.EpochsArray, so the snippets run on
 * their own; the numbers differ slightly from the browser because the random numbers differ.
 */

import { erpcoreLoader } from './erpcore';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

const SIM_HEADER = `import numpy as np
import mne

rng = np.random.default_rng(0)
sfreq, tmin, tmax = 250.0, -0.2, 0.8
times = np.arange(round((tmax - tmin) * sfreq) + 1) / sfreq + tmin


def gauss(t, latency, amplitude, sd):
    return amplitude * np.exp(-((t - latency) ** 2) / (2 * sd**2))


def erp(t, shift=0.0):
    """P1, N1 and P3-like components (µV)."""
    return (gauss(t, 0.10 + shift, 2.0, 0.015) + gauss(t, 0.17 + shift, -4.0, 0.020)
            + gauss(t, 0.35 + shift, 8.0, 0.070))


def pink_noise(n_trials, n_times, rms_uv):
    """Independent 1/f noise trials, each scaled to rms_uv (µV)."""
    n_fft = 1 << (n_times - 1).bit_length()
    spec = np.fft.fft(rng.standard_normal((n_trials, n_fft)), axis=1)
    k = np.minimum(np.arange(n_fft), n_fft - np.arange(n_fft))
    spec *= np.maximum(k, 1) ** -0.5  # power ~ 1/f
    x = np.fft.ifft(spec, axis=1).real[:, :n_times]
    x -= x.mean(axis=1, keepdims=True)
    return rms_uv * x / x.std(axis=1, keepdims=True)
`;

/** ERAvgSqrtN: the average of N trials, its residual noise and the ± average. */
export function sqrtNCode(p: { nTrials: number; noiseUv: number }): string {
  return `${SIM_HEADER}

n_trials, noise_uv = ${p.nTrials}, ${num(p.noiseUv, 1)}
signal = erp(times)
data = signal + pink_noise(n_trials, times.size, noise_uv)  # (n_trials, n_times), µV

info = mne.create_info(["Pz"], sfreq, ch_types="eeg")
epochs = mne.EpochsArray(data[:, None, :] * 1e-6, info, tmin=tmin, verbose=False)  # MNE works in volts

evoked = epochs.average()  # the ERP: mean over trials at every time point
avg = evoked.data[0] * 1e6
print(f"residual noise (average - true signal): {np.sqrt(np.mean((avg - signal) ** 2)):.2f} µV RMS")

# The ± average: invert every other trial, so the signal cancels and the noise stays (Schimmel, 1967)
x = epochs.get_data()[:, 0] * 1e6
m = len(x) - len(x) % 2
if m:
    sign = np.where(np.arange(m) % 2 == 0, 1.0, -1.0)
    pm = (sign[:, None] * x[:m]).mean(axis=0)
    print(f"± average: {np.sqrt(np.mean(pm**2)):.2f} µV RMS")
print(f"predicted noise_uv / sqrt(N): {noise_uv / np.sqrt(n_trials):.2f} µV")
`;
}

/** ERAvgJitter: latency jitter smears the average; Woody alignment. */
export function jitterCode(p: { jitterMs: number; nTrials: number; noiseUv: number; woody: boolean }): string {
  return `${SIM_HEADER}

n_trials, noise_uv, jitter_s = ${p.nTrials}, ${num(p.noiseUv, 1)}, ${num(p.jitterMs / 1000, 3)}
p3 = lambda t, shift=0.0: gauss(t, 0.35 + shift, 8.0, 0.05)  # one P3-like component
shifts = rng.normal(0.0, jitter_s, n_trials)  # a different latency on every trial
data = np.array([p3(times, s) for s in shifts]) + pink_noise(n_trials, times.size, noise_uv)

info = mne.create_info(["Pz"], sfreq, ch_types="eeg")
epochs = mne.EpochsArray(data[:, None, :] * 1e-6, info, tmin=tmin, verbose=False)
avg = epochs.average().data[0] * 1e6
win = (times >= 0.15) & (times <= 0.65)
print(f"average: peak {avg[win].max():.2f} µV (single trials 8.0 µV), "
      f"mean 0.15-0.65 s {avg[win].mean():.2f} µV (no jitter: {p3(times)[win].mean():.2f} µV)")
${
  p.woody
    ? `
# Woody (1967) alignment: shift each trial to best match a template, re-average, repeat
x = epochs.get_data()[:, 0] * 1e6
template = p3(times)  # starting template: the expected waveform
max_lag = int(0.15 * sfreq)
for _ in range(3):
    lags = []
    for trial in x:
        cov = [np.dot(np.roll(trial, -lag)[win], template[win]) for lag in range(-max_lag, max_lag + 1)]
        lags.append(np.argmax(cov) - max_lag)
    aligned = np.array([np.roll(trial, -lag) for trial, lag in zip(x, lags)])
    template = aligned.mean(axis=0)
print(f"Woody-aligned average: peak {template[win].max():.2f} µV")
# Run it on noise alone (set the P3 amplitude to 0): it still finds a 'P3' that matches the template.
`
    : ''
}`;
}

/** ERAvgClassicDawson: superimposition and summation of sweeps. */
export function dawsonCode(p: { nSweeps: number }): string {
  return `import numpy as np
import mne

rng = np.random.default_rng(0)
sfreq = 1000.0
times = np.arange(-20, 101) / sfreq  # -20 to 100 ms


def gauss(t, latency, amplitude, sd):
    return amplitude * np.exp(-((t - latency) ** 2) / (2 * sd**2))


# A small early response (µV) in larger background EEG with most power at low frequencies
response = gauss(times, 0.028, 3.0, 0.004) + gauss(times, 0.045, -2.0, 0.008)
n_sweeps, n_fft = ${p.nSweeps}, 128
spec = np.fft.fft(rng.standard_normal((n_sweeps, n_fft)), axis=1)
k = np.minimum(np.arange(n_fft), n_fft - np.arange(n_fft))
spec *= np.maximum(k, 1) ** -0.75  # power ~ 1/f^1.5
noise = np.fft.ifft(spec, axis=1).real[:, : times.size]
noise -= noise.mean(axis=1, keepdims=True)
sweeps = response + 15.0 * noise / noise.std(axis=1, keepdims=True)

info = mne.create_info(["C3"], sfreq, ch_types="eeg")
epochs = mne.EpochsArray(sweeps[:, None, :] * 1e-6, info, tmin=times[0], verbose=False)
fig = epochs.plot_image(picks="C3", show=False)  # every sweep as a row, the average below
evoked = epochs.average()  # Dawson's summation, divided by the number of sweeps
avg = evoked.data[0] * 1e6
print(f"residual noise {np.sqrt(np.mean((avg - response) ** 2)):.2f} µV for a 3 µV response")
`;
}

/** ERAvgRealData: SME and split-half reliability of the P3 mean amplitude in the ERP CORE. */
export function realDataCode(p: { subject: number; cond: 'rare' | 'frequent'; nTrials: number; subjects: number[] }): string {
  const bin = p.cond === 'rare' ? 1 : 2;
  return `${erpcoreLoader('P3', p.subjects)}

N_TRIALS, BIN = ${p.nTrials}, ${bin}  # ERPLAB bin ${bin} = ${p.cond}
SUBJECTS = [${p.subjects.join(', ')}]  # the ${p.subjects.length} participants included in the ERP CORE P3 analysis
rng = np.random.default_rng(0)


def single_trial_scores(subject):
    """Mean amplitude 300-600 ms at Pz of every non-flagged trial of the bin (µV)."""
    epochs, bins, flagged = load_erpcore("P3", subject)
    keep = np.array([BIN in b for b in bins]) & ~flagged
    ep = epochs[np.flatnonzero(keep)].pick("Pz").apply_baseline(BASELINE["P3"], verbose=False)
    x = ep.get_data()[:, 0] * 1e6
    i0, i1 = np.argmin(abs(ep.times - 0.3)), np.argmin(abs(ep.times - 0.6))  # nearest samples
    return ep, x[:, i0 : i1 + 1].mean(axis=1)


# One participant: the average of N random trials, its score and SME, vs all trials
ep, y = single_trial_scores(${p.subject})
pick = rng.choice(len(y), size=N_TRIALS, replace=False)
evoked_n = ep[pick].average()  # the ERP from N trials
sme = y[pick].std(ddof=1) / np.sqrt(N_TRIALS)  # SME of the mean amplitude (Luck et al., 2021)
print(f"participant ${p.subject}: {y[pick].mean():.3f} ± {sme:.2f} µV with {N_TRIALS} trials, "
      f"{y.mean():.3f} µV with all {len(y)}")

# All participants (downloads about 8 MB each): RMS(SME) and split-half reliability with N trials
scores = [single_trial_scores(s)[1] for s in SUBJECTS]
smes = [rng.choice(y, N_TRIALS, replace=False).std(ddof=1) / np.sqrt(N_TRIALS) for y in scores]
print(f"RMS(SME) across {len(scores)} participants: {np.sqrt(np.mean(np.square(smes))):.2f} µV")
r_half = []
for _ in range(${60}):  # random splits of N random trials into two halves
    halves = []
    for y in scores:
        idx = rng.permutation(len(y))[:N_TRIALS]
        h = N_TRIALS // 2
        halves.append((y[idx[:h]].mean(), y[idx[h:]].mean()))
    a, b = np.array(halves).T
    r_half.append(np.corrcoef(a, b)[0, 1])
r = np.mean(r_half)
print(f"split-half reliability with {N_TRIALS} trials (Spearman-Brown): {2 * r / (1 + r):.2f}")
`;
}
