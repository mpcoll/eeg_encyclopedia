/** MNE-Python code panels for the triggers-and-timing page. */

const pyBool = (c: 'increasing' | boolean) => (c === 'increasing' ? '"increasing"' : c ? 'True' : 'False');

/** find_events on the stim channel the demo just sampled (values copied from the browser). */
export function stimChannelCode(p: {
  stim: ArrayLike<number>;
  fs: number;
  consecutive: 'increasing' | boolean;
  minDurationMs: number;
  shortestEvent: number;
}): string {
  const vals = Array.from(p.stim);
  // run-length encode to keep the panel short
  const runs: string[] = [];
  for (let i = 0; i < vals.length; ) {
    let j = i;
    while (j < vals.length && vals[j] === vals[i]) j++;
    runs.push(`[${vals[i]}] * ${j - i}`);
    i = j;
  }
  return `import mne
import numpy as np

sfreq = ${p.fs}
# The stim channel the demo just sampled (80 ms), run-length encoded
stim = np.array(${runs.join(' + ')}, dtype=float)
raw = mne.io.RawArray(stim[np.newaxis], mne.create_info(["STI 014"], sfreq, ["stim"]))

try:
    events = mne.find_events(raw, consecutive=${pyBool(p.consecutive)}, min_duration=${p.minDurationMs / 1000},
                             shortest_event=${p.shortestEvent})
    for sample, before, code in events:
        print(f"sample {sample} ({1000 * sample / sfreq:.2f} ms): {before} -> {code}")
except ValueError as err:
    print("ValueError:", err)
`;
}

/** Simulation of the delay chain and its effect on a trigger-locked average, with NumPy. */
export function delayChainCode(p: {
  refreshHz: number;
  trigger: 'beforeFlip' | 'afterFlip';
  displayLagMs: number;
  position: number;
  triggerJitterMs: number;
  extraFrame: boolean;
  dropProb: number;
  correction: 'none' | 'mean' | 'photodiode';
}): string {
  return `import numpy as np

rng = np.random.default_rng(1)
n_trials = 500
T = 1000 / ${p.refreshHz}  # frame duration (ms)
wait = rng.uniform(0, T, n_trials)  # request -> next vertical blank
dropped = T * (rng.uniform(size=n_trials) < ${p.dropProb})  # dropped frames
late = np.abs(rng.standard_normal(n_trials)) * ${p.triggerJitterMs}  # trigger software/port latency
light = wait + dropped + ${p.extraFrame ? 'T' : '0'} + ${p.position} * T + ${p.displayLagMs}  # light on screen, after the request
trigger = ${p.trigger === 'beforeFlip' ? 'late  # sent as the stimulus is drawn, before the flip' : 'wait + dropped + late  # sent when the flip returns'}
delay = light - trigger
print(f"trigger-to-light delay: mean {delay.mean():.2f} ms (accuracy), SD {delay.std(ddof=1):.2f} ms (precision)")

# What it does to a trigger-locked P1-N1
t = np.arange(-50, 301)  # ms after the trigger
erp = lambda t: 5 * np.exp(-((t - 100) ** 2) / (2 * 15**2)) - 6 * np.exp(-((t - 165) ** 2) / (2 * 20**2))
shift = ${p.correction === 'mean' ? 'delay.mean()  # events moved later by the mean measured delay' : '0.0'}
${p.correction === 'photodiode' ? 'avg = erp(t)  # events taken from the photodiode: every trial realigned\n' : 'avg = np.mean([erp(t - (d - shift)) for d in delay], axis=0)\n'}win = (t >= 50) & (t <= 140)
print(f"P1: {avg[win].max():.2f} µV at {t[win][avg[win].argmax()]} ms (light-locked: {erp(t)[win].max():.2f} µV at 100 ms)")
# The browser draws different random numbers, so means and SDs differ slightly.
`;
}

/** Photodiode onsets in a real recording: threshold crossings, matched to the trigger events. */
export function photodiodeCode(p: { relative: boolean; threshold: number; refractoryMs: number; maxLagMs: number }): string {
  return `import mne
import numpy as np
from scipy.signal import lfilter

# raw = mne.io.read_raw("sub-01_task-oddball_eeg.bdf", preload=True)  # your recording
# Example data: a recording simulated like the demo's at its default settings, with other random
# numbers: 40 triggers 500 ms apart on "STI 014", and a "Photodiode" channel that turns white for
# 100 ms 10-27 ms after each trigger (60 Hz display, 10 ms lag; pixel time constant 2 ms, noise 0.02)
fs = 1024.0
rng = np.random.default_rng(5)
stim, light = np.zeros(round(20.25 * fs)), np.zeros(round(20.25 * fs))
for k in range(40):
    t = round((0.25 + 0.5 * k) * fs)
    stim[t:t + 5] = 1
    on = t + round((0.010 + rng.uniform(0, 1 / 60)) * fs)
    light[on:on + round(0.100 * fs)] = 1
a = 1 - np.exp(-1 / (0.002 * fs))
light = 0.05 + 0.95 * lfilter([a], [1, a - 1], light) + 0.02 * rng.standard_normal(len(light))
raw = mne.io.RawArray([stim, light], mne.create_info(["STI 014", "Photodiode"], fs, ["stim", "misc"]))

events = mne.find_events(raw, shortest_event=1)  # trigger codes
x = raw.get_data(picks="Photodiode")[0]  # the photodiode, recorded as an extra channel
sfreq = raw.info["sfreq"]

${p.relative ? `# threshold halfway between the dark level and the white level
lo, hi = np.percentile(x, [5, 95])
thr = lo + ${p.threshold} * (hi - lo)` : `thr = ${p.threshold}  # in the units of the photodiode channel`}
refractory = int(round(${p.refractoryMs / 1000} * sfreq))  # ignore crossings this soon after an onset
onsets, last = [], -np.inf
for i in np.flatnonzero((x[:-1] < thr) & (x[1:] >= thr)) + 1:
    if i - last >= refractory:
        onsets.append(i)
        last = i
onsets = np.array(onsets) + raw.first_samp  # events use absolute sample numbers

# Match each trigger to the first onset within ${p.maxLagMs} ms
max_lag = int(round(${p.maxLagMs / 1000} * sfreq))
lags = []
for sample in events[:, 0]:
    after = onsets[(onsets >= sample) & (onsets - sample <= max_lag)]
    lags.append(after[0] - sample if len(after) else np.nan)
lags = np.array(lags) / sfreq * 1000
print(f"{np.isfinite(lags).sum()} of {len(lags)} triggers matched; "
      f"delay {np.nanmean(lags):.1f} ± {np.nanstd(lags, ddof=1):.1f} ms")

# Constant delay: shift every event. Variable delay: use the photodiode onset of each trial.
corrected = events.copy()
ok = np.isfinite(lags)
corrected[ok, 0] += np.round(lags[ok] / 1000 * sfreq).astype(int)
`;
}
