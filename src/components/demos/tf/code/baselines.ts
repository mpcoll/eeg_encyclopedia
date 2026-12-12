/**
 * MNE-Python code for the baseline demos (ClassicSingleTrialBaseline, BaselineArena,
 * ConditionBaselineDemo). The demos use simulated trials; the code applies the same analysis to
 * the reader's own epochs, following the demo's current settings; example data (EEGBCI, see
 * exampleData.ts) make each snippet run as copied.
 */
import { eegbciEpochs } from './exampleData';

/** Python float literal: 0 -> "0.0", -0.6 -> "-0.6". */
const py = (v: number) => {
  const s = String(Math.round(v * 1000) / 1000);
  return s.includes('.') ? s : `${s}.0`;
};
const win = (w: [number, number]) => `(${py(w[0])}, ${py(w[1])})`;

export const SIMULATED_NOTE =
  'The demo uses simulated trials. The code applies the same analysis to your own mne.Epochs object, time-locked to the stimulus at 0 s.';

export type SingleTrialMethod = 'classic' | 'single' | 'fullepoch';

/** ClassicSingleTrialBaseline: three ways to combine trials and baseline. */
export function singleTrialBaselineCode(method: SingleTrialMethod): string {
  const head = `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo: -1.5 to 2 s, 60 trials, no trials rejected)
freqs = np.geomspace(4, 45, 26)
n_cycles = 5.0  # Morlet wavelets, 5 cycles at every frequency
baseline = (-0.7, -0.2)
`;
  if (method === 'classic')
    return `${head}
# Average power over trials, then normalize the average to its baseline (dB)
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
power.apply_baseline(baseline=baseline, mode="logratio")  # log10(P / mean(baseline))
power.data *= 10  # decibels
`;
  if (method === 'single')
    return `${head}
# Divide each trial by its own baseline, then average (biased upwards: each short baseline is a noisy estimate)
tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=False)
tfr.apply_baseline(baseline=baseline, mode="ratio")  # each trial, channel and frequency separately
power = tfr.average()  # mean of the single-trial ratios
power.data = 10 * np.log10(power.data)  # decibels
`;
  return `${head}
# Normalize each trial by its mean power over the whole epoch (Grandchamp & Delorme, 2011),
# then average and apply the classic baseline correction
tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=False)
tfr.data /= tfr.data.mean(axis=-1, keepdims=True)  # each trial, channel and frequency
power = tfr.average()
power.apply_baseline(baseline=baseline, mode="logratio")
power.data *= 10  # decibels
`;
}

/** BaselineArena: dB, %, z of the average, and one single-trial normalization. */
export function baselineArenaCode(w: [number, number], single: 'trial' | 'epoch', nTrials: number): string {
  const singleCode =
    single === 'trial'
      ? `# dB, single-trial: each trial divided by its own baseline, then averaged
tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=False)
tfr.apply_baseline(baseline=baseline, mode="ratio")
power_single = tfr.average()
power_single.data = 10 * np.log10(power_single.data)
`
      : `# dB, single-trial: each trial divided by its whole epoch, then averaged and baseline-corrected
tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=False)
tfr.data /= tfr.data.mean(axis=-1, keepdims=True)
power_single = tfr.average()
power_single.apply_baseline(baseline=baseline, mode="logratio")
power_single.data *= 10
`;
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo: -1.6 to 2 s)
epochs = epochs[:${nTrials}]  # the demo's number of trials
freqs = np.geomspace(3, 45, 26)
n_cycles = 5.0  # Morlet wavelets, 5 cycles at every frequency
baseline = ${win(w)}

# Average power over trials, then normalize: dB, percent change and z-score
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
power_db = power.copy().apply_baseline(baseline=baseline, mode="logratio")
power_db.data *= 10  # decibels
power_pct = power.copy().apply_baseline(baseline=baseline, mode="percent")
power_pct.data *= 100  # percent
power_z = power.copy().apply_baseline(baseline=baseline, mode="zscore")  # SD over baseline time points

${singleCode}`;
}

/** ConditionBaselineDemo: raw power, a baseline per condition, or a shared baseline. */
export function conditionBaselineCode(approach: 'raw' | 'condition' | 'shared'): string {
  const head = `import numpy as np
import mne
${eegbciEpochs({ names: ['A', 'B'], namesComment: 'A and B: the left- and right-fist trials' })}
# epochs: your mne.Epochs with two conditions, here called "A" and "B" (the demo: -1.5 to 2 s)
kw = dict(method="morlet", freqs=np.array([10.0]), n_cycles=7.0, average=True)
power_a = epochs["A"].compute_tfr(**kw)
power_b = epochs["B"].compute_tfr(**kw)
baseline = (-0.8, -0.3)
`;
  if (approach === 'raw')
    return `${head}
# No baseline: compare raw power (V²) directly
diff = power_b.data - power_a.data
`;
  if (approach === 'condition')
    return `${head}
# Each condition normalized to its own baseline (dB)
for power in (power_a, power_b):
    power.apply_baseline(baseline=baseline, mode="logratio")
    power.data *= 10
diff = power_b.data - power_a.data  # dB
`;
  return `${head}
# One baseline shared by both conditions: the mean of their baseline power.
# apply_baseline has no mode for this, so divide the data directly.
tmask = (power_a.times >= baseline[0]) & (power_a.times <= baseline[1])
shared = (power_a.data[..., tmask].mean(axis=-1, keepdims=True)
          + power_b.data[..., tmask].mean(axis=-1, keepdims=True)) / 2  # per channel and frequency
for power in (power_a, power_b):
    power.data = 10 * np.log10(power.data / shared)  # dB re. the shared baseline
diff = power_b.data - power_a.data  # dB
`;
}
