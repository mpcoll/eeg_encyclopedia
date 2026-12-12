/**
 * MNE-Python code for the demos on the foundations/evoked-induced-ongoing page, built from each
 * demo's current controls. The demos are simulated; the code applies the same analysis to the
 * reader's own data, after example data that make each snippet run (EEGBCI, see
 * tf/code/exampleData.ts).
 */
import { eegbciEpochs } from '../../tf/code/exampleData';

/** Number formatting for Python literals: always a float, trailing zeros removed. */
const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** ThreeKindsDemo: the ERP, and total vs evoked power at 5, 10 and 40 Hz. */
export function threeKindsCode(p: { nTrials: number }): string {
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's trials are simulated at 250 Hz, -0.8 to 1.2 s)
pick = "Cz"  # a channel in your data
epochs = epochs[:${p.nTrials}]  # the number of trials in the demo

erp = epochs.average(picks=pick)  # what survives averaging: the evoked activity

# Power at three frequencies, computed two ways (the demo's wavelets: 3, 5 and 7 cycles)
freqs = np.array([5.0, 10.0, 40.0])
n_cycles = np.array([3.0, 5.0, 7.0])
kw = dict(freqs=freqs, n_cycles=n_cycles, picks=pick)
total = epochs.compute_tfr("morlet", average=True, **kw)  # transform each trial, then average
evoked = erp.compute_tfr("morlet", **kw)  # transform the average (power of the ERP)

# Both in dB relative to TOTAL power in the baseline, so they can be compared directly
tmask = (total.times >= -0.5) & (total.times <= -0.2)
ref = total.data[..., tmask].mean(axis=-1, keepdims=True)
total_db = 10 * np.log10(total.data / ref)[0]  # (n_freqs, n_times)
evoked_db = 10 * np.log10(evoked.data / ref)[0]

windows = {5.0: (0.05, 0.35), 10.0: (0.5, 0.9), 40.0: (0.3, 0.5)}  # the demo's response windows
for k, f in enumerate(freqs):
    w = (total.times >= windows[f][0]) & (total.times <= windows[f][1])
    print(f"{f:4.0f} Hz: total {total_db[k, w].mean():+.1f} dB, evoked {evoked_db[k, w].mean():+.1f} dB")
`;
}

/** BaselineShiftDemo: alpha amplitude over time and the slow ERP. */
export function baselineShiftCode(): string {
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs, long enough to cover the alpha decrease (the demo: -0.6 to 1.4 s, 250 Hz)
pick = "Oz"  # a channel with strong alpha

# 1. Alpha amplitude over time: transform each trial, average amplitude, express as % of baseline
power = epochs.compute_tfr("morlet", freqs=[10.0], n_cycles=5.0, picks=pick, average=True)
amp = np.sqrt(power.data[0, 0])
base = amp[(power.times >= -0.5) & (power.times <= -0.1)].mean()
alpha_change = 100 * (amp / base - 1)  # %

# 2. The slow ERP: average the trials, then low-pass (the demo averages over 0.1 s, one alpha cycle)
erp = epochs.average(picks=pick).filter(l_freq=None, h_freq=5.0)
erp.apply_baseline((-0.5, -0.1))

# 3. Does the slow ERP follow alpha amplitude? Compare them over the post-stimulus window
w = (power.times >= 0.0) & (power.times <= 1.2)
r = np.corrcoef(alpha_change[w], erp.data[0, w])[0, 1]
print(f"correlation between alpha amplitude change and slow ERP: r = {r:.2f}")

# On resting data, Nikulin et al. (2007) tested the same link without any stimulus: does the
# low-passed signal follow the alpha amplitude envelope? A simple version on continuous data:
# env = raw.copy().pick(pick).filter(8.0, 13.0).apply_hilbert(envelope=True)
# env_slow = env.filter(None, 1.0).get_data()[0]
# slow = raw.copy().pick(pick).filter(None, 1.0).get_data()[0]
# print(np.corrcoef(env_slow, slow)[0, 1])  # near 0 if alpha has no baseline shift
`;
}

/** ClassicPhaseDetection: prestimulus phase in hits and misses (after Busch et al., 2009). */
export function phaseDetectionCode(p: { freq: number }): string {
  return `import numpy as np
import mne
${eegbciEpochs({ names: ['hit', 'miss'], namesComment: 'Stand-ins for hits and misses: the left- and right-fist trials (no phase difference expected)' })}
# epochs: your mne.Epochs with event_id={"hit": 1, "miss": 2} (the demo's trials are simulated)
pick = "Fz"
freq, n_cycles = ${num(p.freq, 1)}, 4.0

def phases(ep):
    tfr = ep.compute_tfr("morlet", freqs=[freq], n_cycles=n_cycles, picks=pick,
                         output="complex", average=False)
    return np.angle(tfr.get_data()[:, 0, 0, :])  # (n_trials, n_times)

def itc(ph):
    return np.abs(np.mean(np.exp(1j * ph), axis=0))

ph_hit, ph_miss = phases(epochs["hit"]), phases(epochs["miss"])
ph_all = np.concatenate([ph_hit, ph_miss])
times = epochs.times

# Phase opposition sum (POS; VanRullen, 2016): high when each group is phase-concentrated
# but the two groups are not concentrated together
pos = itc(ph_hit) + itc(ph_miss) - 2 * itc(ph_all)

# Permutation test: shuffle the hit/miss labels
rng = np.random.default_rng(0)
n_hit = len(ph_hit)
null = np.empty((1000, len(times)))
for i in range(1000):
    idx = rng.permutation(len(ph_all))
    a, b = ph_all[idx[:n_hit]], ph_all[idx[n_hit:]]
    null[i] = itc(a) + itc(b) - 2 * itc(ph_all)
p = (1 + (null >= pos).sum(axis=0)) / (1 + len(null))

# Only time points whose wavelet does not reach past 0 s are free of post-stimulus activity:
# with 4 cycles at ${num(p.freq, 1)} Hz the Gaussian's SD is about 4 / (2 * pi * freq) = ${num(4 / (2 * Math.PI * p.freq), 3)} s
pre = times <= -2 * n_cycles / (2 * np.pi * freq)
print(f"min p before {times[pre].max():.2f} s: {p[pre].min():.3f} (uncorrected)")
`;
}
