/**
 * MNE-Python code for the demos on the Morlet wavelets page, generated from each demo's current
 * settings. Every snippet was run with the MNE version in src/data/versions.ts.
 */
import type { CyclesSpec } from '../../../../lib/dsp/morlet';
import { eegbciEpochs } from './exampleData';

/** Python float literal: up to `d` decimals, always with a decimal point. */
const num = (v: number, d = 2) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export const EEGBCI_SOURCE = 'https://physionet.org/content/eegmmidb/1.0.0/';
export const EEGBCI_SCRIPT = 'https://github.com/mpcoll/eeg_encyclopedia/blob/main/data/scripts/make_eegbci_data.py';

/** n_cycles expression for a CyclesSpec; `freqsAreLog` says whether `freqs` is np.geomspace. */
function cyclesExpr(spec: CyclesSpec, freqsAreLog: boolean): { expr: string; comment: string } {
  switch (spec.mode) {
    case 'fixed':
      return { expr: num(spec.n, 1), comment: `${num(spec.n, 1)} cycles at every frequency` };
    case 'proportional':
      return { expr: `freqs / ${num(spec.divisor, 1)}`, comment: 'constant wavelet duration' };
    case 'ramp':
      return freqsAreLog
        ? { expr: `np.geomspace(${num(spec.nMin, 1)}, ${num(spec.nMax, 1)}, len(freqs))`, comment: `${num(spec.nMin, 1)} → ${num(spec.nMax, 1)} cycles, log-spaced` }
        : {
            expr: `np.exp(np.interp(np.log(freqs), np.log([freqs[0], freqs[-1]]), np.log([${num(spec.nMin, 1)}, ${num(spec.nMax, 1)}])))`,
            comment: `${num(spec.nMin, 1)} → ${num(spec.nMax, 1)} cycles, log-linear in frequency`,
          };
  }
}

/** Longest wavelet (s): MNE samples each wavelet on ±5σt, σt = n / (2πf). */
function longestWavelet(freqs: number[], nCycles: number[]): number {
  return Math.max(...freqs.map((f, i) => (10 * nCycles[i]) / (2 * Math.PI * f)));
}

function nCyclesValues(spec: CyclesSpec, freqs: number[]): number[] {
  if (spec.mode === 'fixed') return freqs.map(() => spec.n);
  if (spec.mode === 'proportional') return freqs.map((f) => f / spec.divisor);
  const lo = Math.log(freqs[0]);
  const hi = Math.log(freqs[freqs.length - 1]);
  return freqs.map((f) => Math.exp(Math.log(spec.nMin) + ((Math.log(f) - lo) / (hi - lo)) * (Math.log(spec.nMax) - Math.log(spec.nMin))));
}

/** WaveletExplorer: build one wavelet, its resolution and its frequency response. */
export function waveletExplorerCode(freq: number, nCycles: number): string {
  return `import numpy as np
from mne.time_frequency import fwhm, morlet

sfreq = 1000.0
freq, n_cycles = ${num(freq, 1)}, ${num(nCycles, 1)}
w = morlet(sfreq, [freq], n_cycles=n_cycles)[0]  # complex wavelet sampled on ±5 σt
t = (np.arange(w.size) - w.size // 2) / sfreq    # time (s), 0 at the centre
w_display = w / np.abs(w).max()                   # as plotted: envelope peak = 1

sigma_t = n_cycles / (2 * np.pi * freq)                     # s
fwhm_t = fwhm(freq, n_cycles)                               # s, = 2√(2 ln 2) σt
fwhm_f = 2 * np.sqrt(2 * np.log(2)) * freq / n_cycles       # Hz
print(f"σt = {1000 * sigma_t:.1f} ms, FWHM = {1000 * fwhm_t:.1f} ms / {fwhm_f:.2f} Hz")

# Frequency response (gain), scaled to 1 at the peak frequency
f = np.linspace(0, 80, 401)
gain = np.abs(np.exp(-2j * np.pi * np.outer(f, t)) @ w)
gain /= gain.max()
`;
}

/** ConvolutionDemo: slide one wavelet along one signal. */
export function convolutionCode(freq: number, nCycles: number, pos: number): string {
  return `import numpy as np
from mne.time_frequency import morlet, tfr_array_morlet

# x: one trial as a 1-D array (the demo: 2 s at 250 Hz, with a 20 Hz and an 8 Hz burst)
sfreq = 250.0
# Example data: the demo's trial, simulated (Gaussian-windowed bursts at 0.45 and 1.3 s, white noise)
t = np.arange(int(2 * sfreq) + 1) / sfreq
x = (np.exp(-4 * np.log(2) * ((t - 0.45) / 0.25) ** 2) * np.cos(2 * np.pi * 20 * (t - 0.45))
     + np.exp(-4 * np.log(2) * ((t - 1.3) / 0.45) ** 2) * np.cos(2 * np.pi * 8 * (t - 1.3))
     + 0.25 * np.random.default_rng(7).standard_normal(t.size))
freq, n_cycles = ${num(freq, 1)}, ${num(nCycles, 1)}

# By hand: convolve with the wavelet. Scaled so that a sinusoid of amplitude A gives |output| = A,
# as in the demo (MNE's own scaling gives unit energy instead).
w = morlet(sfreq, [freq], n_cycles=n_cycles, zero_mean=True)[0]
w = 2 * w / np.abs(w).sum()
amplitude = np.abs(np.convolve(x, w, mode="same"))
print(amplitude[int(round(${num(pos)} * sfreq))])  # amplitude at ${pos.toFixed(2)} s

# The same with MNE (same shape, MNE's scaling): power = |output|²
power = tfr_array_morlet(x[np.newaxis, np.newaxis], sfreq, freqs=[freq], n_cycles=n_cycles, output="power")
amplitude_mne = np.sqrt(power[0, 0, 0])
`;
}

/** ClassicInducedGamma: wavelets on single trials (total) vs on the ERP (evoked). */
export function inducedGammaCode(cond: 'coherent' | 'none', view: 'total' | 'evoked'): string {
  const name = cond === 'coherent' ? 'coherent' : 'no_triangle';
  const head = `import numpy as np
import mne
${eegbciEpochs({ names: ['coherent', 'no_triangle'], namesComment: 'Stand-ins for the two conditions: the left- and right-fist trials' })}
# epochs: your mne.Epochs with one event type per condition (the demo's trials are simulated)
ch = "Oz"                      # the channel to analyse
freqs = np.arange(20, 61, 2)   # 20–60 Hz in 2 Hz steps
ep = epochs["${name}"]
total = ep.compute_tfr("morlet", freqs=freqs, n_cycles=7, picks=ch, average=True)
`;
  if (view === 'total')
    return `${head}
# Wavelets on single trials: total power, in dB re. the pre-stimulus period
total.apply_baseline((-0.3, -0.1), mode="logratio")
total.data *= 10
total.plot(picks=ch, tmin=-0.3, tmax=0.6, vlim=(-8, 8), cmap="RdBu_r")
`;
  return `${head}
# Wavelets on the ERP: evoked power (phase-locked activity only)
evoked = ep.average().compute_tfr("morlet", freqs=freqs, n_cycles=7, picks=ch)
# Same reference as the total map: mean pre-stimulus *total* power at each frequency
ref = total.copy().crop(-0.3, -0.1).data.mean(axis=-1, keepdims=True)
evoked.data[:] = 10 * np.log10(evoked.data / ref)
evoked.plot(picks=ch, tmin=-0.3, tmax=0.6, vlim=(-8, 8), cmap="RdBu_r")
`;
}

const CT_FREQS = Array.from({ length: 58 }, (_, i) => 3 + i);

/** CyclesTradeoff: total power with the chosen n_cycles strategy, its resolution and edge zone. */
export function cyclesTradeoffCode(spec: CyclesSpec): string {
  const cyc = cyclesExpr(spec, false);
  const longest = longestWavelet(CT_FREQS, nCyclesValues(spec, CT_FREQS));
  return `import numpy as np
import mne
from mne.time_frequency import fwhm
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's 30 trials are simulated: 200 Hz, -0.5 to 3 s)
ch = "Cz"
freqs = np.arange(3, 61)    # 3–60 Hz in 1 Hz steps
n_cycles = ${cyc.expr}  # ${cyc.comment}
# Longest wavelet: ${num(longest, 1)} s. MNE raises an error if a wavelet is longer than the epoch${longest > 3.5 ? '\n# (the demo pads its 3.5 s epochs with zeros instead; use longer epochs or fewer cycles at low f)' : ''}.
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, picks=ch, average=True)
power.plot(picks=ch)  # raw power, no baseline, as in the demo

# Resolution at each frequency, and the edge zone shaded in the demo (±3 σt)
fwhm_t = fwhm(freqs, n_cycles)                              # s
fwhm_f = 2 * np.sqrt(2 * np.log(2)) * freqs / n_cycles      # Hz
edge = 3 * n_cycles / (2 * np.pi * freqs)                   # s at each end of the epoch
n = np.broadcast_to(n_cycles, freqs.shape)
for f in (6, 20, 40):
    i = f - 3
    print(f"{f} Hz: {n[i]:.1f} cycles, {1000 * fwhm_t[i]:.0f} ms / {fwhm_f[i]:.1f} Hz")
`;
}

/** EdgeDemo: zero padding, mirror padding, or a longer epoch cropped afterwards. */
export function edgeCode(pad: 'zero' | 'reflect' | 'longer', nCycles: number): string {
  const head = `import numpy as np
`;
  const setup = `freqs = np.arange(4, 31)   # 4–30 Hz in 1 Hz steps
n_cycles = ${num(nCycles, 1)}
`;
  if (pad === 'longer') {
    const longest = (10 * nCycles) / (2 * Math.PI * 4);
    const margin = Math.max(1, Math.ceil(((longest - 2) / 2) * 2) / 2);
    return `${head}import mne
${eegbciEpochs({ cuesOnly: true, epochs: false })}
# raw, events: your continuous data and events (the demo's signal is simulated, 200 Hz)
${setup}# Cut epochs ${num(margin, 1)} s longer on each side than the -0.5 to 1.5 s of interest${margin > 1 ? `
# (the demo adds 1 s; MNE needs the epoch to be longer than the longest wavelet, ${num(longest, 1)} s here)` : ''}
epochs = mne.Epochs(raw, events, tmin=${num(-0.5 - margin, 1)}, tmax=${num(1.5 + margin, 1)}, baseline=None, preload=True)
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
power.crop(-0.5, 1.5)  # the zero-padded edges are cut away
amplitude = np.sqrt(power.data)
`;
  }
  const mode = pad === 'zero' ? 'constant' : 'reflect';
  const comment =
    pad === 'zero'
      ? `# Zeros beyond the edges. When every wavelet fits in the epoch, compute_tfr does this itself:
#   power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
# but it refuses wavelets longer than the epoch (here up to ${num((10 * nCycles) / (2 * Math.PI * 4), 1)} s for a 2 s epoch),
# so pad explicitly with zeros, decompose, and crop back.`
      : `# Mirror the data at both edges (MNE has no option for this), decompose, and crop back.`;
  return `${head}import mne
from mne.time_frequency import tfr_array_morlet
${eegbciEpochs({ tmin: -0.5, tmax: 1.5 })}
# epochs: your mne.Epochs, -0.5 to 1.5 s (the demo's signal is simulated, 200 Hz)
${setup}${comment}
data = epochs.get_data()                    # (n_epochs, n_channels, n_times)
sfreq = epochs.info["sfreq"]
ext = int(np.ceil(5 * n_cycles / (2 * np.pi * freqs.min()) * sfreq))  # half the longest wavelet
ext = min(ext, data.shape[-1] - 1)
padded = np.pad(data, ((0, 0), (0, 0), (ext, ext)), mode="${mode}")
power = tfr_array_morlet(padded, sfreq, freqs=freqs, n_cycles=n_cycles, output="avg_power")
power = power[..., ext:-ext]                # (n_channels, n_freqs, n_times)
amplitude = np.sqrt(power)
`;
}

/** RealDataTFR: total power in dB on the EEGBCI motor data, with band time courses. */
export function realDataTFRCode(cond: 'right' | 'left', chan: 'C3' | 'C4', spec: CyclesSpec): string {
  const cyc = cyclesExpr(spec, true);
  return `import numpy as np

# epochs: PhysioNet EEG Motor Movement/Imagery Dataset (${EEGBCI_SOURCE}),
# loaded with mne.datasets.eegbci and epoched around the cues (event_id left/right, tmin=-2.5,
# tmax=7.0) as in ${EEGBCI_SCRIPT}
freqs = np.geomspace(4, 35, 28)
n_cycles = ${cyc.expr}  # ${cyc.comment}
power = epochs["${cond}"].compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, picks="${chan}", average=True)
power.apply_baseline((-1.5, -0.5), mode="logratio")  # log10(P / mean baseline)
power.data *= 10                                      # dB
power.crop(-1.0, 6.5)
power.plot(picks="${chan}", vlim=(-3, 3), cmap="RdBu_r")

# Band power over time (mean of the dB values in each band)
mu = power.data[0, (freqs >= 8) & (freqs <= 12)].mean(axis=0)
beta = power.data[0, (freqs >= 15) & (freqs <= 25)].mean(axis=0)
`;
}
