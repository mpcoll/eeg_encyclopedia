/**
 * MNE-Python code for the demos on the tf-introduction, evoked-induced and itc pages, built from
 * each demo's current controls. Simulated demos get the same analysis applied to the reader's own
 * epochs, after example data that make the snippet run (EEGBCI, see exampleData.ts); real-data demos
 * assume the EEGBCI epochs built by data/scripts/make_eegbci_data.py.
 */
import { eegbciEpochs } from './exampleData';

/** Number formatting for Python literals: always a float, trailing zeros removed. */
const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

const EEGBCI_COMMENT = `# epochs: PhysioNet EEG Motor Movement/Imagery Dataset (https://physionet.org/content/eegmmidb/1.0.0/),
# loaded with mne.datasets.eegbci; built as in data/scripts/make_eegbci_data.py: participants 1-10,
# runs 3, 7 and 11, average reference, 1-35 Hz, decimated to 80 Hz, event_id={"left": 2, "right": 3},
# tmin=-2.5, tmax=7.0, picks=["C3", "C4"], all participants pooled with mne.concatenate_epochs`;

/** WhyTFDemo: one trial, the ERP, the spectrum of the whole epoch and the time-frequency map. */
export function whyTFCode(p: { nTrials: number }): string {
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's trials are simulated at 250 Hz, -0.8 to 1.6 s)
pick = "Cz"  # a channel in your data
epochs = epochs[:${p.nTrials}]  # the number of trials in the demo

trial = epochs.get_data(picks=pick)[0, 0]  # 1. one trial
erp = epochs.average(picks=pick)  # 2. the average of the trials (the ERP)

# 3. power spectrum of the whole epoch: Hann-windowed periodogram of each trial, averaged
n_times = len(epochs.times)
spectrum = epochs.compute_psd(method="welch", picks=pick, fmax=60, n_fft=n_times, window="hann").average()

# 4. time-frequency power: transform each trial, then average (total power)
# (the longest wavelet, 7 cycles at 3 Hz, lasts ~3.7 s: the epochs must be at least that long)
freqs = np.geomspace(3, 60, 36)
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=7.0, picks=pick, average=True)
power.apply_baseline(baseline=(-0.5, -0.15), mode="logratio")  # log10(P / mean baseline)
power.data *= 10  # dB
power.plot(picks=pick, tmin=-0.5, tmax=1.4, vlim=(-6, 6), cmap="RdBu_r")
`;
}

/** UncertaintyDemo: time and frequency FWHM of MNE's Morlet wavelets at the current settings. */
export function uncertaintyCode(p: { mode: 'duration' | 'cycles'; dur: number; cycles: number; freq: number }): string {
  const cyc =
    p.mode === 'cycles'
      ? `n_cycles = ${num(p.cycles, 1)}  # fixed number of cycles: the window shortens as frequency rises`
      : `fwhm = ${num(p.dur, 2)}  # fixed duration (s): the same window at every frequency
n_cycles = freqs * fwhm * np.pi / np.sqrt(2 * np.log(2))  # cycles that give this FWHM`;
  return `import numpy as np
from mne.time_frequency import morlet

sfreq = 1000.0
freqs = np.arange(3.0, 51.0)
${cyc}

# Full width at half maximum of the Gaussian window, in time and in frequency
fwhm_t = n_cycles * np.sqrt(2 * np.log(2)) / (np.pi * freqs)  # s
fwhm_f = 4 * np.log(2) / (np.pi * fwhm_t)  # Hz; fwhm_t * fwhm_f = 4 ln 2 / pi ≈ 0.883

# Check at ${p.freq} Hz by measuring MNE's wavelet
k = np.flatnonzero(freqs == ${num(p.freq, 1)})[0]
w = morlet(sfreq, [freqs[k]], n_cycles=np.broadcast_to(n_cycles, freqs.shape)[k])[0]
env = np.abs(w)
measured_t = (env >= env.max() / 2).sum() / sfreq
spec = np.abs(np.fft.fft(w, 2**16))  # the wavelet is complex: one peak, at +freq
f = np.fft.fftfreq(2**16, 1 / sfreq)
measured_f = np.ptp(f[spec >= spec.max() / 2])
print(f"{fwhm_t[k] * 1000:.0f} ms / {fwhm_f[k]:.2f} Hz (measured {measured_t * 1000:.0f} ms / {measured_f:.2f} Hz)")

# The same settings in a decomposition of your epochs:
# power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
`;
}

/** ClassicERD: band power (filter, squared Hilbert envelope, averaged) as % change, and the ERP. */
export function classicERDCode(p: { cond: 'left' | 'right'; chan: 'C3' | 'C4' }): string {
  return `import numpy as np
import mne

${EEGBCI_COMMENT}
ep = epochs["${p.cond}"].copy().pick("${p.chan}")
erp = ep.average()  # top panel: the ERP

ref = (-1.5, -0.5)  # reference period (s)
erd = {}
for name, (l_freq, h_freq) in {"mu": (8.0, 12.0), "beta": (16.0, 24.0)}.items():
    trans = (h_freq - l_freq) / 2  # transition bands: half the pass band, as in the demo
    band = ep.copy().filter(l_freq, h_freq, l_trans_bandwidth=trans, h_trans_bandwidth=trans, phase="zero")
    band.apply_hilbert(envelope=True)  # amplitude envelope of each trial
    power = (band.get_data()[:, 0, :] ** 2).mean(axis=0)  # square, then average over trials
    in_ref = (band.times >= ref[0]) & (band.times <= ref[1])
    erd[name] = 100 * (power / power[in_ref].mean() - 1)  # % change from the reference period
# (the demo filters each epoch, as here; filtering the continuous data before epoching avoids
#  edge effects near the start and end of the epoch)
`;
}

/** EvokedInducedExplorer: total, evoked and induced power, all in dB re. total baseline power. */
export function evokedInducedCode(p: { nTrials: number }): string {
  const floor = (-10 * Math.log10(p.nTrials)).toFixed(1);
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's ${p.nTrials} trials are simulated at 250 Hz)
# The longest wavelet (6 cycles at 3 Hz) lasts ~3.2 s: the epochs must be at least that long.
freqs = np.geomspace(3, 60, 30)
kw = dict(method="morlet", freqs=freqs, n_cycles=6.0)

total = epochs.compute_tfr(**kw, average=True)  # transform each trial, then average
evoked = epochs.average().compute_tfr(**kw)  # transform the ERP
induced = epochs.copy().subtract_evoked().compute_tfr(**kw, average=True)  # remove the ERP first

# dB relative to total power in the baseline, at each frequency: one reference for all three maps
base = (total.times >= -0.5) & (total.times <= -0.2)
ref = total.data[..., base].mean(axis=-1, keepdims=True)
total_db, evoked_db, induced_db = (10 * np.log10(p.data / ref) for p in (total, evoked, induced))
# Away from the response, the evoked map holds the noise left in the average:
# about -10 * log10(n_trials) = ${floor} dB with ${p.nTrials} trials
`;
}

/** ClassicIntertrialVariance: 8–12 Hz band power vs inter-trial variance, % change. */
export function intertrialVarianceCode(): string {
  return `import numpy as np
import mne
${eegbciEpochs({ tmin: -2.0, tmax: 3.0 })}
# epochs: your mne.Epochs (the demo's 80 trials are simulated at 128 Hz, -2 to 3 s)
ep = epochs.copy().pick("Cz")  # one channel


def band_power(ep):
    """8-12 Hz power of each trial (squared Hilbert envelope), averaged over trials."""
    band = ep.copy().filter(8.0, 12.0, l_trans_bandwidth=2.0, h_trans_bandwidth=2.0, phase="zero")
    band.apply_hilbert(envelope=True)
    return (band.get_data()[:, 0, :] ** 2).mean(axis=0)


bp = band_power(ep)  # band power: square each trial, then average
itv = band_power(ep.copy().subtract_evoked())  # inter-trial variance: remove the average first

in_ref = (ep.times >= -1.5) & (ep.times <= -0.5)
bp_pct, itv_pct = (100 * (p / p[in_ref].mean() - 1) for p in (bp, itv))  # % change
`;
}

/** PhaseCircleDemo: ITC, PPC, Rayleigh test and the bias of ITC for N phases. */
export function phaseCircleCode(p: { n: number; kappa: number }): string {
  const draw =
    p.kappa > 0
      ? `phases = vonmises.rvs(kappa, loc=0.6, size=n_trials, random_state=rng)  # von Mises around 0.6 rad`
      : `phases = rng.uniform(-np.pi, np.pi, n_trials)  # concentration 0: uniformly random phases`;
  return `import numpy as np
from scipy.special import i0, i1
from scipy.stats import vonmises

rng = np.random.default_rng()
n_trials, kappa = ${p.n}, ${num(p.kappa, 1)}
${draw}

itc = np.abs(np.mean(np.exp(1j * phases)))  # length of the mean vector
ppc = (n_trials * itc**2 - 1) / (n_trials - 1)  # unbiased estimate of ITC² (Vinck et al., 2010)
rayleigh_z = n_trials * itc**2
p = np.exp(-rayleigh_z)  # Rayleigh test, large-N approximation
bias = np.sqrt(np.pi / (4 * n_trials))  # expected ITC of random phases
true_itc = i1(kappa) / i0(kappa)  # population ITC of this von Mises distribution

# From EEG: the phase of each trial at one time and frequency, e.g.
# tfr = epochs.compute_tfr("morlet", freqs=[6.0], n_cycles=5.0, output="complex")
# phases = np.angle(tfr.data[:, 0, 0, np.argmin(np.abs(tfr.times - 0.2))])  # channel 0, 6 Hz, 0.2 s
# or directly: power, itc = epochs.compute_tfr(..., average=True, return_itc=True)
`;
}

/** ITCMapDemo: ITC or PPC maps of a random subset of right-fist trials. */
export function itcMapCode(p: { nTrials: number; nTotal: number; measure: 'itc' | 'ppc'; chan: 'C3' | 'C4' }): string {
  const subset =
    p.nTrials >= p.nTotal
      ? `ep = epochs["right"]  # all ${p.nTotal} right-fist trials`
      : `rng = np.random.default_rng()
ep = epochs["right"]
ep = ep[np.sort(rng.choice(len(ep), ${p.nTrials}, replace=False))]  # a random subset of ${p.nTrials} trials`;
  const show =
    p.measure === 'itc'
      ? `itc.plot(picks="${p.chan}", tmin=-0.6, tmax=1.6, vlim=(0, 0.25), cmap="viridis")`
      : `ppc = itc.copy()
ppc.data = (n * itc.data**2 - 1) / (n - 1)  # PPC: unbiased estimate of ITC² (Vinck et al., 2010)
ppc.plot(picks="${p.chan}", tmin=-0.6, tmax=1.6, vlim=(-0.04, 0.04), cmap="RdBu_r")`;
  return `import numpy as np
import mne

${EEGBCI_COMMENT}
${subset}
n = len(ep)

freqs = np.geomspace(3, 35, 26)
n_cycles = np.geomspace(3, 8, len(freqs))  # 3 -> 8 cycles
power, itc = ep.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, picks="${p.chan}", average=True, return_itc=True)
${show}

bias = np.sqrt(np.pi / (4 * n))  # expected ITC of random phases
critical = np.sqrt(-np.log(0.05) / n)  # Rayleigh p < 0.05 at one point, uncorrected
`;
}

/** ClassicPhaseReset: ERP, ITC and power at 10 Hz. */
export function phaseResetCode(): string {
  return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's 100 trials per model are simulated at 250 Hz, -1 to 1.5 s)
pick = "Cz"
erp = epochs.average(picks=pick)
power, itc = epochs.compute_tfr(
    "morlet", freqs=[10.0], n_cycles=5.0, picks=pick, average=True, return_itc=True
)
power.apply_baseline(baseline=(-0.6, -0.2), mode="logratio")
power.data *= 10  # dB re. baseline
# A phase reset raises ITC without raising power; an added evoked response raises both.
`;
}

/** PhaseIntroDemo: the complex Morlet coefficient of each trial at one frequency, its amplitude and phase. */
export function phaseIntroCode(p: { source: 'sim' | 'real'; freq: number; nCycles: number; tCursor: number; trial: number }): string {
  const head =
    p.source === 'real'
      ? `
${EEGBCI_COMMENT}
epochs = epochs["right"]
pick = "C3"`
      : `${eegbciEpochs()}
# epochs: your mne.Epochs (the demo's trials are simulated)
pick = "Cz"  # a channel in your data`;
  return `import numpy as np
import mne
${head}
freq, n_cycles = ${num(p.freq, 1)}, ${num(p.nCycles, 1)}

# Complex Morlet coefficients of every trial (output="complex" needs average=False)
tfr = epochs.compute_tfr("morlet", freqs=[freq], n_cycles=n_cycles, picks=pick,
                         output="complex", average=False)
z = tfr.get_data()[:, 0, 0, :]  # (n_trials, n_times)

# MNE's wavelets have unit energy; rescale so that a sinusoid of amplitude A gives |z| = A (as in the demo)
w = mne.time_frequency.morlet(epochs.info["sfreq"], [freq], n_cycles=n_cycles)[0]
z = z * 2 / np.abs(w).sum() * 1e6  # volts -> µV

component = z.real       # the ${num(p.freq, 1)} Hz component of each trial
amplitude = np.abs(z)    # its envelope
phase = np.angle(z)      # radians: 0 = peak, ±pi = trough, -pi/2 = rising zero crossing

i = np.argmin(np.abs(tfr.times - ${num(p.tCursor, 2)}))  # the time of interest
k = ${p.trial - 1}  # trial ${p.trial}
print(f"trial ${p.trial}: amplitude {amplitude[k, i]:.1f} µV, phase {np.degrees(phase[k, i]):.0f} deg")
itc = np.abs(np.mean(np.exp(1j * phase[:, i])))  # length of the mean unit vector
print(f"ITC across {len(phase)} trials: {itc:.2f}")
`;
}
