/**
 * MNE-Python (and SciPy) code for the demos on the STFT, filter-Hilbert and multitaper pages,
 * built from each demo's current settings. Checked with the MNE version in src/data/versions.ts.
 * Example data (EEGBCI, see exampleData.ts, or ERP CORE where the code needs more than 160 Hz
 * sampling) make each snippet run as copied.
 */
import type { STFTWindow } from '../../../../lib/dsp/kernels';
import { hilbertDesign } from '../../../../lib/dsp/kernels';
import { eegbciEpochs } from './exampleData';

/** Example data sampled fast enough for high gamma: MNE's copy of one ERP CORE recording. */
const ERPCORE_RAW = `# Example data: one ERP CORE participant, flankers task (MNE's copy of the BioSemi recording, 1024 Hz)
raw = mne.io.read_raw(mne.datasets.erp_core.data_path() / "ERP-CORE_Subject-001_Task-Flankers_eeg.fif", preload=True)
`;

/** Python float literal with at most `d` decimals (always with a decimal point). */
const num = (v: number, d = 2) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};
const ms = (s: number) => Math.round(s * 1000);

/* ---------- STFT page ---------- */

/** ClassicERSP: 500 ms Hann STFT, 2–40 Hz, raw power or ERSP (dB re. -0.9 to -0.3 s). */
export function erspCode(view: 'raw' | 'ersp'): string {
  const last =
    view === 'raw'
      ? `power_db = 10 * np.log10(power)  # raw power (dB): dominated by the 1/f background and alpha`
      : `ref = power[:, (times >= -0.9) & (times <= -0.3)].mean(axis=1, keepdims=True)
ersp = 10 * np.log10(power / ref)  # ERSP: dB relative to the pre-stimulus period`;
  return `import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann
import mne
${eegbciEpochs()}
# epochs: an mne.Epochs object (MNE has no STFT time-frequency function; SciPy does it)
sfreq = epochs.info["sfreq"]
win_len = int(round(0.5 * sfreq)) | 1  # 500 ms, odd length
window = hann(win_len + 2)[1:-1]  # Hann window without its zero end points (as in the demo)
stft = ShortTimeFFT(window, hop=1, fs=sfreq, mfft=2 * int(sfreq), scale_to="magnitude")  # 0.5 Hz bins
x = epochs.get_data(picks="C3")[:, 0, :]
power = stft.spectrogram(x).mean(axis=0)  # power on each trial, then the average
freqs, times = stft.f, stft.t(x.shape[-1]) + epochs.tmin
keep_f = (freqs >= 2) & (freqs <= 40)
keep_t = (times >= epochs.tmin) & (times <= epochs.tmax)
power, freqs, times = power[keep_f][:, keep_t], freqs[keep_f], times[keep_t]
${last}
`;
}

const WINDOW_CODE: Record<STFTWindow, { imp: string; line: string }> = {
  rect: { imp: '', line: 'window = np.ones(win_len)  # rectangular: no taper' },
  hann: { imp: 'from scipy.signal.windows import hann\n', line: 'window = hann(win_len + 2)[1:-1]  # Hann without its zero end points (as in the demo)' },
  gaussian: { imp: 'from scipy.signal.windows import gaussian\n', line: 'window = gaussian(win_len, std=win_len / 6)  # Gaussian, SD = 1/6 of the window' },
};

/** STFTExplorer: spectrogram of one trial with the chosen window, and the window's leakage. */
export function stftExplorerCode(win: number, shape: STFTWindow): string {
  const w = WINDOW_CODE[shape];
  return `import numpy as np
from scipy.signal import ShortTimeFFT
${w.imp}import mne
${eegbciEpochs()}
# epochs: an mne.Epochs object; the demo shows one trial
sfreq = epochs.info["sfreq"]
win_len = int(round(${num(win)} * sfreq)) | 1  # ${ms(win)} ms, odd length
${w.line}
stft = ShortTimeFFT(window, hop=1, fs=sfreq, mfft=2 * int(sfreq), scale_to="magnitude")  # 0.5 Hz bins
x = epochs.get_data(picks="C3")[0, 0, :]  # first trial
power = stft.spectrogram(x)  # (n_freqs, n_times)
freqs, times = stft.f, stft.t(len(x)) + epochs.tmin
power_db = 10 * np.log10(power / power.max())  # dB re. peak, as in the demo

# The window's frequency response (side lobes = leakage), in dB re. its peak
response = np.abs(np.fft.rfft(window, 16 * int(sfreq)))
response_db = 20 * np.log10(response / response.max() + 1e-12)
response_freqs = np.fft.rfftfreq(16 * int(sfreq), 1 / sfreq)  # distance from the analysed frequency (Hz)
`;
}

/* ---------- Filter-Hilbert page ---------- */

/** Arguments of raw.filter() for the demo's pass band (same design as hilbertKernel). */
function filterArgs(sfreq: number, fc: number, bw: number) {
  const d = hilbertDesign(sfreq, fc, bw);
  const lFreq = d.lFreq > 0 ? num(d.lFreq) : 'None';
  const lTrans = d.lFreq > 0 ? `l_trans_bandwidth=${num(d.lTrans)}, ` : '';
  const minTrans = d.lFreq > 0 ? Math.min(d.lTrans, d.hTrans) : d.hTrans;
  return { d, lFreq, hFreq: num(d.hFreq), trans: `${lTrans}h_trans_bandwidth=${num(d.hTrans)}`, seconds: 3.3 / minTrans };
}

/** HilbertExplorer: band-pass filter (MNE FIR), analytic signal, envelope and phase. */
export function hilbertExplorerCode(fc: number, bw: number, noFilter: boolean): string {
  if (noFilter)
    return `import numpy as np
import mne
${eegbciEpochs({ cuesOnly: true, epochs: false })}
# raw: continuous mne.io.Raw; events: the event array
# No band-pass filter: the "envelope" and "phase" of a broadband signal mix all its rhythms
# and are not those of any one oscillation. Shown only for comparison.
analytic = raw.copy().load_data().apply_hilbert(envelope=False)  # complex analytic signal
epochs = mne.Epochs(analytic, events, tmin=-1.0, tmax=5.0, baseline=None, preload=True)
z = epochs.get_data(picks="C3")  # complex, (n_trials, 1, n_times)
envelope, phase = np.abs(z), np.angle(z)
`;
  const a = filterArgs(250, fc, bw);
  const lowNote = a.d.lFreq > 0 ? '' : '  # lower edge below 1 Hz: low-pass only';
  return `import numpy as np
import mne
${eegbciEpochs({ cuesOnly: true, epochs: false })}
# raw: continuous mne.io.Raw; events: the event array
# Filter the continuous data before epoching, so the filter's edge effects fall outside the epochs.
band = raw.copy().load_data().filter(
    ${a.lFreq}, ${a.hFreq},${lowNote}
    ${a.trans},  # half the pass band, at least 1 Hz
    phase="zero",  # Hamming-windowed FIR (firwin), about ${num(a.seconds, 2)} s long
)
band.apply_hilbert(envelope=False)  # complex analytic signal
epochs = mne.Epochs(band, events, tmin=-1.0, tmax=5.0, baseline=None, preload=True)
z = epochs.get_data(picks="C3")  # complex, (n_trials, 1, n_times)
envelope = np.abs(z)  # amplitude envelope (square it for power)
phase = np.angle(z)  # radians, -pi to pi

# The filter itself: frequency response and length
sfreq = raw.info["sfreq"]
h = mne.filter.create_filter(None, sfreq, ${a.lFreq}, ${a.hFreq}, ${a.trans})
mne.viz.plot_filter(h, sfreq)
`;
}

/** ClassicPAC: theta phase and high-gamma amplitude by filter-Hilbert, binned (Tort MI, MVL). */
export function pacCode(): string {
  const th = filterArgs(500, 6, 4);
  const hg = filterArgs(500, 115, 70);
  return `import numpy as np
import mne

${ERPCORE_RAW}
# raw: continuous mne.io.Raw sampled above 370 Hz (the high-gamma filter reaches 185 Hz)
x = raw.copy().load_data().pick("C3")
theta = x.copy().filter(${th.lFreq}, ${th.hFreq}, ${th.trans})  # ${th.lFreq}-${th.hFreq} Hz
gamma = x.copy().filter(${hg.lFreq}, ${hg.hFreq}, ${hg.trans})  # ${hg.lFreq}-${hg.hFreq} Hz
phase = np.angle(theta.apply_hilbert(envelope=False).get_data()[0])  # theta phase
amp = gamma.apply_hilbert(envelope=True).get_data()[0]  # high-gamma amplitude
edge = int(2 * x.info["sfreq"])  # drop 2 s at each end (filter edge effects)
phase, amp = phase[edge:-edge], amp[edge:-edge]

# Mean amplitude in 18 phase bins, normalized to a distribution
n_bins = 18
bins = np.minimum(((phase + np.pi) / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
p = np.array([amp[bins == b].mean() for b in range(n_bins)])
p /= p.sum()
mi = np.sum(p * np.log(p * n_bins)) / np.log(n_bins)  # Tort et al. (2010) modulation index
mvl = np.abs(np.mean(amp * np.exp(1j * phase))) / amp.mean()  # normalized mean vector length
# MNE has no phase-amplitude coupling function; test MI against surrogates
# (e.g. amplitude shifted in time relative to phase) before interpreting it.
`;
}

/* ---------- Multitaper page ---------- */

/** ClassicSustainedGamma: Morlet 7 cycles, or Morlet below 30 Hz and multitapers above. */
export function sustainedGammaCode(method: 'morlet' | 'multitaper', nTrials: number): string {
  const head = `import numpy as np
import mne

${ERPCORE_RAW}events, event_id = mne.events_from_annotations(raw)
stimuli = {name: code for name, code in event_id.items() if name.startswith("stimulus")}
epochs = mne.Epochs(raw, events, stimuli, tmin=-1.0, tmax=2.6, baseline=None)  # trials are read when used

# epochs: an mne.Epochs object (the demo uses simulated trials: -1 to 2.6 s)
ep = epochs[:${nTrials}]  # the first ${nTrials} trials
freqs = np.geomspace(5, 100, 40)
`;
  const tail = `power.apply_baseline((-0.6, -0.2), mode="logratio")
power.data *= 10  # dB
power.plot(picks="C3", tmin=-0.6, tmax=2.2, vlim=(-6, 6), cmap="RdBu_r")
`;
  if (method === 'morlet')
    return `${head}power = ep.compute_tfr("morlet", freqs=freqs, n_cycles=7.0, average=True)
${tail}`;
  return `${head}low, high = freqs[freqs < 30], freqs[freqs >= 30]
p_low = ep.compute_tfr("morlet", freqs=low, n_cycles=7.0, average=True)
p_high = ep.compute_tfr(
    "multitaper",
    freqs=high,
    n_cycles=high * 0.4,  # constant 400 ms window
    time_bandwidth=8.0,  # 7 tapers, ±10 Hz smoothing
    average=True,
)
# One map; the methods scale power differently, which the baseline normalization removes
power = mne.time_frequency.AverageTFRArray(
    info=p_low.info,
    data=np.concatenate([p_low.data, p_high.data], axis=1),
    times=p_low.times,
    freqs=freqs,
    nave=p_low.nave,
)
${tail}`;
}

/** MultitaperVariance: spectrum of one 500 ms segment, one Hann taper vs multitapers. */
export function multitaperVarianceCode(tb: number): string {
  const K = Math.max(1, Math.floor(tb - 1));
  return `import numpy as np
from scipy.signal import periodogram
import mne
from mne.time_frequency import psd_array_multitaper

${ERPCORE_RAW}events, _ = mne.events_from_annotations(raw)
sfreq = raw.info["sfreq"]
start = events[events[:, 2] >= 3][0, 0]  # the first stimulus (codes 3-6; 1-2 are responses)
x = raw.get_data(picks="C3", start=start, stop=start + int(0.5 * sfreq))[0]

# x: 500 ms of one channel on one trial (1-D array); sfreq: its sampling rate
# One Hann taper
f_hann, p_hann = periodogram(x, sfreq, window="hann", nfft=4 * len(x))
# Multitapers: time-bandwidth ${tb} on 0.5 s -> W = ${tb} / (2 x 0.5 s) = ±${tb} Hz, ${K} taper${K > 1 ? 's' : ''}
p_mt, f_mt = psd_array_multitaper(
    x,
    sfreq,
    fmin=20,
    fmax=94,
    bandwidth=${num(tb)} / (len(x) / sfreq),  # full bandwidth 2W (Hz) = time_bandwidth / duration
    adaptive=False,
    low_bias=True,  # keep tapers with concentration > 0.9
)
p_mt_db, p_hann_db = 10 * np.log10(p_mt), 10 * np.log10(p_hann)
# MNE weights the tapers by their concentration; the demo averages them equally (nearly the same).
`;
}

/** TaperExplorer: DPSS tapers, their concentration, spectra and the combined response. */
export function taperExplorerCode(win: number, tb: number): string {
  const K = Math.max(1, Math.floor(tb - 1));
  return `import numpy as np
from mne.time_frequency import dpss_windows

sfreq = 250.0
n = int(round(${num(win)} * sfreq))  # ${ms(win)} ms window
n_keep = ${K}  # tfr_array_multitaper uses floor(time_bandwidth - 1) tapers
tapers, concentration = dpss_windows(n, ${num(tb / 2)}, n_keep + 2, sym=False, low_bias=False)  # NW = time_bandwidth / 2
kept = (np.arange(len(tapers)) < n_keep) & (concentration > 0.9)  # as MNE does
half_bandwidth = ${num(tb)} / (2 * n / sfreq)  # W (Hz)

# Spectra of the tapers (dB re. the first taper's peak) and the combined response
spectra = np.abs(np.fft.rfft(tapers, 4096, axis=1)) ** 2
freqs = np.fft.rfftfreq(4096, 1 / sfreq)
spectra_db = 10 * np.log10(spectra / spectra[0].max() + 1e-15)
combined = spectra[kept].mean(axis=0)
combined /= combined.max()
`;
}
