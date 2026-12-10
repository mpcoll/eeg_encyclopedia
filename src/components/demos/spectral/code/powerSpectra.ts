/**
 * MNE-Python code for the demos on the power-spectra page, built from each demo's current controls.
 * Real-data demos load the resting-state runs of the PhysioNet EEG Motor Movement/Imagery dataset as
 * data/scripts/make_eegbci_rest_data.py does.
 */

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export const REST_LOADER = `import numpy as np
import mne
from mne.datasets import eegbci

# Resting-state EEG from the PhysioNet EEG Motor Movement/Imagery Dataset
# (https://physionet.org/content/eegmmidb/1.0.0/): run 1 = eyes open, run 2 = eyes closed.
# As in the demo (data/scripts/make_eegbci_rest_data.py): first 60 s, average reference over the
# 64 electrodes, 0.5 Hz high-pass, no notch filter.
RUNS = {"open": 1, "closed": 2}


def load_rest(subject, run):
    (fname,) = eegbci.load_data(subject, [run], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)  # "O1.." -> "O1"
    raw.set_eeg_reference("average")
    raw.filter(0.5, None)
    return raw.crop(0, 60, include_tmax=False)  # 9600 samples at 160 Hz
`;

export type PSMethod = 'welch' | 'periodogram' | 'multitaper';
export type PSWindow = 'hann' | 'hamming' | 'boxcar';

export interface ExplorerCodeParams {
  method: PSMethod;
  /** Participant number (1–20) or null for the average of all 20. */
  subject: number | null;
  channel: string;
  segSec: number;
  overlap: number; // fraction 0 or 0.5
  window: PSWindow;
  average: 'mean' | 'median';
  pgWindow: PSWindow;
  /** Multitaper bandwidth in Hz, or null for MNE's default (time-half-bandwidth 4). */
  bandwidth: number | null;
  fmax: number;
}

function psdCall(p: ExplorerCodeParams, sfreq: number): string {
  const common = `fmin=0.5, fmax=${num(p.fmax, 1)}, picks="${p.channel}"`;
  if (p.method === 'welch') {
    const n = Math.round(p.segSec * sfreq);
    return `raw.compute_psd(
        method="welch", ${common},
        n_fft=${n}, n_per_seg=${n},  # ${num(p.segSec, 2)} s segments: bins every ${num(sfreq / n, 3)} Hz
        n_overlap=${Math.round(n * p.overlap)},  # ${Math.round(p.overlap * 100)}% overlap
        window="${p.window}", average="${p.average}",
    )`;
  }
  if (p.method === 'periodogram') {
    return `raw.compute_psd(
        method="welch", ${common},
        n_fft=raw.n_times, n_per_seg=raw.n_times,  # one segment: the periodogram of all 60 s
        window="${p.pgWindow}",
    )`;
  }
  return `raw.compute_psd(
        method="multitaper", ${common},${p.bandwidth === null ? '' : `\n        bandwidth=${num(p.bandwidth, 2)},  # full width of the smoothing (Hz)`}
        normalization="full",  # a density in V²/Hz, comparable with Welch (the default "length" is sfreq times larger)
    )`;
}

export function explorerCode(p: ExplorerCodeParams, sfreq = 160): string {
  const subjects = p.subject === null ? 'range(1, 21)' : `[${p.subject}]`;
  return `${REST_LOADER}
psd = {}
for cond, run in RUNS.items():
    spectra = []
    for subject in ${subjects}:
        raw = load_rest(subject, run)
        spectrum = ${psdCall(p, sfreq)}
        spectra.append(spectrum.get_data()[0])  # V²/Hz
    psd[cond] = np.mean(spectra, axis=0)${p.subject === null ? '  # average of the 20 participants' : ''}
freqs = spectrum.freqs
psd_db = {c: 10 * np.log10(p * 1e12) for c, p in psd.items()}  # dB re 1 µV²/Hz

alpha = (freqs >= 8) & (freqs < 13)  # COBIDAS MEEG alpha band: 8 to <13 Hz
total = (freqs >= 1) & (freqs <= 40)
for cond in RUNS:
    print(cond, "alpha power:", psd[cond][alpha].mean() * 1e12, "µV²/Hz")
    print(cond, "relative alpha (share of 1-40 Hz):", psd[cond][alpha].sum() / psd[cond][total].sum())
print("eyes closed / open:", psd["closed"][alpha].mean() / psd["open"][alpha].mean())
`;
}

export interface LeakageCodeParams {
  dur: number;
  window: 'boxcar' | 'hann' | 'hamming' | 'blackman';
  pad: number;
  f2: number;
  a2db: number;
}

export function leakageCode(p: LeakageCodeParams, sfreq: number, f1: number): string {
  return `import numpy as np
from scipy.signal import periodogram

sfreq = ${num(sfreq, 1)}
t = np.arange(int(${num(p.dur, 2)} * sfreq)) / sfreq  # ${num(p.dur, 2)} s of data
x = np.sin(2 * np.pi * ${num(f1, 2)} * t) + 10 ** (${num(p.a2db, 1)} / 20) * np.sin(2 * np.pi * ${num(p.f2, 2)} * t)

# Windowed periodogram, zero-padded to ${p.pad} × the data length
freqs, psd = periodogram(x, fs=sfreq, window="${p.window}", nfft=${p.pad} * len(t), scaling="density")
psd_db = 10 * np.log10(psd / psd.max())  # dB re the peak

print("frequency resolution 1/T:", 1 / (len(t) / sfreq), "Hz; bin spacing:", freqs[1], "Hz")

# The same in MNE (one segment covering the data, a longer FFT for zero-padding):
# from mne.time_frequency import psd_array_welch
# psd, freqs = psd_array_welch(x, sfreq, n_fft=${p.pad} * len(t), n_per_seg=len(t), window="${p.window}")
`;
}

export function zeroPadCode(p: { dur: number; k: number; f2: number }, sfreq: number, f1: number, phase2: number): string {
  return `import numpy as np
from scipy.signal import find_peaks
from mne.time_frequency import psd_array_welch

sfreq = ${num(sfreq, 1)}
T, k = ${num(p.dur, 2)}, ${p.k}  # recorded data (s), padding / lengthening factor
n = int(T * sfreq)


def two_sines(n_samples):
    t = np.arange(n_samples) / sfreq
    return np.sin(2 * np.pi * ${num(f1, 2)} * t) + np.sin(2 * np.pi * ${num(p.f2, 2)} * t + ${num(phase2, 2)})


def spectrum_db(x, n_fft):
    # One Hann-windowed segment covering the data; n_fft > len(x) zero-pads it
    psd, freqs = psd_array_welch(x, sfreq, fmin=6, fmax=15, n_fft=n_fft, n_per_seg=len(x),
                                 n_overlap=0, window="hann", verbose=False)
    return freqs, 10 * np.log10(psd / psd.max())


for label, x in [("zero-padded", two_sines(n)), ("recorded longer", two_sines(n * k))]:
    freqs, db = spectrum_db(x, n_fft=n * k)  # same number of bins in both cases
    peaks, _ = find_peaks(db, height=-20)
    print(f"{label:>16}: bin spacing {freqs[1] - freqs[0]:.3f} Hz, "
          f"resolution ~{1 / (len(x) / sfreq):.3f} Hz, peaks at {np.round(freqs[peaks], 3)} Hz")
`;
}

export function bergerCode(p: { subject: number; channel: string }): string {
  return `${REST_LOADER}
alpha_ratio = {}
psd = {"open": [], "closed": []}
for subject in range(1, 21):
    alpha = {}
    for cond, run in RUNS.items():
        raw = load_rest(subject, run)
        spectrum = raw.compute_psd(method="welch", fmin=1.0, fmax=40.0, picks=["O1", "O2"],
                                   n_fft=320, n_per_seg=320, n_overlap=160, window="hann")
        p = spectrum.get_data().mean(axis=0)  # mean of O1 and O2 (V²/Hz)
        psd[cond].append(p)
        freqs = spectrum.freqs
        alpha[cond] = p[(freqs >= 8) & (freqs < 13)].mean()  # alpha: 8 to <13 Hz
    alpha_ratio[subject] = alpha["closed"] / alpha["open"]

ratios = np.array(list(alpha_ratio.values()))
print("median eyes closed / open alpha power:", np.median(ratios))
print("participants with more alpha with eyes closed:", (ratios > 1).sum(), "of", len(ratios))
grand = {c: 10 * np.log10(np.mean(v, axis=0) * 1e12) for c, v in psd.items()}  # dB re 1 µV²/Hz

# A few seconds of raw EEG, as Berger looked at it (participant ${p.subject}, ${p.channel})
for cond, run in RUNS.items():
    load_rest(${p.subject}, run).plot(picks="${p.channel}", start=10, duration=4, scalings=dict(eeg=50e-6))
`;
}
