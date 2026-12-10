/**
 * MNE-Python code for the demos on the "Resampling" page, built from each demo's current controls.
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';

/** ERP CORE N170 epochs of one participant at PO8, as in the demo (non-flagged, -100 to 300 ms). */
function n170Loader(subject: number): string {
  return `${erpcoreLoader('N170', [subject])}


def n170_epochs(subject):
    """PO8 epochs the authors kept, faces (event 1) and cars (event 2), baseline -200 to 0 ms, -100 to 300 ms."""
    epochs, bins, flagged = load_erpcore("N170", subject)
    cond = np.array([1 if 1 in b else 2 if 2 in b else 0 for b in bins])
    keep = np.flatnonzero((cond > 0) & ~flagged)
    ep = epochs[keep].pick(["PO8"]).apply_baseline((-0.2, 0)).crop(-0.098, 0.297)  # 102 samples, -97.7 to 296.9 ms
    events = ep.events.copy()
    events[:, 2] = cond[keep]
    return mne.EpochsArray(ep.get_data(), ep.info, events, tmin=ep.tmin, event_id=dict(faces=1, cars=2), verbose="error")
`;
}

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** Resample-then-epoch vs epoch-then-resample on a simulated 1000 Hz recording. */
export function jitterCode(p: { fsNew: number; kind: 'erp' | 'ssr' }): string {
  const resp =
    p.kind === 'ssr'
      ? `def response(t):
    """40 Hz steady-state response (1 µV) with a 50 ms onset ramp, in volts."""
    env = np.where(t < 0.05, 0.5 - 0.5 * np.cos(np.pi * t / 0.05), 1.0)
    return np.where(t >= 0, env * np.sin(2 * np.pi * 40 * t), 0.0) * 1e-6`
      : `def response(t):
    """P1 (+3 µV at 100 ms) and N1 (-5 µV at 170 ms), in volts."""
    g = lambda mu, sd: np.exp(-((t - mu) ** 2) / (2 * sd**2))
    return (3 * g(0.10, 0.015) - 5 * g(0.17, 0.020)) * 1e-6`;
  const summary =
    p.kind === 'ssr'
      ? `    data = ep.get_data(units="uV")[:, 0]
    t = ep.times
    steady = t >= 0.1
    ref = np.exp(-2j * np.pi * 40 * t[steady])
    trial_phase = np.angle(data[:, steady] @ ref)  # 40 Hz phase of each epoch
    itc = np.abs(np.mean(np.exp(1j * trial_phase)))
    amp = np.abs(data.mean(0)[steady] @ ref) / np.abs(response(t[steady]) * 1e6 @ ref)
    print(f"{label}: 40 Hz ITC = {itc:.3f}, amplitude of the average = {100 * amp:.1f}% of the true response")`
      : `    evoked = ep.average().get_data(units="uV")[0]
    t = ep.times
    i1, i2 = evoked.argmax(), evoked.argmin()
    print(f"{label}: P1 {evoked[i1]:.2f} µV at {1000 * t[i1]:.0f} ms, N1 {evoked[i2]:.2f} µV at {1000 * t[i2]:.0f} ms")`;
  return `import numpy as np
import mne

mne.set_log_level("error")
rng = np.random.default_rng(0)
sfreq, new_sfreq, n_events = 1000.0, ${num(p.fsNew, 1)}, 300


${resp}


# A noise-free 1000 Hz recording with the response after each event (events on the 1 ms grid)
onsets = np.cumsum(rng.integers(1100, 1400, n_events))  # sample indices, 1.1 to 1.4 s apart
n_times = onsets[-1] + 2000
data = np.zeros(n_times)
t_epoch = np.arange(-100, 600) / sfreq
for s in onsets:
    data[s - 100 : s + 600] += response(t_epoch)
raw = mne.io.RawArray(data[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg"))
events = np.column_stack([onsets, np.zeros(n_events, int), np.ones(n_events, int)])

# (a) resample the continuous data, then epoch: MNE rounds each event to the new sample grid
raw_rs, events_rs = raw.copy().resample(new_sfreq, events=events)
ep_a = mne.Epochs(raw_rs, events_rs, tmin=-0.1, tmax=0.5, baseline=None, preload=True)
err_ms = 1000 * (events_rs[:, 0] / new_sfreq - onsets / sfreq)
print(f"timing error after resampling: {err_ms.min():.1f} to {err_ms.max():.1f} ms (SD {err_ms.std():.2f} ms)")

# (b) epoch at the original rate, then resample the epochs
ep_b = mne.Epochs(raw, events, tmin=-0.1, tmax=0.5, baseline=None, preload=True).resample(
    new_sfreq, method="polyphase"
)  # polyphase: no time shift from padding (see the text)

for label, ep in [("resample, then epoch", ep_a), ("epoch, then resample", ep_b)]:
${summary}
`;
}

/** Resampling real ERP CORE N170 epochs (PO8) with each method. */
export function erpResampleCode(p: { subject: number; factor: number; method: 'decim' | 'fft' | 'polyphase' }): string {
  const newRate = 256 / p.factor;
  const step =
    p.method === 'decim'
      ? `# Keep every ${p.factor === 2 ? '2nd' : p.factor === 3 ? '3rd' : `${p.factor}th`} sample, no filter (MNE warns: the data are not low-pass filtered below a third of the new rate)
ep_rs = epochs.copy().decimate(${p.factor})`
      : `ep_rs = epochs.copy().resample(${num(newRate, 4)}, method="${p.method}")  # pad="edge" for epochs`;
  return `${n170Loader(p.subject)}
from mne.time_frequency import psd_array_welch

mne.set_log_level("error")

epochs = n170_epochs(subject=${p.subject})  # PO8, 256 Hz, -100 to 300 ms
${step}
print(f"{epochs.info['sfreq']:.0f} Hz -> {ep_rs.info['sfreq']:.2f} Hz")

for name, ep in [("original", epochs), ("resampled", ep_rs)]:
    faces = ep["faces"].average().get_data(units="uV")[0]
    t = ep.times
    win = (t >= 0.110) & (t <= 0.150)
    i = np.flatnonzero(win)[faces[win].argmin()]
    print(f"{name}: N170 peak {faces[i]:.2f} µV at {1000 * t[i]:.1f} ms")

# Mean single-trial spectrum (periodogram, Hann) near the new Nyquist frequency
nyq = ep_rs.info["sfreq"] / 2
for name, ep in [("original", epochs), ("resampled", ep_rs)]:
    x = ep.get_data(units="uV")[:, 0]
    psd, f = psd_array_welch(x, ep.info["sfreq"], n_fft=x.shape[-1], n_per_seg=x.shape[-1], window="hann", verbose=False)
    band = (f >= nyq / 2) & (f <= nyq)
    print(f"{name}: mean power {nyq / 2:.0f}-{nyq:.0f} Hz = {10 * np.log10(psd.mean(0)[band].mean()):.1f} dB re 1 µV²/Hz")
`;
}

/** Rational resampling step by step: upsample by L (zeros), low-pass, keep every M-th sample. */
export function chainCode(p: { up: number; down: number; halfLenFactor: number; cutoffScale: number }): string {
  const fsNew = (500 * p.up) / p.down;
  return `import numpy as np
from scipy import signal

rng = np.random.default_rng(1)
fs, up, down = 500.0, ${p.up}, ${p.down}  # 500 Hz -> ${num(fsNew, 2)} Hz
n = int(8 * fs)
t = np.arange(n) / fs
f = np.fft.rfftfreq(n, 1 / fs)
pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, 1) ** 0.75, n)
alpha = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((f >= 8) & (f <= 12)), n)
x = 8 * pink / pink.std() + 6 * alpha / alpha.std()
for k, a in [(1, 5.0), (2, 2.0), (3, 3.0)]:  # 60 Hz mains noise and harmonics (µV)
    x += a * np.sin(2 * np.pi * 60 * k * t)

# 1) insert up-1 zeros between samples: rate up*fs, spectrum repeated ("images")
xu = np.zeros(n * up)
xu[::up] = x * up
# 2) low-pass: Kaiser-windowed sinc, cutoff at the lower of the two Nyquist frequencies
max_rate = max(up, down)
half_len = ${p.halfLenFactor} * max_rate  # SciPy/MNE default: 10 * max_rate
h = signal.firwin(2 * half_len + 1, ${num(p.cutoffScale, 2)} / max_rate, window=("kaiser", 5.0))
# 3) keep every down-th sample
y = signal.resample_poly(x, up, down, window=h)
print(f"{len(h)} taps; a polyphase implementation needs about {len(h) / up:.0f} multiplications per output sample")

w, H = signal.freqz(h, worN=8192, fs=up * fs)
for f0 in [0.9 * min(fs, up * fs / down) / 2, 120.0, 180.0]:
    print(f"filter gain at {f0:.0f} Hz: {20 * np.log10(abs(H[np.argmin(abs(w - f0))]) + 1e-12):.1f} dB")
`;
}


/** Downsampling the native 1024 Hz ERP CORE excerpt: every k-th sample vs Raw.resample. */
export function lineNoiseAliasCode(p: { channel: string; factor: number; method: 'decim' | 'fft' | 'polyphase' }): string {
  const ex = ERPCORE_RAW_EXCERPTS.hirate;
  const fsNew = 1024 / p.factor;
  const step =
    p.method === 'decim'
      ? `# keep every ${p.factor}th sample, no filter
x_new = x[::${p.factor}]`
      : `# Raw.resample: anti-aliasing included (${p.method === 'fft' ? 'FFT, brick-wall at the new Nyquist frequency' : 'polyphase, Kaiser-windowed FIR'})
x_new = raw.copy().resample(${num(fsNew, 1)}, method="${p.method}").get_data(units="uV")[0]`;
  return `${erpcoreRawLoader([ex.subject])}

from mne.time_frequency import psd_array_welch

mne.set_log_level("error")

# Participant ${ex.subject}, ${ex.tmin}-${ex.tmax} s of the recording, native 1024 Hz (the demo's excerpt)
raw = erpcore_excerpt(${ex.subject}, ${ex.tmin}, ${ex.tmax}, sfreq=1024)
raw.set_eeg_reference(["P9", "P10"])  # the authors' reference for the P3
raw.pick(["${p.channel}"])
x = raw.get_data(units="uV")[0]
fs, fs_new = 1024.0, ${num(fsNew, 1)}
${step}


def psd_db(sig, sfreq):
    """Welch PSD, 2 s Hamming segments (0.5 Hz resolution), in dB re 1 µV²/Hz."""
    n = int(2 * sfreq)
    psd, f = psd_array_welch(sig, sfreq, n_fft=n, n_per_seg=n, verbose=False)
    return f, 10 * np.log10(psd)


f0, p0 = psd_db(x, fs)
f1, p1 = psd_db(x_new, fs_new)
# Where each mains harmonic above the new Nyquist frequency lands after downsampling
for h in range(60, 481, 60):
    if h <= fs_new / 2:
        continue
    alias = abs((h + fs_new / 2) % fs_new - fs_new / 2)
    i0, i1 = np.argmin(abs(f0 - alias)), np.argmin(abs(f1 - alias))
    print(f"{h} Hz ({p0[np.argmin(abs(f0 - h))]:.1f} dB) -> {alias:g} Hz: {p1[i1] - p0[i0]:+.1f} dB vs the original spectrum there")
`;
}
