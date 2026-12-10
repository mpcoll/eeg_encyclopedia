/**
 * MNE-Python / NumPy code for the demos on the "Digital signal basics" page, built from each demo's
 * current controls. All demos use simulated data.
 */

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export function aliasCode(p: { f: number; fs: number }): string {
  return `import numpy as np
from mne.time_frequency import psd_array_welch

fs, f = ${num(p.fs, 1)}, ${num(p.f, 2)}  # sampling rate and signal frequency (Hz)
k = np.round(f / fs)
alias = f - k * fs  # folded into -fs/2 ... fs/2 (negative: phase reversed)
print(f"Nyquist frequency: {fs / 2} Hz")
print(f"a {f} Hz sinusoid sampled at {fs} Hz appears at {abs(alias)} Hz")

# The samples of the two sinusoids are identical, and the spectrum peaks at the alias
n = np.arange(int(4 * fs))  # 4 s of samples
x = np.sin(2 * np.pi * f * n / fs)
x_alias = np.sin(2 * np.pi * alias * n / fs)
print("identical samples:", np.allclose(x, x_alias))
psd, freqs = psd_array_welch(x, fs, n_fft=len(x), n_per_seg=len(x), window="hann", verbose=False)
if np.allclose(x, 0):
    print("every sample is 0: the sinusoid is invisible")
else:
    print("spectral peak at", freqs[psd.argmax()], "Hz")
`;
}

/** Shared simulation of the downsampling demo: 8 s of EEG-like data at 1000 Hz, in volts. */
export function downsampleCode(p: { line: number; fsNew: number; lowpass: boolean; muscle: boolean }, aliases: { f: number; at: number }[]): string {
  const factor = Math.round(1000 / p.fsNew);
  const nth = factor === 2 ? '2nd' : factor === 3 ? '3rd' : `${factor}th`;
  const step = p.lowpass
    ? `# Low-pass at the new Nyquist frequency, then keep every ${nth} sample
raw_ds = raw.copy().resample(${num(p.fsNew, 1)})`
    : `# Keep every ${nth} sample, with no filter: what decim= in mne.Epochs and epochs.decimate()
# do (MNE warns about it when info["lowpass"] is above a third of the new sampling rate)
raw_ds = mne.io.RawArray(raw.get_data()[:, ::${factor}], mne.create_info(["Cz"], ${num(p.fsNew, 1)}, "eeg"))`;
  const checks = aliases.length
    ? `for f_true, f_alias in [${aliases.map((a) => `(${num(a.f, 1)}, ${num(a.at, 2)})`).join(', ')}]:
    print(f"{f_true} Hz ${p.lowpass ? '(filtered out), at' : 'line noise ->'} {f_alias} Hz: {db(spec_ds, f_alias) - db(spec, f_alias):+.1f} dB vs the original")`
    : `print("no line-noise component is above the new Nyquist frequency")`;
  return `import numpy as np
import mne

mne.set_log_level("warning")
rng = np.random.default_rng(0)
sfreq, n = 1000.0, 8000  # 8 s recorded at 1000 Hz
t = np.arange(n) / sfreq
f = np.fft.rfftfreq(n, 1 / sfreq)


def shaped_noise(gain, rms_uv):
    """Gaussian noise with spectral amplitude gain(f), scaled to rms_uv microvolts."""
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * gain, n)
    return rms_uv * x / x.std()


eeg = (
    shaped_noise(np.where(f > 0, 1 / np.maximum(f, 1) ** 0.75, 0), 8)  # 1/f^1.5 background
    + shaped_noise(((f >= 8) & (f <= 12)).astype(float), 6)  # alpha
    + shaped_noise(np.ones_like(f), 0.3)  # amplifier noise
    + 5 * np.sin(2 * np.pi * ${num(p.line, 1)} * t + 0.4)  # mains noise
    + 2 * np.sin(2 * np.pi * ${num(2 * p.line, 1)} * t + 1.3) + 3 * np.sin(2 * np.pi * ${num(3 * p.line, 1)} * t + 2.2)  # harmonics${p.muscle ? `
    + shaped_noise(((f >= 20) & (f <= 250)).astype(float), 10)  # muscle activity` : ''}
)
raw = mne.io.RawArray(eeg[np.newaxis] * 1e-6, mne.create_info(["Cz"], sfreq, "eeg"))  # MNE uses volts

${step}


def welch_psd(r):  # 2 s Hann segments, 50% overlap
    nper = int(2 * r.info["sfreq"])
    return r.compute_psd(method="welch", n_fft=nper, n_per_seg=nper, n_overlap=nper // 2, window="hann")


def db(spectrum, freq):  # dB re 1 µV²/Hz at one frequency
    return 10 * np.log10(spectrum.get_data()[0, np.argmin(abs(spectrum.freqs - freq))] * 1e12)


def beta_db(spectrum):  # mean power over beta, 13 to 30 Hz, in dB
    return 10 * np.log10(spectrum.get_data(fmin=13, fmax=30)[0].mean())


spec, spec_ds = welch_psd(raw), welch_psd(raw_ds)
print(f"new Nyquist frequency: {raw_ds.info['sfreq'] / 2} Hz")
print(f"beta power (13-30 Hz): {beta_db(spec_ds) - beta_db(spec):+.1f} dB vs the original")
${checks}
`;
}

export function quantizeCode(p: { bits: number; rangeMv: number; dc: boolean; offsetMv: number }): string {
  return `import numpy as np
import mne

bits, input_range = ${p.bits}, ${num(p.rangeMv / 1000, 4)}  # ADC resolution and input range (±V)
offset = ${p.dc ? num(p.offsetMv / 1000, 4) : '0.0'}  # electrode offset reaching the converter (V)${p.dc ? ': DC-coupled' : '; 0 when AC-coupled'}
lsb = 2 * input_range / 2**bits  # one quantization step (V)
print(f"LSB = {lsb * 1e6:.3g} µV, expected quantization noise = {lsb / np.sqrt(12) * 1e6:.3g} µV RMS")
print(f"dynamic range = 20*log10(2**bits) = {20 * np.log10(2**bits):.1f} dB")

# Digitize 1 s of simulated EEG (in volts, as MNE stores it)
mne.set_log_level("warning")
rng = np.random.default_rng(0)
sfreq = 1000.0
t = np.arange(int(sfreq)) / sfreq
f = np.fft.rfftfreq(t.size, 1 / sfreq)
bg = np.fft.irfft(np.fft.rfft(rng.standard_normal(t.size)) * np.where((f >= 1) & (f <= 40), 1 / np.sqrt(np.maximum(f, 1)), 0), t.size)
eeg = 17e-6 * np.sin(2 * np.pi * 10 * t + 0.5) + 6e-6 * bg / bg.std()  # 10 Hz rhythm + 1-40 Hz background
lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1  # the converter's codes
codes = np.round((eeg + offset) / lsb)
print(f"saturated samples: {np.mean((codes < lo) | (codes > hi)):.0%}")
recorded = np.clip(codes, lo, hi) * lsb - offset  # stored values, offset removed
print(f"error: {(recorded - eeg).std() * 1e6:.3g} µV RMS, EEG: {eeg.std() * 1e6:.3g} µV RMS")

raw = mne.io.RawArray(recorded[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg"))
print("range in µV:", raw.get_data(units="uV").min().round(2), raw.get_data(units="uV").max().round(2))
`;
}

export const SINC_PHASES = [0.3, 2.1, 4.0, 1.2, 5.5, 2.8];
export const SINC_REL_FREQS = [0.2, 0.35, 0.5, 0.7, 0.85, 1.0];
export const SINC_AMPS = [1.0, 0.8, 0.7, 0.6, 0.5, 0.4];

export function sincCode(p: { B: number; fs: number }): string {
  return `import numpy as np

B, fs = ${num(p.B, 1)}, ${num(p.fs, 1)}  # highest frequency in the signal and sampling rate (Hz)
freqs = B * np.array([${SINC_REL_FREQS.join(', ')}])
amps = np.array([${SINC_AMPS.map((a) => num(a, 1)).join(', ')}])
phases = np.array([${SINC_PHASES.join(', ')}])


def signal(t):  # a band-limited signal: sinusoids up to B Hz
    return (amps * np.sin(2 * np.pi * freqs * t[:, None] + phases)).sum(axis=1)


t_samp = -15 + np.arange(int(31 * fs)) / fs  # samples every 1/fs s, from -15 to 16 s
x = signal(t_samp)
t = np.linspace(0, 1, 400)  # times between the samples
# Whittaker-Shannon interpolation: one sinc function per sample
recon = (x * np.sinc((t[:, None] - t_samp) * fs)).sum(axis=1)
err = np.sqrt(np.mean((recon - signal(t)) ** 2) / np.mean(signal(t) ** 2))
print(f"fs = {fs} Hz (Nyquist rate 2B = {2 * B} Hz): reconstruction error {100 * err:.2g}% RMS")
# raw.resample() in MNE rests on the same idea, computed with FFTs
`;
}
