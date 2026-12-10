/**
 * Python code for the demos on the "Fourier intuition" page, built from each demo's current controls.
 * The transforms themselves are numpy's (np.fft.rfft is what MNE uses under the hood); MNE is used
 * where it adds something (spectra of Raw objects, real data).
 */
import { REST_LOADER } from '../../spectral/code/powerSpectra';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export interface Component {
  f: number;
  a: number;
  /** Phase in degrees, relative to a cosine. */
  ph: number;
}

export function synthesisCode(comps: Component[], sfreq: number, dur: number): string {
  const list = comps.map((c) => `    (${num(c.f, 1)}, ${num(c.a, 2)}, ${Math.round(c.ph)}),`).join('\n');
  return `import numpy as np

sfreq, dur = ${num(sfreq, 1)}, ${num(dur, 2)}
t = np.arange(int(sfreq * dur)) / sfreq

# (frequency in Hz, amplitude, phase in degrees): each component is a * cos(2*pi*f*t + phase)
components = [
${list}
]
x = sum(a * np.cos(2 * np.pi * f * t + np.deg2rad(ph)) for f, a, ph in components)

# Fourier transform: one complex number per frequency bin, bins every 1/dur = ${num(1 / dur, 2)} Hz
X = np.fft.rfft(x)
freqs = np.fft.rfftfreq(len(x), d=1 / sfreq)
amp = np.abs(X) / len(x)
amp[1:-1] *= 2                     # one-sided amplitude (even length): a sinusoid of amplitude a reads a
phase = np.round(np.rad2deg(np.angle(X)), 6) + 0.0   # phase relative to a cosine at t = 0

for k in np.flatnonzero(amp > 1e-6):
    print(f"{freqs[k]:5.1f} Hz: amplitude {amp[k]:.2f}, phase {phase[k]:4.0f} deg")
`;
}

export function templateCode(p: { f: number; phase10: number; noise: number }, sfreq: number, dur: number): string {
  return `import numpy as np

sfreq, dur = ${num(sfreq, 1)}, ${num(dur, 2)}
t = np.arange(int(sfreq * dur)) / sfreq
rng = np.random.default_rng(0)     # the noise differs from the demo's, the rest is identical
x = (np.cos(2 * np.pi * 10 * t + np.deg2rad(${Math.round(p.phase10)}))
     + 0.5 * np.cos(2 * np.pi * 23 * t)
     + ${num(p.noise, 2)} * rng.standard_normal(t.size))

# Template matching: multiply by a cosine and a sine at the test frequency and average
f = ${num(p.f, 1)}
c = np.mean(x * np.cos(2 * np.pi * f * t))
s = np.mean(x * np.sin(2 * np.pi * f * t))
amp = 2 * np.hypot(c, s)                   # amplitude of the best-matching sinusoid at f
phase = np.rad2deg(np.arctan2(-s, c))      # its phase, relative to a cosine
print(f"{f} Hz: mean(x*cos) = {c:.3f}, mean(x*sin) = {s:.3f}, amplitude {amp:.2f}, phase {phase:.0f} deg")

# The FFT computes exactly these averages, at the bins k / dur (k = 0, 1, 2, ...)
X = np.fft.rfft(x)
k = int(round(f * dur))
print(f"FFT bin {k} ({k / dur} Hz): amplitude {2 * np.abs(X[k]) / len(x):.2f}, "
      f"phase {np.rad2deg(np.angle(X[k])):.0f} deg")
`;
}

export type Shape = 'arch' | 'sawtooth' | 'square';
export type PhaseMode = 'original' | 'random' | 'fundamental';

export function waveformCode(p: { shape: Shape; s: number; mode: PhaseMode }, sfreq: number, f0: number, kMax: number): string {
  const series = {
    arch: `amps = 3 / (4 * k**2 - 1)                 # arch: rounded troughs, sharp peaks
phases = np.zeros(k.size)`,
    sawtooth: `amps = 1 / k                               # sawtooth: slow rise, fast fall
phases = np.full(k.size, np.pi / 2)`,
    square: `amps = np.where(k % 2 == 1, 1 / k, 0.0)    # square: odd harmonics only
phases = np.full(k.size, -np.pi / 2)`,
  }[p.shape];
  const mode = {
    original: '',
    random: `
# Same amplitude spectrum, random phases (a phase-randomized surrogate)
X = np.fft.rfft(x)
rng = np.random.default_rng(1)
X[1:-1] = np.abs(X[1:-1]) * np.exp(1j * rng.uniform(-np.pi, np.pi, X.size - 2))
x = np.fft.irfft(X, n=len(x))
`,
    fundamental: `
# Keep only the fundamental: what is left is a pure sinusoid
x = amps[0] * np.cos(2 * np.pi * f0 * t + phases[0])
`,
  }[p.mode];
  return `import numpy as np
import mne

sfreq, f0 = ${num(sfreq, 1)}, ${num(f0, 1)}
t = np.arange(int(sfreq)) / sfreq          # 1 s: bins every 1 Hz
k = np.arange(1, ${kMax + 1})                       # harmonics up to ${kMax * f0} Hz
${series}
amps[1:] *= ${num(p.s, 2)}                       # non-sinusoidality: 0 = pure sinusoid
x = sum(a * np.cos(2 * np.pi * kk * f0 * t + ph) for kk, a, ph in zip(k, amps, phases))
${mode}
# Spectrum with MNE (rectangular window: every harmonic falls on a bin)
raw = mne.io.RawArray(x[np.newaxis] * 1e-6, mne.create_info(["sim"], sfreq, "eeg"))
spectrum = raw.compute_psd(method="welch", n_fft=len(x), n_per_seg=len(x), window="boxcar",
                           fmin=1.0, fmax=sfreq / 2)  # one segment = the periodogram
power = spectrum.get_data()[0]
freqs = spectrum.freqs
p1 = power[np.isclose(freqs, f0)][0]
for h in (2, 3):
    ratio = power[np.isclose(freqs, h * f0)][0] / p1
    level = f"{10 * np.log10(ratio):.1f} dB" if ratio > 1e-12 else "none"
    print(f"harmonic {h} ({h * f0:.0f} Hz): {level} re the fundamental")
print(f"power outside {f0:.0f} Hz: {100 * (1 - p1 / power.sum()):.1f}%")
`;
}

export function dietschCode(p: { subject: number; cond: 'closed' | 'open'; start: number; T: number; nHarm: number }): string {
  return `${REST_LOADER}
# A short stretch of occipital EEG (participant ${p.subject}, eyes ${p.cond}), treated as one period
raw = load_rest(${p.subject}, RUNS["${p.cond}"])
sfreq = raw.info["sfreq"]
x = raw.get_data(picks="O1")[0] * 1e6      # µV
start, T, n_harm = ${num(p.start, 2)}, ${num(p.T, 2)}, ${p.nHarm}
i0 = int(round(start * sfreq))
seg = x[i0:i0 + int(round(T * sfreq))]

# Harmonic analysis (a Fourier series): a fundamental at 1/T = ${num(1 / p.T, 2)} Hz and its harmonics k/T
X = np.fft.rfft(seg)
freqs = np.fft.rfftfreq(len(seg), d=1 / sfreq)
amp = np.abs(X) / len(seg)
amp[1:] *= 2
for k in range(1, n_harm + 1):
    print(f"harmonic {k} ({freqs[k]:.0f} Hz): amplitude {amp[k]:.1f} µV")

# Rebuild the stretch from its mean and the first n_harm harmonics
X_kept = X.copy()
X_kept[n_harm + 1:] = 0
rebuilt = np.fft.irfft(X_kept, n=len(seg))
r2 = 1 - np.sum((seg - rebuilt) ** 2) / np.sum((seg - seg.mean()) ** 2)
print(f"variance explained by {n_harm} harmonics: {100 * r2:.0f}%")
`;
}
