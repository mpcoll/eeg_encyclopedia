/**
 * MNE-Python code for the demos on the compare-spectral page, built from each demo's current controls.
 * The simulated signal is the one of csSignal.ts; real data are loaded as on the power-spectra page.
 */
import { REST_LOADER } from './powerSpectra';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export type CSWindow = 'boxcar' | 'hann' | 'hamming';

export interface ArenaCodeParams {
  /** Number of realizations. */
  R: number;
  seconds: number;
  steep: boolean;
  pgWindow: CSWindow;
  welch: { segSec: number; overlap: number; window: CSWindow; average: 'mean' | 'median' };
  mt: { bandwidth: number; adaptive: boolean };
}

const SIM = (steep: boolean) => `import numpy as np
from scipy import signal
from mne.time_frequency import psd_array_multitaper, psd_array_welch

sfreq = 128.0
rng = np.random.default_rng(0)

# A sum of autoregressive processes, whose PSD is known exactly:
# two AR(1) processes (steep aperiodic background), resonances at 10 Hz (alpha) and 21 Hz (beta).
def ar2(f0, r):
    w = 2 * np.pi * f0 / sfreq
    return [2 * r * np.cos(w), -r**2]

components = [([0.99], 0.5), ([0.9], 1.0), (ar2(10, 0.985), 0.35), (ar2(21, 0.97), 0.12)]
${steep ? 'b_lp, a_lp = signal.butter(4, 40, fs=sfreq)  # 40 Hz low-pass: a steep spectrum above 40 Hz\nwhite = 0.003  # amplifier noise, added after the filter' : 'b_lp, a_lp = [1.0], [1.0]  # no low-pass\nwhite = 0.05  # white noise floor'}


def simulate(n_real, n_times, burn=1500):
    x = np.zeros((n_real, n_times + burn))
    for a, sigma in components:
        x += signal.lfilter([1.0], np.r_[1.0, -np.asarray(a)], sigma * rng.standard_normal(x.shape), axis=-1)
    x = signal.lfilter(b_lp, a_lp, x, axis=-1)[:, burn:]
    return x + white * rng.standard_normal(x.shape)


def true_psd(freqs):
    w = 2 * np.pi * freqs / sfreq
    # each AR component: sigma² |1 / A(f)|², then the low-pass |H(f)|²
    p = sum(s**2 * np.abs(signal.freqz([1.0], np.r_[1.0, -np.asarray(a)], worN=w)[1]) ** 2
            for a, s in components)
    p = p * np.abs(signal.freqz(b_lp, a_lp, worN=w)[1]) ** 2
    return 2 / sfreq * (p + white**2)  # one-sided density
`;

export function arenaCode(p: ArenaCodeParams): string {
  const n = Math.round(p.seconds * 128);
  const seg = Math.min(n, Math.round(p.welch.segSec * 128));
  return `${SIM(p.steep)}

n_times = ${n}  # ${num(p.seconds, 1)} s
x = simulate(${p.R}, n_times)  # ${p.R} realizations, as in the demo

estimates = {
    # periodogram: Welch with a single segment covering the whole signal
    "periodogram": psd_array_welch(x, sfreq, n_fft=n_times, n_per_seg=n_times,
                                   window="${p.pgWindow}", verbose=False),
    "welch": psd_array_welch(x, sfreq, n_fft=${seg}, n_per_seg=${seg},  # ${num(seg / 128, 2)} s segments
                             n_overlap=${Math.round(p.welch.overlap * seg)}, window="${p.welch.window}",
                             average="${p.welch.average}", verbose=False),
    "multitaper": psd_array_multitaper(x, sfreq, bandwidth=${num(p.mt.bandwidth, 2)},
                                       adaptive=${p.mt.adaptive ? 'True' : 'False'},
                                       normalization="full",  # density, as Welch (default "length" is sfreq times larger)
                                       verbose=False),
}

for name, (psd, freqs) in estimates.items():
    truth = true_psd(freqs)
    mean = psd.mean(axis=0)
    rel_sd = psd.std(axis=0, ddof=1) / mean
    band = lambda lo, hi: (freqs >= lo) & (freqs <= hi)
    bias = lambda lo, hi: 10 * np.log10(mean[band(lo, hi)].mean() / truth[band(lo, hi)].mean())
    print(f"{name:12s} rel. SD {np.median(rel_sd[band(2, 55)]):.2f} | bias (dB): "
          f"10 Hz {bias(10, 10):+.1f}, 1-3 Hz {bias(1, 3):+.1f}, 52-62 Hz {bias(52, 62):+.1f}")
`;
}

export interface RealCodeParams {
  subject: number;
  channel: string;
  cond: 'open' | 'closed';
  seconds: number;
  pgWindow: CSWindow;
  mtBandwidth: number;
}

export function realDataCode(p: RealCodeParams, sfreq = 160): string {
  const n = Math.round(p.seconds * sfreq);
  const seg = Math.min(n, 2 * sfreq);
  return `${REST_LOADER}
raw = load_rest(${p.subject}, RUNS["${p.cond}"]).pick("${p.channel}")
raw.crop(0, ${num(p.seconds, 1)}, include_tmax=False)  # ${n} samples
n_times = raw.n_times
common = dict(fmin=1.0, fmax=70.0, verbose=False)

spectra = {
    "periodogram": raw.compute_psd(method="welch", n_fft=n_times, n_per_seg=n_times,
                                   window="${p.pgWindow}", **common),
    "welch_mean": raw.compute_psd(method="welch", n_fft=${seg}, n_per_seg=${seg}, n_overlap=${seg / 2},
                                  window="hann", average="mean", **common),
    "welch_median": raw.compute_psd(method="welch", n_fft=${seg}, n_per_seg=${seg}, n_overlap=${seg / 2},
                                    window="hann", average="median", **common),
    "multitaper": raw.compute_psd(method="multitaper", bandwidth=${num(p.mtBandwidth, 2)},
                                  normalization="full", **common),
}

for name, spec in spectra.items():
    psd = spec.get_data()[0] * 1e12  # µV²/Hz
    freqs = spec.freqs
    a = (freqs >= 7) & (freqs <= 14)
    alpha = (freqs >= 8) & (freqs < 13)  # alpha band of the COBIDAS MEEG report: 8 to < 13 Hz
    print(f"{name:13s} peak {freqs[a][np.argmax(psd[a])]:.2f} Hz, "
          f"alpha {10 * np.log10(psd[alpha].mean()):.1f} dB re 1 µV²/Hz")
`;
}

export interface ArtifactCodeParams {
  kind: 'muscle' | 'movement';
  amplitude: number;
  duration: number;
  count: number;
}

export function artifactCode(p: ArtifactCodeParams): string {
  const art =
    p.kind === 'muscle'
      ? `# muscle bursts: white noise high-passed at 20 Hz, ${num(p.amplitude, 0)} µV RMS, ${num(p.duration, 2)} s each
    b, a = signal.butter(4, 20, "highpass", fs=sfreq)
    burst = signal.lfilter(b, a, rng.standard_normal(n_burst))
    burst *= ${num(p.amplitude, 1)} / burst.std() * np.hanning(n_burst)`
      : `# slow movement artefacts: one half-sine deflection of ${num(p.amplitude, 0)} µV lasting ${num(p.duration, 2)} s
    burst = ${num(p.amplitude, 1)} * np.sin(np.pi * np.arange(n_burst) / n_burst)`;
  return `${SIM(false)}

n_times = int(60 * sfreq)
clean = simulate(1, n_times)[0]
x = clean.copy()
n_burst = int(${num(p.duration, 2)} * sfreq)
onsets = np.linspace(5, 55, ${p.count} + 2)[1:-1]  # ${p.count} artefact(s), evenly spread
for onset in onsets:
    ${art}
    i0 = int(onset * sfreq)
    x[i0:i0 + n_burst] += burst



def bands(f):
    """Band edges of the COBIDAS MEEG report; delta from 1 Hz, gamma up to 60 Hz (Nyquist: 64 Hz)."""
    return {"delta 1 to <4 Hz": (f >= 1) & (f < 4), "alpha 8 to <13 Hz": (f >= 8) & (f < 13),
            "beta 13-30 Hz": (f >= 13) & (f <= 30), "gamma >30-60 Hz": (f > 30) & (f <= 60)}


kw = dict(n_fft=256, n_per_seg=256, n_overlap=128, window="hann", verbose=False)  # 2 s, 50%
for average in ("mean", "median"):
    psd, freqs = psd_array_welch(x, sfreq, average=average, **kw)
    truth = true_psd(freqs)
    for name, band in bands(freqs).items():
        err = 10 * np.log10(psd[band].mean() / truth[band].mean())
        print(f"{average:6s} {name}: {err:+.1f} dB")
`;
}
