/**
 * MNE-Python (and SciPy) code equivalent to a time-frequency method's current demo settings.
 * The kernels in src/lib/dsp/kernels.ts follow the same designs, so the code reproduces the demo:
 * Morlet and multitaper exactly (up to a per-frequency scale that baseline normalization removes),
 * filter-Hilbert with MNE's FIR design, and the STFT with the same window on SciPy's FFT grid.
 */
import type { TFMethod } from '../../../lib/dsp/kernels';
import { multitaperInfo } from '../../../lib/dsp/kernels';
import type { TFParams } from './methods';
import { eegbciEpochs } from './code/exampleData';

export interface CodeContext {
  /** Python expression for the frequencies, and their values. */
  freqsExpr: string;
  freqs: number[];
  /** Channel to pick and epoch limits (s), for the code that needs them. */
  pick: string;
  tmin: number;
  tmax: number;
  baseline: [number, number];
  /** Measured resolution at each frequency (same order as freqs). */
  fwhmT?: number[]; // ms
  fwhmF?: number[]; // Hz
}

const num = (v: number, d = 2) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** Python expression for frequencies: log-spaced, linear or an explicit list. */
export function freqsExpression(freqs: number[]): string {
  const n = freqs.length;
  if (n === 1) return `np.array([${num(freqs[0])}])`;
  const lo = freqs[0];
  const hi = freqs[n - 1];
  const linStep = freqs[1] - freqs[0];
  const isLin = freqs.every((f, i) => Math.abs(f - (lo + i * linStep)) < 1e-6);
  if (isLin) return `np.arange(${num(lo)}, ${num(hi + linStep / 2)}, ${num(linStep)})`;
  return `np.geomspace(${num(lo)}, ${num(hi)}, ${n})`;
}

function resolutionComment(ctx: CodeContext): string {
  if (!ctx.fwhmT || !ctx.fwhmF) return '';
  const n = ctx.freqs.length;
  const pick = n === 1 ? [0] : Array.from(new Set([0, ctx.freqs.reduce((b, f, i) => (Math.abs(f - 10) < Math.abs(ctx.freqs[b] - 10) ? i : b), 0), n - 1]));
  const parts = pick.map((i) => `${num(ctx.freqs[i], 1)} Hz: ${Math.round(ctx.fwhmT![i])} ms / ${num(ctx.fwhmF![i], 1)} Hz`);
  return `# Resolution (FWHM in time / frequency): ${parts.join(' · ')}\n`;
}

function cyclesCode(p: TFParams, ctx: CodeContext): { expr: string; comment: string } {
  const c = p.morlet.cycles;
  if (c.mode === 'fixed') return { expr: num(c.n, 1), comment: `${num(c.n, 1)} cycles at every frequency` };
  if (c.mode === 'proportional') return { expr: `freqs / ${num(c.divisor, 1)}`, comment: 'constant duration' };
  const isLog = ctx.freqsExpr.startsWith('np.geomspace');
  return isLog
    ? { expr: `np.geomspace(${num(c.nMin, 1)}, ${num(c.nMax, 1)}, len(freqs))`, comment: `${num(c.nMin, 1)} → ${num(c.nMax, 1)} cycles, log-spaced` }
    : {
        expr: `np.exp(np.interp(np.log(freqs), np.log([freqs[0], freqs[-1]]), np.log([${num(c.nMin, 1)}, ${num(c.nMax, 1)}])))`,
        comment: `${num(c.nMin, 1)} → ${num(c.nMax, 1)} cycles, log-linear in frequency`,
      };
}

export function mneCode(method: TFMethod, p: TFParams, ctx: CodeContext): string {
  const res = resolutionComment(ctx);
  const base = `(${num(ctx.baseline[0], 1)}, ${num(ctx.baseline[1], 1)})`;
  switch (method) {
    case 'morlet': {
      const cyc = cyclesCode(p, ctx);
      return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: an mne.Epochs object
freqs = ${ctx.freqsExpr}
n_cycles = ${cyc.expr}  # ${cyc.comment}
power = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, average=True)
power.apply_baseline(${base}, mode="logratio")  # log10 ratio; ×10 for dB
${res}`;
    }
    case 'multitaper': {
      const info = multitaperInfo(10, 10 * p.multitaper.win, p.multitaper.tb);
      return `import numpy as np
import mne
${eegbciEpochs()}
# epochs: an mne.Epochs object
freqs = ${ctx.freqsExpr}
power = epochs.compute_tfr(
    "multitaper",
    freqs=freqs,
    n_cycles=freqs * ${num(p.multitaper.win)},  # constant ${Math.round(p.multitaper.win * 1000)} ms window
    time_bandwidth=${num(p.multitaper.tb, 1)},  # ${info.nTapers} taper${info.nTapers > 1 ? 's' : ''}, ±${num(info.halfBandwidth, 1)} Hz smoothing
    average=True,
)
power.apply_baseline(${base}, mode="logratio")  # log10 ratio; ×10 for dB
${res}`;
    }
    case 'stft':
      return `import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann
import mne
${eegbciEpochs()}
# epochs: an mne.Epochs object (MNE has no STFT time-frequency function; SciPy does it)
sfreq = epochs.info["sfreq"]
win_len = int(round(${num(p.stft.win)} * sfreq)) | 1  # ${Math.round(p.stft.win * 1000)} ms, odd length
window = hann(win_len + 2)[1:-1]  # Hann window without its zero end points (as in the demo)
stft = ShortTimeFFT(window, hop=1, fs=sfreq, mfft=int(sfreq), scale_to="magnitude")  # 1 Hz bins
x = epochs.get_data(picks="${ctx.pick}")[:, 0, :]
power = stft.spectrogram(x).mean(axis=0)  # (n_freqs, n_times), total power
times = stft.t(x.shape[-1]) + epochs.tmin  # window centres
freqs = stft.f
keep = (freqs >= ${num(ctx.freqs[0], 1)}) & (freqs <= ${num(ctx.freqs[ctx.freqs.length - 1], 1)})
power, freqs = power[keep], freqs[keep]
inside = (times >= epochs.tmin) & (times <= epochs.tmax)
power, times = power[:, inside], times[inside]
ref = power[:, (times >= ${num(ctx.baseline[0], 1)}) & (times <= ${num(ctx.baseline[1], 1)})].mean(axis=1, keepdims=True)
power_db = 10 * np.log10(power / ref)
${res}`;
    case 'hilbert':
      return `import numpy as np
import mne
${eegbciEpochs({ cuesOnly: true, epochs: false })}
# raw: continuous mne.io.Raw (filter before epoching); events: as used for the epochs
bandwidth = ${num(p.hilbert.bw, 1)}  # pass band width (Hz)
sfreq = raw.info["sfreq"]
centres = ${ctx.freqsExpr}
power = []
for fc in centres:
    l_freq = fc - bandwidth / 2
    if l_freq < 1:  # an edge below 1 Hz needs a very long filter: use a low-pass instead
        l_freq = None
    h_freq = min(fc + bandwidth / 2, sfreq / 2 - 1)
    trans = max(1.0, bandwidth / 2)  # transition bands: half the pass band, at least 1 Hz
    band = raw.copy().filter(
        l_freq,
        h_freq,
        l_trans_bandwidth=min(trans, l_freq) if l_freq else "auto",
        h_trans_bandwidth=min(trans, sfreq / 2 - h_freq),
        phase="zero",  # Hamming-windowed FIR, length 3.3 / transition (s)
    )
    band.apply_hilbert(envelope=True)  # amplitude envelope
    ep = mne.Epochs(band, events, tmin=${num(ctx.tmin, 1)}, tmax=${num(ctx.tmax, 1)}, baseline=None, preload=True)
    power.append((ep.get_data(picks="${ctx.pick}")[:, 0, :] ** 2).mean(axis=0))
power = np.array(power)  # (n_freqs, n_times)
times = ep.times
ref = power[:, (times >= ${num(ctx.baseline[0], 1)}) & (times <= ${num(ctx.baseline[1], 1)})].mean(axis=1, keepdims=True)
power_db = 10 * np.log10(power / ref)
${res}`;
  }
}
