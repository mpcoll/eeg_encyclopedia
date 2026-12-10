/**
 * MNE-Python code for the demos on the bands-alpha page, built from each demo's current controls.
 * The real-data demos load the resting-state runs of the PhysioNet EEG Motor Movement/Imagery dataset
 * as data/scripts/make_eegbci_rest_data.py does.
 */

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

const LOADER = `import numpy as np
import mne
from mne.datasets import eegbci
from scipy.signal import savgol_filter

# Resting-state EEG from the PhysioNet EEG Motor Movement/Imagery Dataset
# (https://physionet.org/content/eegmmidb/1.0.0/): run 1 = eyes open, run 2 = eyes closed.
# As in the demo: first 60 s, average reference over the 64 electrodes, 0.5 Hz high-pass.
RUNS = {"open": 1, "closed": 2}


def load_rest(subject, run):
    (fname,) = eegbci.load_data(subject, [run], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)  # "O1.." -> "O1"
    raw.set_eeg_reference("average", verbose="error")
    raw.filter(0.5, None, verbose="error")
    return raw.crop(0, 60, include_tmax=False)  # 9600 samples at 160 Hz
`;

const IAF_FN = `

def iaf(freqs, p, fmin, fmax):
    """Peak alpha frequency (PAF), whether it is a real peak, and centre of gravity (CoG)."""
    idx = np.flatnonzero((freqs >= fmin) & (freqs <= fmax))
    k = idx[np.argmax(p[idx])]
    # A maximum on the edge of the search range is not a peak.
    has_peak = idx[0] < k < idx[-1] and p[k] > p[k - 1] and p[k] > p[k + 1]
    w = np.clip(p[idx], 0, None)  # negative values can appear after removing the 1/f fit
    cog = np.sum(freqs[idx] * w) / np.sum(w) if np.sum(w) > 0 else np.nan
    return freqs[k], has_peak, cog
`;

export type BAChannel = 'O1' | 'O2' | 'Pz' | 'O1O2';

export const channelPicks = (c: BAChannel) => (c === 'O1O2' ? ['O1', 'O2'] : [c]);

/** Savitzky–Golay frame (odd, in bins) spanning about 2.75 Hz, and its polynomial order. */
export function sgParams(segSec: number): { frame: number; order: number } {
  const bins = Math.round(2.75 * segSec);
  const frame = Math.max(5, bins % 2 ? bins : bins + 1);
  return { frame, order: Math.min(5, frame - 2) };
}

/** Frequencies left out of the aperiodic fit: the alpha range and a margin around the search range. */
export const fitExclusion = (range: [number, number]): [number, number] => [Math.min(6, range[0] - 1), Math.max(15, range[1] + 1)];

export interface IafCodeParams {
  cond: 'open' | 'closed';
  channel: BAChannel;
  segSec: number;
  range: [number, number];
  smooth: boolean;
  detrend: boolean;
}

export function iafExplorerCode(p: IafCodeParams, sfreq = 160): string {
  const n = Math.round(p.segSec * sfreq);
  const picks = channelPicks(p.channel).map((c) => `"${c}"`).join(', ');
  const sg = sgParams(p.segSec);
  const ex = fitExclusion(p.range);
  return `${LOADER}${IAF_FN}
fmin, fmax = ${num(p.range[0], 2)}, ${num(p.range[1], 2)}  # alpha search range (Hz)
print("participant   PAF (Hz)   CoG (Hz)")
for subject in range(1, 21):
    raw = load_rest(subject, RUNS["${p.cond}"])
    spec = raw.compute_psd(
        method="welch", fmin=1.0, fmax=40.0, picks=[${picks}],
        n_fft=${n}, n_per_seg=${n}, n_overlap=${n / 2},  # ${num(p.segSec, 1)} s Hann windows, 50% overlap
        window="hann", verbose="error",
    )
    freqs = spec.freqs  # bins every ${num(sfreq / n, 3)} Hz
    p = spec.get_data().mean(axis=0) * 1e12  # µV²/Hz${p.channel === 'O1O2' ? ', mean of the O1 and O2 spectra' : ''}
${p.smooth ? `    p = savgol_filter(p, window_length=${sg.frame}, polyorder=${sg.order})  # Savitzky-Golay, ${num((sg.frame * sfreq) / n, 2)} Hz frame\n` : ''}${
    p.detrend
      ? `    # Remove the aperiodic (1/f) background: a straight line in log-log coordinates
    # fitted over 2-40 Hz, leaving out ${num(ex[0], 2)}-${num(ex[1], 2)} Hz.
    fit = (freqs >= 2) & (freqs <= 40) & ((freqs < ${num(ex[0], 2)}) | (freqs > ${num(ex[1], 2)}))
    slope, offset = np.polyfit(np.log10(freqs[fit]), np.log10(p[fit]), 1)
    p = p - 10 ** (offset + slope * np.log10(freqs))
`
      : ''
  }    paf, has_peak, cog = iaf(freqs, p, fmin, fmax)
    print(f"{subject:11d}   {paf:8.2f}{'' if has_peak else ' (no peak)'}   {cog:8.2f}")
`;
}

export interface AlignedCodeParams {
  cond: 'open' | 'closed';
  aligned: boolean;
  estimator: 'paf' | 'cog';
}

export function alignedCode(p: AlignedCodeParams, sfreq = 160): string {
  const n = 4 * sfreq;
  return `${LOADER}${IAF_FN}
spectra, iafs = [], []
for subject in range(1, 21):
    raw = load_rest(subject, RUNS["${p.cond}"])
    spec = raw.compute_psd(
        method="welch", fmin=1.0, fmax=40.0, picks=["O1", "O2"],
        n_fft=${n}, n_per_seg=${n}, n_overlap=${n / 2}, window="hann", verbose="error",
    )
    freqs = spec.freqs
    p = spec.get_data().mean(axis=0) * 1e12  # µV²/Hz, mean of O1 and O2
    paf, has_peak, cog = iaf(freqs, p, 7.0, 14.0)
    spectra.append(10 * np.log10(p))  # dB re 1 µV²/Hz
    ${p.estimator === 'paf' ? 'iafs.append(paf if has_peak else np.nan)  # no peak: left out of the IAF-aligned average' : 'iafs.append(cog)'}

spectra, iafs = np.array(spectra), np.array(iafs)
${
  p.aligned
    ? `# Re-express each spectrum against frequency relative to its own IAF (${p.estimator === 'paf' ? 'PAF' : 'CoG'}), then average.
offsets = np.arange(-6.0, 16.01, 0.25)
keep = ~np.isnan(iafs)
aligned = np.array([np.interp(f0 + offsets, freqs, s) for f0, s in zip(iafs[keep], spectra[keep])])
group = aligned.mean(axis=0)
x = offsets
search = (x >= -3) & (x <= 3)  # look for the group peak near the IAF`
    : `# Average in absolute frequency (no alignment)
group = spectra.mean(axis=0)
x = freqs
search = (x >= 6) & (x <= 15)  # look for the group peak in the alpha region`
}
k = np.flatnonzero(search)[np.argmax(group[search])]
# Width of the contiguous region around the peak that stays within 3 dB of it
lo, hi = k, k
while lo > 0 and group[lo - 1] >= group[k] - 3:
    lo -= 1
while hi < len(group) - 1 and group[hi + 1] >= group[k] - 3:
    hi += 1
${p.aligned ? 'print(f"{keep.sum()} participants; group peak {group[k]:.1f} dB at IAF {x[k]:+.2f} Hz")' : 'print(f"group peak {group[k]:.1f} dB at {x[k]:.2f} Hz")'}
print(f"-3 dB width {x[hi] - x[lo]:.2f} Hz")
`;
}

export interface ClassicCodeParams {
  iafB: number;
  aperiodic: boolean;
}

export function classicCode(p: ClassicCodeParams): string {
  return `import numpy as np

# Two simulated resting spectra that differ only in their individual alpha frequency (IAF)
freqs = np.arange(1.0, 40.01, 0.25)


def spectrum(iaf):
    alpha = 20 * np.exp(-((freqs - iaf) ** 2) / (2 * 1.2**2))  # alpha peak, SD 1.2 Hz
    background = ${p.aperiodic ? '30 * freqs**-1.2  # aperiodic 1/f background' : 'np.full_like(freqs, 0.5)  # flat background'}
    return alpha + background  # µV²/Hz


def band_power(p, f1, f2, include_upper=False):
    """Power in [f1, f2), or [f1, f2] if include_upper (the COBIDAS beta band includes 30 Hz)."""
    sel = (freqs >= f1) & ((freqs <= f2) if include_upper else (freqs < f2))
    return p[sel].sum() * 0.25  # µV²


for name, iaf in {"A": 10.5, "B": ${num(p.iafB, 2)}}.items():
    p = spectrum(iaf)
    fixed = band_power(p, 4, 8), band_power(p, 8, 13)  # COBIDAS theta 4 to <8 Hz, alpha 8 to <13 Hz
    indiv = band_power(p, iaf - 6, iaf - 4), band_power(p, iaf - 4, iaf + 2)  # anchored to the IAF
    print(f"{name}: IAF {iaf:.2f} Hz")
    print(f"   fixed bands:         theta {fixed[0]:5.2f}  alpha {fixed[1]:5.2f}  theta/alpha {fixed[0] / fixed[1]:.3f}")
    print(f"   individualized:      theta {indiv[0]:5.2f}  alpha {indiv[1]:5.2f}  theta/alpha {indiv[0] / indiv[1]:.3f}")
    print(f"   fixed theta/beta (beta 13 to 30 Hz): {fixed[0] / band_power(p, 13, 30, include_upper=True):.2f}")
`;
}
