/**
 * Python code (MNE-Python + specparam 2.0) for the demos on the periodic vs aperiodic page, built
 * from each demo's current controls. Real-data demos load the resting-state runs of the PhysioNet
 * EEG Motor Movement/Imagery dataset as data/scripts/make_eegbci_rest_data.py does.
 */

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

const REST_LOADER = `import numpy as np
import mne
from mne.datasets import eegbci

# Resting-state EEG from the PhysioNet EEG Motor Movement/Imagery Dataset
# (https://physionet.org/content/eegmmidb/1.0.0/): run 1 = eyes open, run 2 = eyes closed.
# As in the demo (data/scripts/make_eegbci_rest_data.py): first 60 s, average reference over the
# 64 electrodes, 0.5 Hz high-pass, no notch filter (60 Hz line noise is left in).
RUNS = {"open": 1, "closed": 2}


def load_rest(subject, run):
    (fname,) = eegbci.load_data(subject, [run], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)  # "O1.." -> "O1"
    raw.set_eeg_reference("average")
    raw.filter(0.5, None)
    return raw.crop(0, 60, include_tmax=False)  # 9600 samples at 160 Hz
`;

/** SpectralModel(...) call for the given settings. */
function modelCall(s: FitSettings, indent = ''): string {
  const mp = s.maxNPeaks === null ? 'np.inf' : String(s.maxNPeaks);
  return `SpectralModel(
${indent}    peak_width_limits=[${num(s.widthLo, 2)}, ${num(s.widthHi, 2)}],  # allowed peak bandwidths (Hz)
${indent}    max_n_peaks=${mp},
${indent}    min_peak_height=${num(s.minPeakHeight, 2)},  # in log10 power above the aperiodic fit
${indent}    peak_threshold=${num(s.peakThreshold, 2)},  # in standard deviations of the flattened spectrum
${indent}    aperiodic_mode="${s.aperiodicMode}",
${indent}    verbose=False,
${indent})`;
}

export interface FitSettings {
  widthLo: number;
  widthHi: number;
  /** null = no limit (np.inf, the specparam default). */
  maxNPeaks: number | null;
  minPeakHeight: number;
  peakThreshold: number;
  aperiodicMode: 'fixed' | 'knee';
}

/* ---------- Spectrum builder (simulated) ---------- */

export interface SpectrumParams {
  offset: number;
  exponent: number;
  /** Knee frequency in Hz (0 = no knee); the specparam knee parameter is kneeHz ** exponent. */
  kneeHz: number;
  cf: number;
  height: number;
  /** Full bandwidth as specparam reports it (2 × the Gaussian's standard deviation). */
  bw: number;
}

function specLine(name: string, p: SpectrumParams): string {
  return `${name} = spectrum(offset=${num(p.offset, 2)}, exponent=${num(p.exponent, 2)}, knee_hz=${num(p.kneeHz, 1)}, cf=${num(p.cf, 1)}, height=${num(p.height, 2)}, bw=${num(p.bw, 1)})`;
}

export function builderCode(ref: SpectrumParams, cur: SpectrumParams): string {
  const mode = cur.kneeHz > 0 ? 'knee' : 'fixed';
  return `import numpy as np
from specparam import SpectralModel  # pip install specparam (2.0)

freqs = np.arange(1, 45.5, 0.5)


def spectrum(offset, exponent, knee_hz, cf, height, bw):
    """log10 power (µV²/Hz): aperiodic component plus one Gaussian peak, as specparam models it."""
    knee = knee_hz ** exponent  # specparam's knee parameter; the bend is near knee_hz
    aperiodic = offset - np.log10(knee + freqs ** exponent)
    sd = bw / 2  # specparam reports the bandwidth as 2 standard deviations
    return aperiodic + height * np.exp(-((freqs - cf) ** 2) / (2 * sd ** 2))


${specLine('reference', ref)}
${specLine('current', cur)}

def band(lo, hi, include_hi=False):
    """Frequency mask; COBIDAS MEEG edges include the lower edge and exclude the upper one (beta: 13-30 Hz)."""
    return (freqs >= lo) & ((freqs <= hi) if include_hi else (freqs < hi))


bands = {"theta": band(4, 8), "alpha": band(8, 13), "beta": band(13, 30, include_hi=True)}
for name, sel in bands.items():
    p_ref, p_cur = (10 ** reference[sel]).mean(), (10 ** current[sel]).mean()  # µV²/Hz
    print(f"{name}: {p_ref:.2f} -> {p_cur:.2f} µV²/Hz (x{p_cur / p_ref:.2f})")


def theta_beta(log_power):
    p = 10 ** log_power
    return p[bands["theta"]].mean() / p[bands["beta"]].mean()


print("theta/beta ratio:", theta_beta(reference), "->", theta_beta(current))

# specparam recovers the parameters that generated the current spectrum
fm = SpectralModel(peak_width_limits=[1, 8], max_n_peaks=4, aperiodic_mode="${mode}", verbose=False)
fm.fit(freqs, 10 ** current, [1, 45])
print("aperiodic (offset,${mode === 'knee' ? ' knee,' : ''} exponent):", fm.get_params("aperiodic"))
print("peaks (CF, PW, BW):", fm.get_params("periodic"))
`;
}

/** Between-person spread used by the group and condition modes of the spectrum builder. */
export const GROUP_SIM = {
  /** SD of each person's offset (log10 µV²/Hz), exponent, peak height (log10) and peak frequency (Hz). */
  offSd: 0.15,
  expSd: 0.15,
  heightSd: 0.15,
  cfSd: 0.8,
  /** Conditions: SD of a person's own change in offset, exponent and peak height between conditions. */
  withinSd: 0.05,
  /** Measurement noise per frequency bin (log10). */
  noise: 0.05,
};

export function groupBuilderCode(a: SpectrumParams, b: SpectrumParams, o: { n: number; paired: boolean; seed: number }): string {
  const mode = b.kneeHz > 0 ? 'knee' : 'fixed';
  const S = GROUP_SIM;
  return `import numpy as np
from scipy import stats
from specparam import SpectralModel  # pip install specparam (2.0)

rng = np.random.default_rng(${o.seed})
freqs = np.arange(1, 45.5, 0.5)


def band(lo, hi, include_hi=False):
    """Frequency mask; COBIDAS MEEG edges include the lower edge and exclude the upper one (beta: 13-30 Hz)."""
    return (freqs >= lo) & ((freqs <= hi) if include_hi else (freqs < hi))


bands = {"theta": band(4, 8), "alpha": band(8, 13), "beta": band(13, 30, include_hi=True)}
n = ${o.n}  # ${o.paired ? 'participants, each recorded in both conditions' : 'participants per group'}


def spectrum(offset, exponent, knee_hz, cf, height, bw):
    """log10 power (µV²/Hz): aperiodic component plus one Gaussian peak, as specparam models it."""
    aperiodic = offset - np.log10(knee_hz ** exponent + freqs ** exponent) if knee_hz > 0 else offset - exponent * np.log10(freqs)
    return aperiodic + height * np.exp(-((freqs - cf) ** 2) / (2 * (bw / 2) ** 2))


A = dict(offset=${num(a.offset, 2)}, exponent=${num(a.exponent, 2)}, knee_hz=${num(a.kneeHz, 1)}, cf=${num(a.cf, 1)}, height=${num(a.height, 2)}, bw=${num(a.bw, 1)})
B = dict(offset=${num(b.offset, 2)}, exponent=${num(b.exponent, 2)}, knee_hz=${num(b.kneeHz, 1)}, cf=${num(b.cf, 1)}, height=${num(b.height, 2)}, bw=${num(b.bw, 1)})


def person():
    """One person's deviations from the average parameters."""
    return dict(offset=${S.offSd} * rng.standard_normal(), exponent=${S.expSd} * rng.standard_normal(),
                height=${S.heightSd} * rng.standard_normal(), cf=${S.cfSd} * rng.standard_normal())


def record(avg, dev):
    p = {k: avg[k] + dev.get(k, 0) for k in avg}
    p["height"] = max(p["height"], 0)
    return spectrum(**p) + ${S.noise} * rng.standard_normal(freqs.size)  # plus measurement noise


spectra_a, spectra_b = [], []
for _ in range(n):
    dev_a = person()
${o.paired
    ? `    # the same person in condition B, with a small change of their own
    dev_b = {k: v + (${S.withinSd} * rng.standard_normal() if k != "cf" else 0) for k, v in dev_a.items()}`
    : `    dev_b = person()  # a different person in group B`}
    spectra_a.append(record(A, dev_a))
    spectra_b.append(record(B, dev_b))


def measure(log_power):
    """Band power (µV²/Hz), power above the aperiodic fit (log10) per band, and the exponent."""
    fm = SpectralModel(peak_width_limits=[1, 8], max_n_peaks=4, min_peak_height=0.1,
                       aperiodic_mode="${mode}", verbose=False)
    fm.fit(freqs, 10 ** log_power, [1, 45])
    ap = fm.get_params("aperiodic")  # offset,${mode === 'knee' ? ' knee,' : ''} exponent
    ap_fit = ${mode === 'knee' ? 'ap[0] - np.log10(ap[1] + freqs ** ap[2])' : 'ap[0] - ap[1] * np.log10(freqs)'}
    flat = log_power - ap_fit
    out = {"exponent": ap[-1]}
    for name, sel in bands.items():
        out[name + " band power"] = (10 ** log_power[sel]).mean()
        out[name + " above 1/f"] = flat[sel].mean()
    return out


res_a = [measure(s) for s in spectra_a]
res_b = [measure(s) for s in spectra_b]
test = stats.${o.paired ? 'ttest_rel' : 'ttest_ind'}  # ${o.paired ? 'paired: same participants' : 'independent groups'}
for key in res_a[0]:
    a = np.array([r[key] for r in res_a])
    b = np.array([r[key] for r in res_b])
    if key.endswith("band power"):
        t, p = test(np.log10(b), np.log10(a))  # test band power on a log scale
    else:
        t, p = test(b, a)
    print(f"{key:>18}: A {a.mean():.3g}, B {b.mean():.3g}, t = {t:.1f}, p = {p:.3g}")
`;
}

/* ---------- Fit explorer (real data) ---------- */

export interface ExplorerParams extends FitSettings {
  subject: number;
  channel: string;
  condition: 'open' | 'closed';
  fmin: number;
  fmax: number;
}

export function explorerCode(p: ExplorerParams): string {
  return `${REST_LOADER}from specparam import SpectralModel  # pip install specparam (2.0)

raw = load_rest(${p.subject}, RUNS["${p.condition}"])  # participant ${p.subject}, eyes ${p.condition}

# Welch PSD: 2 s Hann segments with 50% overlap (0.5 Hz bins), as in the demo
spectrum = raw.compute_psd(method="welch", fmin=0.5, fmax=79.5, picks="${p.channel}",
                           n_fft=320, n_per_seg=320, n_overlap=160, window="hann")
freqs = spectrum.freqs
psd = spectrum.get_data()[0] * 1e12  # V²/Hz -> µV²/Hz, so that the offset is in log10 µV²/Hz

fm = ${modelCall(p)}
fm.fit(freqs, psd, [${num(p.fmin, 1)}, ${num(p.fmax, 1)}])  # fit range (Hz)
fm.print()  # aperiodic parameters, peaks (CF, PW, BW) and goodness of fit

offset, ${p.aperiodicMode === 'knee' ? 'knee, ' : ''}exponent = fm.get_params("aperiodic")
peaks = np.atleast_2d(fm.get_params("periodic"))  # one row per peak: CF (Hz), PW (log10), BW (Hz)
print("R²:", fm.get_metrics("gof", "rsquared"), " mean absolute error:", fm.get_metrics("error", "mae"))
fm.plot(plt_log=False)  # data, full model and aperiodic fit
`;
}

/* ---------- Classic result (simulated age groups) ---------- */

export interface ClassicParams {
  n: number;
  dExp: number;
  dAlpha: number;
  pivot: number;
  seed: number;
  estimator: 'specparam' | 'line';
}

export function classicCode(p: ClassicParams, base: { exponent: number; offset: number; expSd: number; offSd: number; alphaH: number; noise: number }): string {
  return `import numpy as np
from scipy import stats
from specparam import SpectralModel  # pip install specparam (2.0)

# Simulated spectra, not the original recordings: two groups of ${p.n}, the older group's exponent
# lower by ${num(p.dExp, 2)} (a rotation around ${p.pivot} Hz) and its alpha peak height changed by ${num(p.dAlpha, 2)} (log10).
rng = np.random.default_rng(${p.seed})
freqs = np.arange(1, 45.5, 0.5)


def simulate(exp_mean, offset_mean, alpha_height):
    exponent = rng.normal(exp_mean, ${num(base.expSd, 2)})
    # individual differences are also rotations around ${p.pivot} Hz, plus some broadband offset
    offset = offset_mean + (exponent - exp_mean) * np.log10(${p.pivot}) + rng.normal(0, ${num(base.offSd, 2)})
    alpha = max(alpha_height + rng.normal(0, 0.1), 0)
    log_power = offset - exponent * np.log10(freqs) + alpha * np.exp(-((freqs - 10) ** 2) / 2)
    return 10 ** (log_power + rng.normal(0, ${num(base.noise, 3)}, freqs.size))  # µV²/Hz, with estimation noise


groups = {
    "younger": [simulate(${num(base.exponent, 2)}, ${num(base.offset, 2)}, ${num(base.alphaH, 2)}) for _ in range(${p.n})],
    "older": [simulate(${num(base.exponent - p.dExp, 2)}, ${num(base.offset, 2)} - ${num(p.dExp, 2)} * np.log10(${p.pivot}), ${num(base.alphaH + p.dAlpha, 2)}) for _ in range(${p.n})],
}

alpha_band = (freqs >= 8) & (freqs < 13)  # COBIDAS MEEG alpha: 8 to <13 Hz
fit_range = (freqs >= 2) & (freqs <= 40)
res = {}
for name, spectra in groups.items():
    band, exps, alpha_pw = [], [], []
    for psd in spectra:
        band.append(np.log10(psd[alpha_band].mean()))  # classic band power (log10 µV²/Hz)
${p.estimator === 'specparam'
    ? `        fm = SpectralModel(peak_width_limits=[1, 8], max_n_peaks=4, min_peak_height=0.1, verbose=False)
        fm.fit(freqs, psd, [2, 40])
        exps.append(fm.get_params("aperiodic", "exponent"))
        peaks = np.atleast_2d(fm.get_params("periodic"))
        in_alpha = (peaks[:, 0] >= 8) & (peaks[:, 0] < 13)
        alpha_pw.append(peaks[in_alpha, 1].max() if in_alpha.any() else 0.0)  # alpha above the 1/f`
    : `        # Simple log-log line over 2-40 Hz, alpha peak included (no peak removal)
        slope, intercept = np.polyfit(np.log10(freqs[fit_range]), np.log10(psd[fit_range]), 1)
        exps.append(-slope)`}
    res[name] = {k: np.array(v) for k, v in (("band", band), ("exponent", exps), ("alpha_pw", alpha_pw)) if v}

for measure in res["younger"]:
    t, pval = stats.ttest_ind(res["older"][measure], res["younger"][measure])
    print(f"{measure}: younger {res['younger'][measure].mean():.3f}, older {res['older'][measure].mean():.3f}, t = {t:.2f}, p = {pval:.3g}")
`;
}
