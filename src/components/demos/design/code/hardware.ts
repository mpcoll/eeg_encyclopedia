/** MNE-Python / NumPy code panels for the design-recording/hardware page. */
import { erpcoreRawLoader } from '../../preproc/code/erpcoreRaw';

const py = (v: number) => (Number.isInteger(v) ? `${v}` : `${Number(v.toPrecision(6))}`);

/** The interference budget of HWCommonMode, with NumPy. */
export function commonModeCode(p: {
  ze1: number;
  ze2: number;
  zin: number;
  zgnd: number;
  bodyCurrent: number;
  drlGain: number;
  cmrrDb: number;
  leadCurrent: number;
}): string {
  return `import numpy as np

# Illustrative values (the demo's current settings), SI units
ze1, ze2 = ${py(p.ze1)}, ${py(p.ze2)}   # electrode-skin impedances of the two inputs (ohm)
zin = ${py(p.zin)}                # amplifier input impedance to its common (ohm)
z_gnd = ${py(p.zgnd)}              # impedance of the ground (or DRL) electrode (ohm)
i_body = ${py(p.bodyCurrent)}            # line-frequency current coupled into the body (A)
drl_gain = ${py(p.drlGain)}               # loop gain of a driven-right-leg circuit (0 = plain ground)
cmrr_db = ${py(p.cmrrDb)}               # the amplifier's own common-mode rejection (dB)
i_lead = ${py(p.leadCurrent)}             # line current coupled into each passive lead (A); 0 if active

v_cm = i_body * z_gnd / (1 + drl_gain)                            # body voltage vs amplifier common
divider = abs(v_cm * zin * (ze2 - ze1) / ((zin + ze1) * (zin + ze2)))  # impedance mismatch
amplifier = v_cm / 10 ** (cmrr_db / 20)                            # finite CMRR
leads = i_lead * abs(ze1 - ze2)                                    # lead currents
total = divider + amplifier + leads                                # upper bound (phases may differ)
for name, v in [("common-mode voltage", v_cm), ("mismatch (divider)", divider),
                ("amplifier CMRR", amplifier), ("lead currents", leads), ("total", total)]:
    print(f"{name:22s} {v * 1e6:10.3f} µV")
print(f"system CMRR {20 * np.log10(v_cm / total):.1f} dB")
`;
}

const EEG = `["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
       "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2"]`;

/** What the amplifier recorded (HWRealAmp): offsets, drift and spectra of the raw files. */
export function realAmpCode(): string {
  const subjects = Array.from({ length: 40 }, (_, i) => i + 1);
  return `${erpcoreRawLoader(subjects)}

from scipy.signal import welch

EEG = ${EEG}
offsets, drifts, line_se, line_avg, asd_se, asd_avg = [], [], [], [], [], []
for s in FILES:  # all 40 participants: about 2.7 GB; try FILES = {13: FILES[13]} first
    raw = load_erpcore_raw(s)
    x = raw.get_data(picks=EEG) * 1e6                  # µV, single-ended (vs CMS), as recorded
    sfreq = raw.info["sfreq"]                          # 1024 Hz
    n = x.shape[1] // int(sfreq)
    sec = x[:, : n * int(sfreq)].reshape(len(EEG), n, int(sfreq)).mean(axis=2)  # 1-s means
    offsets.append(np.median(x, axis=1) / 1000)        # mV
    drifts.append((sec.max(axis=1) - sec.min(axis=1)) / 1000)
    avg = x - x.mean(axis=0)                           # average reference
    kw = dict(fs=sfreq, window="hann", nperseg=2048, noverlap=1024, detrend="constant")
    f, p_se = welch(x, **kw)
    _, p_avg = welch(avg, **kw)
    k60 = np.argmin(np.abs(f - 60))
    line_se.append(np.median(np.sqrt(p_se[:, k60])))
    line_avg.append(np.median(np.sqrt(p_avg[:, k60])))
    asd_se.append(np.median(np.sqrt(p_se), axis=0))
    asd_avg.append(np.median(np.sqrt(p_avg), axis=0))

offsets, drifts = np.abs(np.concatenate(offsets)), np.concatenate(drifts)
print(f"|offset| median {np.median(offsets):.1f} mV, 90th percentile {np.percentile(offsets, 90):.1f} mV, "
      f"max {offsets.max():.1f} mV")                   # 10.1, 23.9, 41.3 mV
print(f"drift median {np.median(drifts):.2f} mV, 90th percentile {np.percentile(drifts, 90):.1f} mV")  # 0.76, 3.0
print(f"60 Hz: {np.median(line_se):.2f} µV/√Hz single-ended, {np.median(line_avg):.2f} average reference")  # 1.33, 0.40
# 24 bits with BioSemi's 31.25 nV step span about ±262 mV, far more than these offsets
print(f"range ±{2 ** 23 * 31.25e-9 * 1e3:.0f} mV")
`;
}

/** The skin-potential noise model of HWSkinNoise, with NumPy. */
export function skinNoiseCode(p: { k: number; fc: number }): string {
  return `import numpy as np

# Model of a single-trial noise spectrum (µV²/Hz): background EEG + white noise + skin potentials.
# k sets the skin-potential term (0 = low impedance, abraded skin); illustrative calibration.
k, f0 = ${py(p.k)}, 0.01
fc = ${py(p.fc)}      # high-pass cutoff (Hz; half amplitude, zero-phase, -24 dB/octave); 0 = none

f = np.logspace(-4, 2, 4000)
psd = 30 / (1 + f) + 0.05 + k / (f ** 2 + f0 ** 2)
hp = 1.0 if fc == 0 else 1 / (1 + (fc / f) ** 4)


def box(f, a, b):
    """Fourier transform of the mean over [a, b) (unit area)."""
    return np.exp(-1j * np.pi * f * (a + b)) * np.sinc(f * (b - a))


# The measure: mean 350-650 ms minus mean of the -400-0 ms baseline (Kappenman & Luck, 2010)
gain2 = np.abs(box(f, 0.35, 0.65) - box(f, -0.4, 0.0)) ** 2
var = np.trapezoid(psd * hp ** 2 * gain2, f)          # psd is one-sided
print(f"SD of the single-trial measure: {np.sqrt(var):.2f} µV")
`;
}
