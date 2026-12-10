/**
 * MNE-Python code for the demos on the "Measuring ERPs" page, built from each demo's controls.
 * MEASURES_PY mirrors src/lib/dsp/erpMeasures.ts; SIM_PY mirrors ../emSim.ts. Random numbers differ
 * from the browser's, so results with noise are close but not identical; without noise they match.
 */

import { ERPCORE_FILES } from './erpcoreFiles';
import { erpcoreLoader, type ErpcorePythonParadigm } from './erpcore';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

export const MEASURES_PY = `import numpy as np
from scipy.integrate import cumulative_trapezoid


def window(times, tmin, tmax):
    """Samples with tmin <= t <= tmax (both edges included, as in Evoked.crop)."""
    return (times >= tmin - 1e-9) & (times <= tmax + 1e-9)


def mean_amplitude(x, times, tmin, tmax):
    return x[window(times, tmin, tmax)].mean()


def local_peak(x, times, tmin, tmax, sign=1, k=3):
    """Largest point >= both neighbours and > the mean of the k points on each side."""
    best = None
    for i in np.flatnonzero(window(times, tmin, tmax)):
        if i < k or i > len(x) - 1 - k:
            continue
        v = sign * x[i]
        if (v >= sign * x[i - 1] and v >= sign * x[i + 1]
                and v > sign * x[i - k:i].mean() and v > sign * x[i + 1:i + k + 1].mean()
                and (best is None or v > sign * x[best])):
            best = i
    return None if best is None else (x[best], times[best])


def frac_area_latency(x, times, tmin, tmax, frac=0.5, sign=1):
    """Time at which the area of the component's polarity reaches frac of its total in the window."""
    m = window(times, tmin, tmax)
    cum = cumulative_trapezoid(np.maximum(sign * x[m], 0), times[m], initial=0)
    if cum[-1] <= 0:
        return np.nan
    target = frac * cum[-1]
    j = max(int(np.argmax(cum >= target)), 1)
    f = (target - cum[j - 1]) / (cum[j] - cum[j - 1]) if cum[j] > cum[j - 1] else 0.0
    return times[m][j - 1] + f * (times[m][j] - times[m][j - 1])


def frac_peak_latency(x, times, tmin, tmax, frac=0.5, sign=1):
    """Onset: going back from the peak, where the signal first falls below frac of the peak."""
    idx = np.flatnonzero(window(times, tmin, tmax))
    ipk = idx[np.argmax(sign * x[idx])]
    target = frac * sign * x[ipk]
    for i in range(ipk, idx[0], -1):
        hi, lo = sign * x[i], sign * x[i - 1]
        if lo < target <= hi:
            return times[i - 1] + (target - lo) / (hi - lo) * (times[i] - times[i - 1])
    return np.nan
`;

export const SIM_PY = `from scipy.signal import lfilter

SFREQ = 250.0
TIMES = np.arange(-50, 201) / SFREQ  # -0.2 to 0.8 s
AR = 0.9  # AR(1) noise: correlation falls to 1/e after about 40 ms


def bump(amp, lat, sd):
    return amp * np.exp(-((TIMES - lat) ** 2) / (2 * sd**2))


def waveform(p3_shift=0.0, p3_scale=1.0):
    """N1 (-4 µV, 100 ms), P2 (+3 µV, 180 ms) and P3 (+8 µV, 450 ms), in µV."""
    return (bump(-4.0, 0.10, 0.02) + bump(3.0, 0.18, 0.03)
            + bump(8.0 * p3_scale, 0.45 + p3_shift, 0.08))


def average(wave, n_trials, noise_sd, rng):
    """Average of n_trials trials: the waveform plus AR(1) noise of SD noise_sd / sqrt(n_trials),
    baseline-corrected on -200 to 0 ms."""
    e = rng.standard_normal(len(TIMES) + 200)
    noise = lfilter([np.sqrt(1 - AR**2)], [1, -AR], e)[200:]  # drop the start-up transient
    x = wave + noise_sd / np.sqrt(n_trials) * noise
    return x - x[TIMES <= 0].mean()
`;

export interface ExplorerParams {
  comp: 'P3' | 'N1';
  t0: number; // s
  t1: number; // s
  nTrials: number;
  noiseSd: number;
  frac: number;
}

export function explorerCode(p: ExplorerParams, seed: number): string {
  const sign = p.comp === 'P3' ? 1 : -1;
  const mode = sign > 0 ? 'pos' : 'neg';
  return `${MEASURES_PY}${SIM_PY}
import mne

rng = np.random.default_rng(${seed})
x = average(waveform(), n_trials=${p.nTrials}, noise_sd=${num(p.noiseSd, 1)}, rng=rng)  # µV
evoked = mne.EvokedArray(x[np.newaxis] * 1e-6, mne.create_info(["Pz"], SFREQ, "eeg"), tmin=TIMES[0])

tmin, tmax = ${num(p.t0)}, ${num(p.t1)}  # measurement window (s), chosen before looking at the data
ch, lat, amp = evoked.get_peak(tmin=tmin, tmax=tmax, mode="${mode}", return_amplitude=True)
mean_amp = evoked.copy().crop(tmin, tmax).data.mean() * 1e6
lp = local_peak(x, TIMES, tmin, tmax, sign=${sign})
fal = frac_area_latency(x, TIMES, tmin, tmax, frac=${num(p.frac, 2)}, sign=${sign})
fpl = frac_peak_latency(x, TIMES, tmin, tmax, frac=${num(p.frac, 2)}, sign=${sign})

print(f"peak {amp * 1e6:.2f} µV at {lat * 1e3:.0f} ms")
print("local peak", "none" if lp is None else f"{lp[0]:.2f} µV at {lp[1] * 1e3:.0f} ms")
print(f"mean amplitude {mean_amp:.2f} µV")
print(f"${Math.round(p.frac * 100)}% area latency {fal * 1e3:.0f} ms, ${Math.round(p.frac * 100)}% peak latency (onset) {fpl * 1e3:.0f} ms")

# Bias: average each measure over many simulated averages with the same number of trials
true = waveform()
true_peak = ${sign} * np.max(${sign} * true[window(TIMES, tmin, tmax)])
reps = [average(true, ${p.nTrials}, ${num(p.noiseSd, 1)}, rng) for _ in range(400)]
peaks = [${sign} * np.max(${sign} * r[window(TIMES, tmin, tmax)]) for r in reps]
means = [mean_amplitude(r, TIMES, tmin, tmax) for r in reps]
print(f"peak amplitude: true {true_peak:.2f}, average of estimates {np.mean(peaks):.2f} µV")
print(f"mean amplitude: true {mean_amplitude(true, TIMES, tmin, tmax):.2f}, "
      f"average of estimates {np.mean(means):.2f} µV")
`;
}

export interface JackknifeParams {
  nSubj: number;
  nTrials: number;
  noiseSd: number;
  shiftMs: number;
  latSdMs: number;
  measure: 'fpl' | 'fal';
}

export function jackknifeCode(p: JackknifeParams, seed: number): string {
  const N_EXP_PY = 300;
  const fn = p.measure === 'fpl' ? 'frac_peak_latency' : 'frac_area_latency';
  return `${MEASURES_PY}${SIM_PY}
from scipy import stats

rng = np.random.default_rng(${seed})
n_subj, n_trials, noise_sd = ${p.nSubj}, ${p.nTrials}, ${num(p.noiseSd, 1)}
shift, lat_sd = ${num(p.shiftMs / 1000)}, ${num(p.latSdMs / 1000)}  # condition effect and between-subject SD (s)
tmin, tmax = 0.25, 0.75


def measure(x):
    return ${fn}(x, TIMES, tmin, tmax, frac=0.5, sign=1)


def experiment():
    """Averages per participant and condition; each participant has their own latency and size."""
    offsets = rng.normal(0, lat_sd, n_subj)
    scales = np.maximum(0.3, 1 + 0.25 * rng.standard_normal(n_subj))
    avg_a = np.array([average(waveform(o, s), n_trials, noise_sd, rng) for o, s in zip(offsets, scales)])
    avg_b = np.array([average(waveform(o + shift, s), n_trials, noise_sd, rng) for o, s in zip(offsets, scales)])
    return avg_a, avg_b


def analyse(avg_a, avg_b):
    # 1) Single-participant scoring: measure each average, paired t-test
    d = np.array([measure(b) - measure(a) for a, b in zip(avg_a, avg_b)])
    p_single = stats.ttest_1samp(d, 0).pvalue
    # 2) Jackknife: measure each leave-one-out grand average, then correct t by (n - 1)
    loo = lambda avgs: (avgs.sum(0) - avgs) / (n_subj - 1)
    J = np.array([measure(b) - measure(a) for a, b in zip(loo(avg_a), loo(avg_b))])
    t_jk = stats.ttest_1samp(J, 0).statistic / (n_subj - 1)  # Ulrich & Miller (2001)
    p_jk = 2 * stats.t.sf(abs(t_jk), n_subj - 1)
    return d, J, p_single, t_jk, p_jk


avg_a, avg_b = experiment()
d, J, p_single, t_jk, p_jk = analyse(avg_a, avg_b)
retrieved = n_subj * J.mean() - (n_subj - 1) * J  # Smulders (2010)
print(f"single participants: mean difference {np.mean(d) * 1e3:.1f} ms, p = {p_single:.3g}")
print(f"jackknife: difference of grand averages "
      f"{(measure(avg_b.mean(0)) - measure(avg_a.mean(0))) * 1e3:.1f} ms, t({n_subj - 1}) = {t_jk:.2f}, p = {p_jk:.3g}")
print("retrieved single-participant differences (ms):", np.round(retrieved * 1e3, 1))

# How often does each method find the difference? (NaN latencies count as not significant)
res = np.array([analyse(*experiment())[2::2] for _ in range(${N_EXP_PY})])
print(f"p < .05 in {np.mean(res[:, 0] < 0.05):.0%} (single participants) "
      f"and {np.mean(res[:, 1] < 0.05):.0%} (jackknife) of ${N_EXP_PY} experiments")
`;
}

export interface WindowsParams {
  nSubj: number;
  nElec: number;
  noiseSd: number;
  nExp: number;
}

export function windowsCode(p: WindowsParams, seed: number): string {
  return `import numpy as np
from scipy import stats
from scipy.signal import lfilter

# Null experiments in the spirit of Luck & Gaspelin (2017): the trials of each participant are split
# at random into two "conditions" (512 and 128 trials), so every difference between them is noise.
rng = np.random.default_rng(${seed})
SFREQ, AR, RHO = 125.0, 0.81, 0.5  # 125 Hz keeps the simulation fast; AR(1) noise, 1/e after ~40 ms
TIMES = np.arange(-25, 70) / SFREQ  # -0.2 to 0.552 s
n_subj, n_elec, noise_sd, n_exp = ${p.nSubj}, ${p.nElec}, ${num(p.noiseSd, 1)}, ${p.nExp}
n_trials = (512, 128)
weights = np.linspace(1.0, 0.3, n_elec)  # the ERP is largest at electrode 0 ...
erp = np.outer(weights, 5.0 * np.exp(-((TIMES - 0.2) ** 2) / (2 * 0.04**2)))  # ... a P2 at 200 ms
WIDTH = 0.1  # 100 ms windows
search = (TIMES >= 0.05) & (TIMES <= 0.5)


def noise(shape):
    e = rng.standard_normal(shape[:-1] + (shape[-1] + 200,))
    return lfilter([np.sqrt(1 - AR**2)], [1, -AR], e, axis=-1)[..., 200:]


def averages(n):
    """(n_subj, n_elec, n_times) averages of n trials; noise correlated across electrodes (RHO)."""
    common = noise((n_subj, 1, len(TIMES)))
    own = noise((n_subj, n_elec, len(TIMES)))
    x = erp + noise_sd / np.sqrt(n) * (np.sqrt(RHO) * common + np.sqrt(1 - RHO) * own)
    return x - x[..., TIMES <= 0].mean(-1, keepdims=True)


def test(a, b, elec, centre):
    w = (TIMES >= centre - WIDTH / 2 - 1e-9) & (TIMES <= centre + WIDTH / 2 + 1e-9)
    return stats.ttest_rel(a[:, elec, w].mean(-1), b[:, elec, w].mean(-1)).pvalue < 0.05


hits = {"a priori": 0, "collapsed localizer": 0, "chosen from the difference": 0}
for _ in range(n_exp):
    a, b = averages(n_trials[0]), averages(n_trials[1])
    hits["a priori"] += test(a, b, 0, 0.2)  # window and electrode fixed in advance
    collapsed = ((a + b) / 2).mean(0)  # grand average of both conditions together
    e, t = np.unravel_index(np.argmax(np.where(search, collapsed, -np.inf)), collapsed.shape)
    hits["collapsed localizer"] += test(a, b, e, np.clip(TIMES[t], 0.1, 0.45))
    diff = np.abs((a - b).mean(0))  # grand-average difference: looking at the effect itself
    e, t = np.unravel_index(np.argmax(np.where(search, diff, -np.inf)), diff.shape)
    hits["chosen from the difference"] += test(a, b, e, np.clip(TIMES[t], 0.1, 0.45))

for k, v in hits.items():
    print(f"{k}: {100 * v / n_exp:.1f}% of null experiments significant at p < .05")
`;
}

export interface RealDataParams {
  paradigm: ErpcorePythonParadigm;
  channel: string;
  win: [number, number];
  measure: 'mean' | 'peak' | 'fal';
  pol: 'positive' | 'negative';
  conditions: string[];
}

export function realDataCode(p: RealDataParams): string {
  const subjects = Object.keys(ERPCORE_FILES[p.paradigm]).map(Number).sort((a, b) => a - b).slice(0, 3);
  const sign = p.pol === 'positive' ? 1 : -1;
  const chan = p.channel === 'FP1' ? 'Fp1' : p.channel === 'FP2' ? 'Fp2' : p.channel;
  const scoreLine =
    p.measure === 'mean'
      ? `return x[i0:i1 + 1].mean()  # mean amplitude (µV)`
      : p.measure === 'peak'
        ? `return ${sign} * np.max(${sign} * x[i0:i1 + 1])  # peak amplitude (µV), unfiltered`
        : `return frac_area_latency(x, times, times[i0], times[i1], 0.5, sign=${sign}) * 1e3  # ms`;
  return `${erpcoreLoader(p.paradigm, subjects)}
${MEASURES_PY}from scipy import stats

SUBJECTS = [${subjects.join(', ')}]  # the demo uses all included participants
t0, t1 = ${num(p.win[0] / 1000)}, ${num(p.win[1] / 1000)}  # measurement window (s)


def score(x, times):
    # Window edges snap to the nearest samples, both included (ERPLAB's convention, used by ERP CORE)
    i0, i1 = np.argmin(np.abs(times - t0)), np.argmin(np.abs(times - t1))
    ${scoreLine}


rows = []
for s in SUBJECTS:
    a = erpcore_average("${p.paradigm}", s, 1)  # ${p.conditions[0]}
    b = erpcore_average("${p.paradigm}", s, 2)  # ${p.conditions[1]}
    xa, xb = (ev.copy().pick("${chan}").data[0] * 1e6 for ev in (a, b))
    rows.append([score(xa, a.times), score(xb, a.times), score(xa - xb, a.times)])
    print(s, "${p.conditions[0]} {:.3f}  ${p.conditions[1]} {:.3f}  difference {:.3f}".format(*rows[-1]))

d = np.array(rows)[:, 2]
${
    p.measure === 'fal'
      ? `d = d[np.isfinite(d)]  # latency of the difference wave (ms); NaN if it has no area of that polarity
print(f"difference wave: {d.mean():.1f} ± {d.std(ddof=1):.1f} ms (mean ± SD, {len(d)} participants)")`
      : `res = stats.ttest_1samp(d, 0)  # paired test of the condition difference
print(f"difference: mean {d.mean():.3f}, t({len(d) - 1}) = {res.statistic:.3f}, "
      f"p = {res.pvalue:.3f}, dz = {d.mean() / d.std(ddof=1):.2f}")`
  }
`;
}
