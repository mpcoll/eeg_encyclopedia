/**
 * MNE-Python code for the demos on the compare-erp-measures page, built from each demo's current
 * controls. The simulation mirrors cmpSim.ts; the measures mirror src/lib/dsp/erpMeasures.ts and
 * cmpMeasures.ts (peak amplitude and latency via Evoked.get_peak).
 */

import { erpcoreLoader } from './erpcore';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** Simulation of one participant's average (P3 + slow wave + EEG-like noise), as in cmpSim.ts. */
export const SIM_PY = `import numpy as np
import mne

sfreq = 250.0
times = np.arange(-0.2, 0.8 + 0.5 / sfreq, 1 / sfreq)  # 251 samples
info = mne.create_info(["Pz"], sfreq, "eeg")
rng = np.random.default_rng(0)


def gauss(t, mu, sd):
    return np.exp(-((t - mu) ** 2) / (2 * sd**2))


def eeg_noise():
    """Unit-variance noise: a 1/f^1.5 background (80% of the variance) plus white noise."""
    nfft = 256
    f = np.minimum(np.arange(nfft), nfft - np.arange(nfft)).astype(float)
    f[0] = 1.0
    pink = np.fft.ifft(np.fft.fft(rng.standard_normal(nfft)) * f**-0.75).real[: len(times)]
    pink = (pink - pink.mean()) / pink.std()
    return np.sqrt(0.8) * pink + np.sqrt(0.2) * rng.standard_normal(len(times))


def simulate_average(n_trials, noise_sd, jitter=0.0, slow=0.0, amp=10.0, lat=0.4, lowpass=None):
    """One participant's average of n_trials trials, as an Evoked (baseline -200 to 0 ms).
    The noise of an average of N trials has the distribution of one trial's noise / sqrt(N)."""
    lats = lat + jitter * rng.standard_normal(n_trials)
    p3 = amp * gauss(times[None, :], lats[:, None], 0.07).mean(axis=0)
    y = p3 + slow * gauss(times, 0.65, 0.15) + noise_sd / np.sqrt(n_trials) * eeg_noise()
    evoked = mne.EvokedArray(y[None, :] * 1e-6, info, tmin=times[0], nave=n_trials, verbose=False)
    if lowpass:
        evoked.filter(None, lowpass, verbose=False)
    return evoked.apply_baseline((None, 0), verbose=False)


def expected_average(jitter=0.0, slow=0.0, amp=10.0, lat=0.4, lowpass=None):
    """The noise-free average: Gaussian jitter widens the P3 and lowers its peak, keeping its area."""
    s = np.sqrt(0.07**2 + jitter**2)
    y = amp * 0.07 / s * gauss(times, lat, s) + slow * gauss(times, 0.65, 0.15)
    evoked = mne.EvokedArray(y[None, :] * 1e-6, info, tmin=times[0], verbose=False)
    if lowpass:
        evoked.filter(None, lowpass, verbose=False)
    return evoked.apply_baseline((None, 0), verbose=False)
`;

/** The measures, for a positive component in the window [tmin, tmax]. */
export const MEASURES_PY = `

def scores(evoked, tmin, tmax):
    """Amplitude (µV, µV·ms) and latency (ms) measures of a positive component in [tmin, tmax]."""
    t = evoked.times
    y = evoked.data[0] * 1e6
    sel = np.flatnonzero((t >= tmin - 1e-9) & (t <= tmax + 1e-9))
    i0, i1 = sel[0], sel[-1]
    yw, tw = y[sel], t[sel]
    # strict=False: a noisy average can be negative throughout the window; its maximum is still the peak
    _, lat, amp = evoked.get_peak(tmin=tmin, tmax=tmax, mode="pos", return_amplitude=True, strict=False)
    ipk = int(np.argmin(np.abs(t - lat)))
    amp *= 1e6

    # local peak: largest point above its neighbours and above the mean of the 3 points on each side
    local = np.nan
    for i in range(max(i0, 3), min(i1, len(y) - 4) + 1):
        if y[i] > y[i - 1] and y[i] > y[i + 1] and y[i] > y[i - 3:i].mean() and y[i] > y[i + 1:i + 4].mean():
            local = y[i] if np.isnan(local) else max(local, y[i])

    pos = np.clip(yw, 0, None)
    cum = np.concatenate([[0.0], np.cumsum((pos[1:] + pos[:-1]) / 2 * np.diff(tw))])
    fal = np.interp(0.5 * cum[-1], cum, tw) if cum[-1] > 0 else np.nan  # 50% fractional area latency

    fpl = np.nan  # 50% fractional peak latency: back from the peak to the half-amplitude crossing
    for i in range(ipk, i0, -1):
        if y[i - 1] < 0.5 * amp <= y[i]:
            fpl = t[i - 1] + (0.5 * amp - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])
            break

    adaptive = y[(t >= lat - 0.02 - 1e-9) & (t <= lat + 0.02 + 1e-9)].mean()  # mean of ±20 ms around the peak
    centroid = (tw * pos).sum() / pos.sum() if pos.sum() > 0 else np.nan
    return {
        "Peak amplitude": amp,
        "Local peak amplitude": local,
        "Mean amplitude": yw.mean(),
        "Positive area": 1000 * cum[-1],
        "Adaptive mean": adaptive,
        "Peak latency": 1000 * lat,
        "50% peak latency": 1000 * fpl,
        "50% area latency": 1000 * fal,
        "Centroid latency": 1000 * centroid,
    }
`;

export interface ArenaCodeParams {
  R: number;
  nTrials: number;
  noise: number;
  jitterMs: number;
  slow: number;
  win: { t0: number; t1: number };
  lowpass: boolean;
}

export function arenaCode(p: ArenaCodeParams): string {
  const lp = p.lowpass ? '20.0' : 'None';
  return `${SIM_PY}${MEASURES_PY}

# Current settings of the demo
n_trials, noise_sd, jitter, slow = ${p.nTrials}, ${num(p.noise)}, ${num(p.jitterMs / 1000)}, ${num(p.slow)}
tmin, tmax, lowpass, n_participants = ${num(p.win.t0)}, ${num(p.win.t1)}, ${lp}, ${p.R}
cond = dict(jitter=jitter, slow=slow, lowpass=lowpass)

sim = [scores(simulate_average(n_trials, noise_sd, **cond), tmin, tmax) for _ in range(n_participants)]
ref = scores(expected_average(**cond), tmin, tmax)
bigger = scores(expected_average(amp=11.0, **cond), tmin, tmax)  # P3 1 µV larger
later = scores(expected_average(lat=0.42, **cond), tmin, tmax)  # P3 20 ms later

print(f"{'measure':22s} {'noise-free':>10s} {'bias':>8s} {'SD':>8s} {'sens.':>7s} {'SD/sens.':>9s} {'undef.':>7s}")
for name in ref:
    v = np.array([s[name] for s in sim])
    ok = v[np.isfinite(v)]
    # change of the score per µV of P3 amplitude, or per ms of P3 latency
    sens = (later[name] - ref[name]) / 20 if name.endswith("latency") else bigger[name] - ref[name]
    print(f"{name:22s} {ref[name]:10.1f} {ok.mean() - ref[name]:+8.1f} {ok.std(ddof=1):8.1f} "
          f"{sens:7.2f} {ok.std(ddof=1) / abs(sens):9.1f} {100 * (1 - len(ok) / len(v)):6.0f}%")
`;
}

export interface ClassicCodeParams {
  R: number;
  nTrials: number;
  noiseLevels: number[];
  win: { t0: number; t1: number };
  lowpass: boolean;
}

/** Clayson et al. (2013)-style sweep: bias and SD of each measure as the noise increases. */
export function classicCode(p: ClassicCodeParams): string {
  return `${SIM_PY}${MEASURES_PY}

# Increasing noise, as in Clayson, Baldwin & Larson (2013): the same true P3 (10 µV at 400 ms)
# measured from averages of ${p.nTrials} trials with more and more background noise.
n_trials, tmin, tmax, n_participants, lowpass = ${p.nTrials}, ${num(p.win.t0)}, ${num(p.win.t1)}, ${p.R}, ${p.lowpass ? '20.0' : 'None'}
names = ["Mean amplitude", "Adaptive mean", "Peak amplitude", "Peak latency", "Centroid latency"]
truth = scores(expected_average(lowpass=lowpass), tmin, tmax)

for noise_sd in [${p.noiseLevels.join(', ')}]:
    sim = [scores(simulate_average(n_trials, noise_sd, lowpass=lowpass), tmin, tmax) for _ in range(n_participants)]
    print(f"noise {noise_sd:3d} µV | " + " | ".join(
        f"{name}: bias {np.nanmean([s[name] for s in sim]) - truth[name]:+.1f}, "
        f"SD {np.nanstd([s[name] for s in sim], ddof=1):.1f}" for name in names))
`;
}

export interface JackknifeCodeParams {
  nExp: number;
  nSubjects: number;
  nTrials: number;
  noise: number;
  deltaMs: number;
  subjLatSdMs: number;
}

/** Latency difference between two conditions: single-participant scores vs jackknife. */
export function jackknifeCode(p: JackknifeCodeParams): string {
  return `${SIM_PY}
from scipy import stats


def latency(t, y, kind, tmin=0.2, tmax=0.7):
    """Latency (ms) of the positive component in [tmin, tmax] of the waveform y."""
    sel = np.flatnonzero((t >= tmin - 1e-9) & (t <= tmax + 1e-9))
    ipk = sel[np.argmax(y[sel])]
    if kind == "peak":
        return 1000 * t[ipk]
    if kind == "50% area":
        pos = np.clip(y[sel], 0, None)
        cum = np.concatenate([[0.0], np.cumsum((pos[1:] + pos[:-1]) / 2 * np.diff(t[sel]))])
        return 1000 * np.interp(0.5 * cum[-1], cum, t[sel]) if cum[-1] > 0 else np.nan
    for i in range(ipk, sel[0], -1):  # 50% peak latency: back from the peak to the half-amplitude crossing
        if y[i - 1] < 0.5 * y[ipk] <= y[i]:
            return 1000 * (t[i - 1] + (0.5 * y[ipk] - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))
    return np.nan


n_experiments, n_subjects, n_trials, noise_sd = ${p.nExp}, ${p.nSubjects}, ${p.nTrials}, ${num(p.noise)}
delta, lat_sd = ${num(p.deltaMs / 1000)}, ${num(p.subjLatSdMs / 1000)}  # true latency difference (B - A); spread across participants
kinds = ["peak", "50% peak", "50% area"]
est = {(k, m): [] for k in kinds for m in ("single", "jackknife")}
sig = {key: 0 for key in est}

for _ in range(n_experiments):
    lats = 0.4 + lat_sd * rng.standard_normal(n_subjects)
    A = np.array([simulate_average(n_trials, noise_sd, lat=l).data[0] for l in lats])
    B = np.array([simulate_average(n_trials, noise_sd, lat=l + delta).data[0] for l in lats])
    # leave-one-out grand averages: row i leaves out participant i
    loo_a = (A.sum(0) - A) / (n_subjects - 1)
    loo_b = (B.sum(0) - B) / (n_subjects - 1)
    for k in kinds:
        # single-participant scores and a paired t test
        d = np.array([latency(times, b, k) - latency(times, a, k) for a, b in zip(A, B)])
        d = d[np.isfinite(d)]
        est[k, "single"].append(d.mean())
        sig[k, "single"] += stats.ttest_1samp(d, 0).pvalue < 0.05
        # jackknife: score the leave-one-out averages; t divided by (n - 1) (Ulrich & Miller, 2001)
        J = np.array([latency(times, b, k) - latency(times, a, k) for a, b in zip(loo_a, loo_b)])
        J = J[np.isfinite(J)]
        n = len(J)
        with np.errstate(divide="ignore", invalid="ignore"):  # identical J (coarse peak latencies): t = ±inf
            t_j = J.mean() / np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
        est[k, "jackknife"].append(J.mean())
        sig[k, "jackknife"] += 2 * stats.t.sf(abs(t_j), n - 1) < 0.05

for (k, m), v in est.items():
    print(f"{k:9s} {m:9s}: mean difference {np.mean(v):5.1f} ms, SD {np.std(v, ddof=1):5.1f} ms, "
          f"p < .05 in {100 * sig[k, m] / n_experiments:.0f}% of experiments")
`;
}

export interface RealCodeParams {
  subjects: number[];
  /** Rare trials per participant, or null for all accepted trials. */
  nRare: number | null;
  lowpass: boolean;
  nBoot: number;
  nSplits: number;
  nShuffles: number;
}

/** ERP CORE P3 at Pz: scores, bootstrapped SME, split-half reliability and a label-shuffle check per measure. */
export function realCode(p: RealCodeParams): string {
  return `${erpcoreLoader('P3', p.subjects)}

from scipy.signal import butter, sosfiltfilt

SUBJECTS = sorted(s for paradigm, s in FILES if paradigm == "P3")  # the 34 included participants
N_RARE = ${p.nRare ?? 'None'}  # rare trials per participant (None: all accepted); frequent: 4 x as many
LOWPASS = ${p.lowpass ? 'True' : 'False'}  # 20 Hz, Butterworth order 4 applied forward and backward (48 dB/octave)
N_BOOT, N_SPLITS, N_SHUFFLES = ${p.nBoot}, ${p.nSplits}, ${p.nShuffles}
rng = np.random.default_rng(1)


def scores(rare, freq, t, sfreq):
    """Scores of the rare - frequent difference at Pz in 300-600 ms (rare, freq: trials x times, µV)."""
    a, b = rare.mean(0), freq.mean(0)
    if LOWPASS:
        sos = butter(4, 20, fs=sfreq, output="sos")
        a, b = sosfiltfilt(sos, a), sosfiltfilt(sos, b)
    a, b = a - a[t <= 0].mean(), b - b[t <= 0].mean()  # baseline -200 to 0 ms
    w = (t >= 0.3 - 1e-9) & (t <= 0.6 + 1e-9)
    d, tw = (a - b)[w], t[w]
    pos = np.clip(d, 0, None)
    cum = np.concatenate([[0.0], np.cumsum((pos[1:] + pos[:-1]) / 2 * np.diff(tw))])
    return {
        "Mean amplitude": d.mean(),
        "Peak amplitude": d.max(),
        "Peak(rare) - peak(frequent)": a[w].max() - b[w].max(),
        "Peak latency": 1000 * tw[d.argmax()],
        "50% area latency": 1000 * np.interp(0.5 * cum[-1], cum, tw) if cum[-1] > 0 else np.nan,
    }


per_subject = []
for subject in SUBJECTS:
    epochs, bins, flagged = load_erpcore("P3", subject)
    x = epochs.get_data(picks="Pz")[:, 0] * 1e6
    t, sfreq = epochs.times, epochs.info["sfreq"]
    ri = np.flatnonzero(np.array([1 in b for b in bins]) & ~flagged)  # accepted rare trials
    fi = np.flatnonzero(np.array([2 in b for b in bins]) & ~flagged)  # accepted frequent trials
    if N_RARE is not None:
        ri = rng.choice(ri, min(N_RARE, len(ri)), replace=False)
        fi = rng.choice(fi, min(4 * N_RARE, len(fi)), replace=False)
    R, F = x[ri], x[fi]
    obs = scores(R, F, t, sfreq)
    # bootstrapped SME: resample each condition's trials with replacement (Luck et al., 2021)
    boot = [scores(R[rng.integers(len(R), size=len(R))], F[rng.integers(len(F), size=len(F))], t, sfreq)
            for _ in range(N_BOOT)]
    # no true difference: reassign the trials to the two conditions at random, same numbers
    pooled = np.concatenate([R, F])
    shuf = []
    for _ in range(N_SHUFFLES):
        perm = rng.permutation(len(pooled))
        shuf.append(scores(pooled[perm[:len(R)]], pooled[perm[len(R):]], t, sfreq))
    # random split halves of each condition
    halves = []
    for _ in range(N_SPLITS):
        pr, pf = rng.permutation(len(R)), rng.permutation(len(F))
        hr, hf = len(R) // 2, len(F) // 2
        halves.append((scores(R[pr[:hr]], F[pf[:hf]], t, sfreq),
                       scores(R[pr[hr:2 * hr]], F[pf[hf:2 * hf]], t, sfreq)))
    per_subject.append(dict(
        obs=obs,
        sme={k: np.nanstd([s[k] for s in boot], ddof=1) for k in obs},
        shuf={k: np.nanmean([s[k] for s in shuf]) for k in obs},
        halves=halves,
    ))


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


print(f"{'measure':30s} {'mean':>8s} {'SD':>7s} {'shuffled':>9s} {'RMS(SME)':>9s} {'split-half':>10s} {'SME rel.':>8s} {'d_z':>6s}")
for k in per_subject[0]["obs"]:
    v = np.array([s["obs"][k] for s in per_subject])
    e = np.array([s["sme"][k] for s in per_subject])
    ok = np.isfinite(v) & np.isfinite(e)
    v, e = v[ok], e[ok]
    r_half = [corr([s["halves"][j][0][k] for s in per_subject], [s["halves"][j][1][k] for s in per_subject])
              for j in range(N_SPLITS)]
    split_half = np.nanmean([2 * r / (1 + r) for r in r_half])  # Spearman-Brown, averaged over splits
    rel_sme = 1 - np.mean(e**2) / v.var(ddof=1)  # Var_true / Var_observed, with Var_true = Var_obs - MS(SME)
    shuffled = np.nanmean([s["shuf"][k] for s in per_subject])
    dz = v.mean() / v.std(ddof=1) if "latency" not in k else np.nan
    print(f"{k:30s} {v.mean():8.2f} {v.std(ddof=1):7.2f} {shuffled:9.2f} {np.sqrt(np.mean(e**2)):9.2f} "
          f"{split_half:10.2f} {rel_sme:8.2f} {dz:6.2f}")
`;
}
