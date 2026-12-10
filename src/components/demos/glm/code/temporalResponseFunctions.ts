/**
 * Python equivalents of the temporal-response-functions demos: the browser's simulation
 * (src/lib/dsp/trfSim.ts, with the same random draws) and the models fitted with mTRFpy
 * (package `mtrf`, pip install mtrf), whose conventions src/lib/dsp/trf.ts follows exactly.
 */

const SIM_PY = `import math

import numpy as np


def mulberry32(seed):
    """The browser's PRNG (src/lib/dsp/random.ts): floats in [0, 1)."""
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def gaussian(rand):
    """Box-Muller standard normal samples, as the browser draws them."""
    spare = []

    def draw():
        if spare:
            return spare.pop()
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = math.sqrt(-2 * math.log(u))
        spare.append(r * math.sin(2 * math.pi * v))
        return r * math.cos(2 * math.pi * v)

    return draw


def coloured_noise(n, beta, randn):
    """1/f^beta noise, zero mean, unit SD (src/lib/dsp/simulate.ts)."""
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.fft([randn() for _ in range(nfft)])
    f = np.minimum(np.arange(nfft), nfft - np.arange(nfft)).astype(float)
    f[0] = 1
    x = np.fft.ifft(X * f ** (-beta / 2)).real[:n]
    x -= x.mean()
    return x / x.std()


def speech_envelope(n, fs, rand):
    """Speech-like envelope: syllable bumps grouped into words, with word gaps and phrase breaks."""
    env, t = np.zeros(n), 0.1 * rand()
    while t < n / fs:
        for _ in range(1 + math.floor(rand() * 4)):  # a word of 1-4 syllables
            d, a = 0.12 + 0.18 * rand(), 0.4 + 0.6 * rand()
            i0, nd = round(t * fs), max(2, round(d * fs))
            for i in range(min(nd, n - i0)):
                env[i0 + i] += a * math.sin(math.pi * (i / nd) ** 0.7) ** 2
            t += d + 0.06 * rand()
        t += 0.15 + 0.35 * rand() if rand() < 0.3 else 0.03 + 0.05 * rand()
    return (env + 0.02) ** 0.6


def true_kernel(t):
    """The simulation's TRF: P1-N1-P2-like deflections at 50, 100 and 190 ms."""
    g = lambda mu, sd: np.exp(-0.5 * ((t - mu) / sd) ** 2)
    return 0.6 * g(0.05, 0.015) - 1.0 * g(0.1, 0.022) + 0.8 * g(0.19, 0.035)


zscore = lambda x: (x - x.mean()) / x.std()
rms = lambda x: np.sqrt(np.mean(x**2))
`;

const FWD_SIM = `

def simulate_forward(n_trials, trial_sec, fs, snr_db, seed):
    """One channel: envelope * TRF + pink noise at snr_db; returns stimulus and response lists."""
    rand = mulberry32(seed)
    randn = gaussian(rand)
    n = round(trial_sec * fs)
    kern = true_kernel(np.arange(round(0.4 * fs) + 1) / fs)
    stim, resp, clean = [], [], []
    for _ in range(n_trials):
        env = speech_envelope(n, fs, rand)
        sig = np.convolve(zscore(env), kern)[:n]
        noise = coloured_noise(n, 1, randn)
        y = sig + rms(sig) / rms(noise) / 10 ** (snr_db / 20) * noise
        stim.append(zscore(env)[:, None])
        resp.append(zscore(y)[:, None])
        clean.append(sig / y.std())
    return stim, resp, clean
`;

const MULTI_SIM = `

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FCz", "C3", "Cz", "C4", "P7", "Pz", "P8", "O1", "O2"]
U = np.array([  # electrode directions (+x right, +y front, +z up; MNE standard_1005)
    [-0.28805, 0.95411, -0.08187],  # Fp1
    [0.27233, 0.95867, -0.08232],  # Fp2
    [-0.76107, 0.63346, -0.1397],  # F7
    [-0.53526, 0.73079, 0.42361],  # F3
    [-0.00669, 0.75806, 0.65215],  # Fz
    [0.53085, 0.74239, 0.40873],  # F4
    [0.75419, 0.64092, -0.1429],  # F8
    [-0.00616, 0.45297, 0.8915],  # FCz
    [-0.72555, 0.05676, 0.68583],  # C3
    [-0.00583, 0.0774, 0.99698],  # Cz
    [0.72843, 0.06521, 0.68201],  # C4
    [-0.79099, -0.61019, -0.04462],  # P7
    [-0.00631, -0.62188, 0.78309],  # Pz
    [0.78754, -0.61456, -0.04583],  # P8
    [-0.3021, -0.9506, 0.07142],  # O1
    [0.28904, -0.95464, 0.07155],  # O2
])
unit = lambda v: np.asarray(v) / np.linalg.norm(v)
TOPO_SPEECH = np.maximum(0, U @ unit([0, 0.35, 0.94])) ** 2  # frontocentral speech-tracking source
TOPO_OCULAR = np.maximum(0, U @ unit([0, 1, -0.1])) ** 4  # frontal-pole, eye-movement-like source


def simulate_multi(n_trials, trial_sec, fs, snr_db, interf_db, seed, ignored_gain=None):
    """16 channels: speech source (attended + ignored_gain x ignored talker), a slow ocular-like
    interfering source (interf_db above the speech source) and pink noise at each channel."""
    rand = mulberry32(seed)
    randn = gaussian(rand)
    n = round(trial_sec * fs)
    kern = true_kernel(np.arange(round(0.4 * fs) + 1) / fs)
    stim, resp = [], []
    for _ in range(n_trials):
        env_a = zscore(speech_envelope(n, fs, rand))
        env_b = zscore(speech_envelope(n, fs, rand)) if ignored_gain is not None else None
        src = np.convolve(env_a, kern)[:n]
        if env_b is not None:
            src = src + ignored_gain * np.convolve(env_b, kern)[:n]
        interf = coloured_noise(n, 2, randn)
        interf *= rms(src) / rms(interf) * 10 ** (interf_db / 20)
        noise_rms = np.sqrt(np.mean((TOPO_SPEECH * rms(src)) ** 2)) / 10 ** (snr_db / 20)
        eeg = np.empty((n, len(CHANNELS)))
        for c in range(len(CHANNELS)):
            noise = coloured_noise(n, 1, randn)
            eeg[:, c] = zscore(TOPO_SPEECH[c] * src + TOPO_OCULAR[c] * interf + noise_rms / rms(noise) * noise)
        stim.append(np.c_[env_a, env_b] if env_b is not None else env_a[:, None])
        resp.append(eeg)
    return stim, resp
`;

export function forwardCode(p: { minutes: number; snrDb: number; lambdas: number[]; lambda: number; seed: number }): string {
  return `${SIM_PY}${FWD_SIM}
import mtrf
from mtrf.stats import nested_crossval

FS, TMIN, TMAX = 64, -0.1, 0.5
stim, resp, clean = simulate_forward(n_trials=${p.minutes * 2}, trial_sec=30, fs=FS, snr_db=${p.snrDb}, seed=${p.seed})
lambdas = np.logspace(${Math.log10(p.lambdas[0])}, ${Math.log10(p.lambdas[p.lambdas.length - 1])}, ${p.lambdas.length})

# leave-one-trial-out r for each lambda, then the model refitted on all trials with the best lambda
trf = mtrf.TRF(direction=1)
r_cv = trf.train(stim, resp, FS, TMIN, TMAX, list(lambdas), k=-1, verbose=False)
print(f"best lambda {lambdas[np.argmax(r_cv)]:.3g}: r = {max(r_cv):.3f}  (optimistic: lambda chosen on these folds)")

# nested cross-validation: lambda chosen without the test trial, which is then tested once
r_test, best = nested_crossval(mtrf.TRF(direction=1), stim, resp, FS, TMIN, TMAX, list(lambdas), k=-1, verbose=False)
print(f"nested r = {np.mean(r_test):.3f}; lambdas chosen: {sorted({float(f'{b:.3g}') for b in best})}")

ceiling = np.mean([np.corrcoef(c, y[:, 0])[0, 1] for c, y in zip(clean, resp)])
print(f"noise ceiling (r of the noise-free response with the data) = {ceiling:.3f}")

# the TRF at one lambda, against the true one (regression weights = trf.weights / FS in mTRFpy)
trf_l = mtrf.TRF(direction=1)
trf_l.train(stim, resp, FS, TMIN, TMAX, ${p.lambda})
w = trf_l.weights[0, :, 0] / FS
print(f"lambda ${p.lambda}: r(estimated, true TRF shape) = {np.corrcoef(w, true_kernel(trf_l.times))[0, 1]:.3f}")
# trf_l.plot()  # or plt.plot(trf_l.times * 1000, w)
`;
}

export function backwardCode(p: { minutes: number; snrDb: number; interfDb: number; lambdas: number[]; seed: number; lagMs: number }): string {
  return `${SIM_PY}${MULTI_SIM}
import mtrf

FS = 32
stim, resp = simulate_multi(n_trials=${p.minutes}, trial_sec=60, fs=FS, snr_db=${p.snrDb}, interf_db=${p.interfDb}, seed=${p.seed})
train, test = slice(0, ${p.minutes - 2}), slice(${p.minutes - 2}, ${p.minutes})
lambdas = list(np.logspace(${Math.log10(p.lambdas[0])}, ${Math.log10(p.lambdas[p.lambdas.length - 1])}, ${p.lambdas.length}))

# backward model (decoder): EEG at 0-250 ms after each sample -> envelope; lambda by leave-one-out
dec = mtrf.TRF(direction=-1)
r_cv = dec.train(stim[train], resp[train], FS, 0, 0.25, lambdas, k=-1, verbose=False)
print(f"lambda {lambdas[int(np.argmax(r_cv))]:.3g}, leave-one-out r = {max(r_cv):.3f}")
_, r_test = dec.predict(stimulus=stim[test], response=resp[test])
print(f"reconstruction r on the {len(stim[test])} held-out minutes = {r_test:.3f}")

# decoder weights (channels x lags) and Haufe patterns. mTRFpy's to_forward uses the zero-lag
# channel covariance at every lag; the full version uses the covariance of the lagged EEG.
X = np.vstack([mtrf.model.lag_matrix(r, np.round(dec.times * FS).astype(int)) for r in resp[train]])  # with bias column
w = dec.weights[:, :, 0]  # channels x lags (lags -250..0 ms)
s_hat = X[:, 1:] @ (w.T.ravel() / FS)
cov = np.cov(X[:, 1:], rowvar=False, bias=True)
A = (cov @ (w.T.ravel() / FS)) / s_hat.var()
pattern = A.reshape(len(dec.times), -1)[::-1]  # forward order: lags 0..250 ms, x channels
lag = int(np.argmin(abs(-dec.times[::-1] * 1000 - ${p.lagMs})))
fp = [CHANNELS.index(c) for c in ("Fp1", "Fp2", "F7", "F8")]
share = lambda v: np.abs(v[fp]).sum() / np.abs(v).sum()
wl = w[:, ::-1][:, lag]
print(f"lag {-dec.times[::-1][lag] * 1000:.0f} ms: share of |weights| at Fp1/Fp2/F7/F8 = {share(wl):.2f}, "
      f"of |pattern| = {share(pattern[lag]):.2f}, of the speech source = {share(TOPO_SPEECH):.2f}")
fwd = dec.to_forward(resp[train])  # mTRFpy's own transformation, for comparison
`;
}

export function attentionCode(p: { snrDb: number; ignoredGain: number; lambda: number; seed: number; minutes: number; segs: number[] }): string {
  return `${SIM_PY}${MULTI_SIM}
import mtrf

FS = 32
stim, resp = simulate_multi(n_trials=${p.minutes}, trial_sec=60, fs=FS, snr_db=${p.snrDb}, interf_db=20, seed=${p.seed},
                            ignored_gain=${p.ignoredGain})
attended = [s[:, :1] for s in stim]
SEGMENTS = [${p.segs.join(', ')}]  # decision windows (s)

correct = {L: [] for L in SEGMENTS}
for i in range(len(stim)):  # leave one minute out: train on the others, decode this one
    train = [j for j in range(len(stim)) if j != i]
    dec = mtrf.TRF(direction=-1)
    dec.train([attended[j] for j in train], [resp[j] for j in train], FS, 0, 0.25, ${p.lambda})
    rec = dec.predict(response=[resp[i]])[0][:, 0]
    for L in SEGMENTS:
        n = L * FS
        for s0 in range(0, len(rec) - n + 1, n):
            seg = slice(s0, s0 + n)
            r_att = np.corrcoef(rec[seg], stim[i][seg, 0])[0, 1]
            r_ign = np.corrcoef(rec[seg], stim[i][seg, 1])[0, 1]
            correct[L].append(r_att > r_ign)
for L in SEGMENTS:
    print(f"{L:>3} s windows: {np.mean(correct[L]):.0%} correct ({len(correct[L])} windows)")
`;
}
