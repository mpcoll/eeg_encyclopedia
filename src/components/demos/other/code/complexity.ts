/**
 * Python code panels for the entropy and complexity page (MNE-Python + antropy). The surrogate
 * and noise generators are ports of src/lib/dsp/complexity.ts with the browser's random number
 * generator, so the printed values match the demos; the measures are checked against antropy and
 * neurokit2 in data/scripts/make_complexity_fixtures.py.
 */

const RNG_PY = `import math

import numpy as np
import antropy as ant


# ---- the browser's random number generator (src/lib/dsp/random.ts) ----
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def gaussian(rand):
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
`;

const MEASURES_PY = `

def coarse_grain(x, tau):
    n = len(x) // tau
    return x[: n * tau].reshape(n, tau).mean(axis=1)


def mse(x, scales, r_factor=0.15, rescale=False):
    """Multiscale entropy (Costa et al., 2002): r fixed from the original signal unless rescale."""
    out = []
    for tau in scales:
        y = np.ascontiguousarray(coarse_grain(x, tau))
        r = r_factor * (y.std() if rescale else x.std())
        out.append(ant.sample_entropy(y, order=2, tolerance=r))
    return np.array(out)


def measures(x):
    return dict(
        sampen=ant.sample_entropy(x, order=2),              # r = 0.2 SD
        pe=ant.perm_entropy(x, order=3, delay=1, normalize=True),
        lzc=ant.lziv_complexity((x >= np.median(x)).astype(int), normalize=True),
    )
`;

const SURR_PY = `

def phase_randomize(x, seed):
    """Same amplitude spectrum, random Fourier phases (drawn as in the browser)."""
    n = len(x)
    X = np.fft.fft(x)
    rand = mulberry32(seed)
    for k in range(1, n // 2):
        X[k] = np.abs(X[k]) * np.exp(2j * np.pi * rand())
        X[n - k] = np.conj(X[k])
    return np.ascontiguousarray(np.fft.ifft(X).real)
`;

const NOISE_PY = `

def coloured_noise(n, sfreq, exponent, alpha, seed, alpha_freq=10.0, alpha_width=1.0):
    """Gaussian noise with a 1/f^exponent spectrum plus a Gaussian alpha peak; unit SD."""
    g = gaussian(mulberry32(seed))
    X = np.fft.fft([g() for _ in range(n)])
    f = np.arange(n // 2 + 1) * sfreq / n
    p = np.zeros_like(f)
    p[1:] = f[1:] ** -exponent + alpha * alpha_freq ** -exponent * np.exp(
        -((f[1:] - alpha_freq) ** 2) / (2 * alpha_width**2))
    X[: n // 2 + 1] *= np.sqrt(p)
    X[n // 2 + 1:] = np.conj(X[1: n // 2][::-1])
    y = np.fft.ifft(X).real
    return (y - y.mean()) / y.std()
`;

export function cxEegbciCode(p: { channel: string }): string {
  return `${RNG_PY}${MEASURES_PY}${SURR_PY}
import mne
from mne.datasets import eegbci

results = []
for i, subject in enumerate(range(1, 21)):
    for j, (cond, run) in enumerate([("open", 1), ("closed", 2)]):
        (fname,) = eegbci.load_data(subject, [run], update_path=False)
        raw = mne.io.read_raw_edf(fname, preload=True)
        eegbci.standardize(raw)
        raw.set_eeg_reference("average")
        raw.filter(0.5, None)
        raw.crop(0, 60.0, include_tmax=False)
        raw.filter(1.0, 40.0)  # also removes the 60 Hz line noise
        x = raw.get_data(picks="${p.channel}")[0, 1600:1600 + 4096] * 1e6  # 25.6 s from 10 s
        s = phase_randomize(x, seed=1000 + 2 * i + j)
        results.append(dict(subject=subject, cond=cond,
                            **measures(x),
                            **{f"surr_{k}": v for k, v in measures(s).items()},
                            mse=mse(x, range(1, 11)), surr_mse=mse(s, range(1, 11))))`;
}

export function cxSimCode(p: { exponent: number; alpha: number }): string {
  return `${RNG_PY}${MEASURES_PY}${NOISE_PY}
x = coloured_noise(4096, 160.0, exponent=${p.exponent}, alpha=${p.alpha}, seed=3)
print({k: round(v, 3) for k, v in measures(x).items()})

# the same measures over a range of aperiodic exponents
for chi in np.arange(0, 3.01, 0.25):
    y = coloured_noise(4096, 160.0, exponent=chi, alpha=${p.alpha}, seed=3)
    print(chi, {k: round(v, 3) for k, v in measures(y).items()})`;
}

export function cxCostaCode(): string {
  return `${RNG_PY}${MEASURES_PY}${NOISE_PY}
n, scales = 16384, range(1, 21)
white = coloured_noise(n, 160.0, exponent=0.0, alpha=0.0, seed=11)
pink = coloured_noise(n, 160.0, exponent=1.0, alpha=0.0, seed=12)   # 1/f noise
for name, x in [("white", white), ("1/f", pink)]:
    print(name, "r fixed:   ", np.round(mse(x, scales), 2))
    print(name, "r rescaled:", np.round(mse(x, scales, rescale=True), 2))`;
}
