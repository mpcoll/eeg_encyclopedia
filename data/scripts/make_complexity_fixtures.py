"""Reference values for src/lib/dsp/complexity.ts, computed with antropy and numpy.

Inputs are reproducible in the browser: 4096 samples of the EEGBCI resting
recording stored in public/data/eegbci_rest.{json,bin} (participant 1, O1,
eyes open, from 10 s, unfiltered) and white noise drawn with the browser's
PRNG (mulberry32 + Box-Muller, ported below). The EEG segment is also written
to the fixture (int16 values and their scale), so that the tests do not need
the EEGBCI data, which is generated in CI and not committed (run
make_eegbci_rest_data.py first to regenerate this fixture).

Usage: python data/scripts/make_complexity_fixtures.py
Requires antropy 0.2.3, numpy (neurokit2 0.3.0 optional, for a cross-check).
"""

import json
import math
from pathlib import Path

import antropy as ant
import numpy as np
from antropy.entropy import _numba_sampen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/lib/dsp/__tests__/fixtures/complexity_antropy.json"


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


def phase_randomize(x, seed):
    n = len(x)
    X = np.fft.fft(x)
    rand = mulberry32(seed)
    for k in range(1, n // 2):
        ph = 2 * np.pi * rand()
        X[k] = np.abs(X[k]) * np.exp(1j * ph)
        X[n - k] = np.conj(X[k])
    return np.fft.ifft(X).real


def coloured_noise(n, sfreq, exponent, alpha, seed, alpha_freq=10.0, alpha_width=1.0):
    g = gaussian(mulberry32(seed))
    X = np.fft.fft([g() for _ in range(n)])
    f = np.arange(n // 2 + 1) * sfreq / n
    p = np.zeros_like(f)
    p[1:] = f[1:] ** -exponent + alpha * alpha_freq ** -exponent * np.exp(-((f[1:] - alpha_freq) ** 2) / (2 * alpha_width**2))
    X[: n // 2 + 1] *= np.sqrt(p)
    X[n // 2 + 1 :] = np.conj(X[1 : n // 2][::-1])
    y = np.fft.ifft(X).real
    return (y - y.mean()) / y.std()


def coarse_grain(x, tau):
    n = len(x) // tau
    return x[: n * tau].reshape(n, tau).mean(axis=1)


def measures(x):
    x = np.ascontiguousarray(x, dtype=float)
    r15 = 0.15 * x.std()
    return dict(
        sampen=float(ant.sample_entropy(x)),
        sampen_r=float(_numba_sampen(x, 2, 0.3 * x.std())),
        apen=float(ant.app_entropy(x)),
        pe3=float(ant.perm_entropy(x, order=3, delay=1, normalize=True)),
        pe4d2=float(ant.perm_entropy(x, order=4, delay=2, normalize=True)),
        lzc=float(ant.lziv_complexity((x >= np.median(x)).astype(int), normalize=True)),
        mse=[float(_numba_sampen(np.ascontiguousarray(coarse_grain(x, t)), 2, r15)) for t in range(1, 11)],
    )


def main():
    meta = json.loads((ROOT / "public/data/eegbci_rest.json").read_text())
    ints = np.fromfile(ROOT / "public/data/eegbci_rest.bin", dtype="<i2")
    n_ch, n_t = len(meta["channels"]), meta["n_times"]
    ch = meta["channels"].index("O1")
    off = ((0 * len(meta["subjects"]) + 0) * n_ch + ch) * n_t  # open, participant 1
    scale = meta["scale_uv"]["open"][0][ch]
    seg = ints[off + 1600 : off + 1600 + 4096]
    eeg = seg.astype(float) * scale

    g = gaussian(mulberry32(1))
    white = np.array([g() for _ in range(2000)])

    surr = phase_randomize(eeg, 7)
    pink = coloured_noise(4096, 160.0, 1.5, 4.0, 3)
    out = dict(
        eeg_input=dict(ints=seg.tolist(), scale_uv=scale),
        eeg=measures(eeg),
        white=measures(white),
        surrogate=dict(first=surr[:8].tolist(), sum_sq=float(np.sum(surr**2)), measures=measures(surr)),
        noise=dict(first=pink[:8].tolist(), sum_sq=float(np.sum(pink**2)), measures=measures(pink)),
        lz_example=int(ant.lziv_complexity("1001111011000010")),
    )
    try:
        import neurokit2 as nk

        mse_nk, info = nk.entropy_multiscale(eeg, scale=list(range(1, 11)), dimension=2, tolerance=0.15 * eeg.std(), method="MSEn")
        print("neurokit2 MSE scales:", np.round(info["Value"], 4))
        out["neurokit2_mse"] = [float(v) for v in info["Value"]]
    except Exception as e:  # pragma: no cover
        print("neurokit2 check skipped:", e)
    print("antropy MSE scales:  ", np.round(out["eeg"]["mse"], 4))
    print({k: (round(v, 4) if isinstance(v, float) else None) for k, v in out["eeg"].items()})
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
