"""Reference values for src/lib/dsp/pac.ts (phase-amplitude coupling).

Checks, against independent implementations:
- the simulation (Python port of simulatePac, with the browser's PRNG), sample by sample;
- band-pass + analytic signal: mne.filter.filter_data (zero-phase FIR, firwin, Hamming) followed by
  scipy.signal.hilbert;
- estimators: tensorpac 0.6.5 (mean vector length, modulation index, PLV), pactools 0.1
  ('ozkurt' = amplitude-normalized MVL, 'penny' = GLM R²), and van Driel et al.'s debiased MVL
  written out here;
- surrogate z-scores and p-values for circular shifts drawn with the browser's PRNG;
- a small comodulogram of the modulation index.

Usage (needs mne, tensorpac, pactools):
    python data/scripts/make_pac_fixtures.py src/lib/dsp/__tests__/fixtures/pac_ref.json
"""
import json
import math
import sys

import mne
import numpy as np
import pactools
import scipy
import scipy.signal
import tensorpac
from pactools.comodulogram import _one_modulation_index
from tensorpac.methods.meth_pac import mean_vector_length, modulation_index, phase_locking_value

mne.set_log_level("ERROR")


# ---------------------------------------------------------------- browser PRNG and noise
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


def band_noise(n, sfreq, f1, f2, randn):
    """src/lib/dsp/simulate.ts bandNoise: FFT mask, unit RMS (n is a power of two here)."""
    x = np.array([randn() for _ in range(n)])
    X = np.fft.fft(x)
    f = np.minimum(np.arange(n), n - np.arange(n)) * sfreq / n
    X[(f < f1) | (f > f2)] = 0
    y = np.fft.ifft(X).real
    return y / np.sqrt(np.mean(y**2))


def coloured_noise(n, beta, randn):
    x = np.array([randn() for _ in range(n)])
    X = np.fft.fft(x)
    f = np.minimum(np.arange(n), n - np.arange(n)).astype(float)
    f[0] = 1
    y = np.fft.ifft(X * f ** (-beta / 2)).real
    y -= y.mean()
    return y / np.sqrt(np.mean(y**2))


def simulate_pac(sfreq, n, f_slow, slow_amp, f_fast, fast_half, fast_amp, coupling, noise, seed,
                 shape="mono", phi0=np.pi, sharpness=0.0):
    randn = gaussian(mulberry32(seed))
    base = band_noise(n, sfreq, f_slow - 1, f_slow + 1, randn)
    fast_c = band_noise(n, sfreq, f_fast - fast_half, f_fast + fast_half, randn)
    bg = coloured_noise(n, 1, randn)
    z = scipy.signal.hilbert(base)
    phase, env = np.angle(z), np.abs(z)
    if sharpness > 0:
        k = np.arange(1, 21)[:, None]
        slow = env * np.sum(sharpness ** (k - 1) / k * np.sin(k * (phase + np.pi / 2)), axis=0)
        slow *= np.sqrt(n / np.sum(slow**2)) * slow_amp
    else:
        slow = slow_amp * base
    kk = 2 if shape == "bi" else 1
    fast = fast_amp * (1 + coupling * np.cos(kk * (phase - phi0))) * fast_c
    return slow + fast + noise * bg


# ---------------------------------------------------------------- PAC pipeline
def band_analytic(x, sfreq, lo, hi, ltrans, htrans):
    y = mne.filter.filter_data(x, sfreq, lo, hi, l_trans_bandwidth=ltrans, h_trans_bandwidth=htrans,
                               method="fir", phase="zero", fir_window="hamming", fir_design="firwin",
                               pad="reflect_limited")
    return scipy.signal.hilbert(y)


def phase_band(f):
    return f - 1, f + 1, 1.0, 1.0


def amp_band(c, w):
    t = max(2.0, w / 4)
    return c - w / 2, c + w / 2, t, t


def pac_signals(x, sfreq, pb, ab, edge):
    n = len(x)
    zp = band_analytic(x, sfreq, *pb)
    za = band_analytic(x, sfreq, *ab)
    amp_full = np.abs(za)
    amp_phase = np.angle(band_analytic(amp_full, sfreq, *pb))
    sl = slice(edge, n - edge)
    return np.angle(zp)[sl], amp_full[sl], amp_phase[sl]


def estimators(phase, amp, amp_phase):
    pha, am, pam = phase[None, :], amp[None, :], amp_phase[None, :]
    e = np.exp(1j * phase)
    return {
        "mvl": float(mean_vector_length(pha, am)[0, 0]),
        "mvlNorm": float(_one_modulation_index(amp, e, np.linalg.norm(amp), "ozkurt", 0, None)),
        "dpac": float(np.abs(np.mean(amp * (e - e.mean())))),
        "mi": float(modulation_index(pha, am)[0, 0]),
        "plv": float(phase_locking_value(pha, pam)[0, 0]),
        "glm": float(_one_modulation_index(amp, np.c_[np.ones_like(phase), np.cos(phase), np.sin(phase)], 0, "penny", 0, None)),
    }


def surrogate_shifts(n, n_surr, min_shift, seed):
    r = mulberry32(seed)
    span = n - 2 * min_shift
    return [min_shift + int(math.floor(r() * span)) for _ in range(n_surr)]


def main(out):
    sfreq, n, edge = 512, 16384, 512
    base = dict(sfreq=sfreq, n=n, f_slow=6, slow_amp=1.0, f_fast=80, fast_half=10, fast_amp=0.15, noise=1.0)
    cases = [
        dict(name="mono", coupling=0.5, seed=1),
        dict(name="bi", coupling=0.5, seed=2, shape="bi"),
        dict(name="sharp", coupling=0.0, seed=3, sharpness=1.0),
    ]
    res = {"versions": {"mne": mne.__version__, "scipy": scipy.__version__, "tensorpac": tensorpac.__version__,
                        "pactools": pactools.__version__}, "cases": []}
    for c in cases:
        kw = {k: v for k, v in c.items() if k != "name"}
        x = simulate_pac(**base, **kw)
        pairs = []
        for fp, fa, w in [(6, 80, 14), (6, 80, 4), (6, 30, 14), (10, 60, 22)]:
            pb, ab = phase_band(fp), amp_band(fa, w)
            phase, amp, amp_phase = pac_signals(x, sfreq, pb, ab, edge)
            est = estimators(phase, amp, amp_phase)
            idx = [0, 1, 2, 1000, 5000, len(phase) - 1]
            pair = dict(fp=fp, fa=fa, w=w, est=est,
                        phase_idx=idx, phase=[float(phase[i]) for i in idx], amp=[float(amp[i]) for i in idx],
                        amp_phase=[float(amp_phase[i]) for i in idx],
                        amp_sum=float(amp.sum()), amp_sq=float((amp**2).sum()))
            if (fp, fa, w) == (6, 80, 14):
                shifts = surrogate_shifts(len(phase), 50, sfreq, 11)
                surr = {}
                for name in est:
                    vals = []
                    for s in shifts:
                        a2 = np.roll(amp, -s)  # amp[(i + s) % n]
                        ap2 = np.roll(amp_phase, -s)
                        vals.append(estimators(phase, a2, ap2)[name])
                    vals = np.array(vals)
                    obs = est[name]
                    surr[name] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                                      z=float((obs - vals.mean()) / vals.std(ddof=1)),
                                      p=float((np.sum(vals >= obs) + 1) / (len(vals) + 1)))
                pair["surrogates"] = dict(n=50, min_shift=sfreq, seed=11, shifts_head=shifts[:5], stats=surr)
            pairs.append(pair)
        # small comodulogram of the MI, fixed amplitude width 20 Hz
        pf, af = [4, 6, 8], [60, 80, 100]
        comod = []
        for fa in af:
            row = []
            for fp in pf:
                phase, amp, _ = pac_signals(x, sfreq, phase_band(fp), amp_band(fa, 20), edge)
                row.append(float(modulation_index(phase[None], amp[None])[0, 0]))
            comod.append(row)
        res["cases"].append(dict(name=c["name"], opts=dict(base, **kw), x_idx=[0, 1, 100, 8000, n - 1],
                                 x=[float(x[i]) for i in [0, 1, 100, 8000, n - 1]], x_sum=float(x.sum()),
                                 x_sq=float((x**2).sum()), pairs=pairs, comod=dict(pf=pf, af=af, width=20, mi=comod)))
        print(c["name"], {k: round(v, 6) for k, v in pairs[0]["est"].items()})
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
