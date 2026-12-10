/** Python code panels for analysis/compare-connectivity (they reproduce the browser's numbers). */

const RNG = `def mulberry32(seed):
    """The browser's random number generator (src/lib/dsp/random.ts)."""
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

    return draw`;

export function arenaCode(o: { nEpochs: number; mix: number; coupling: number; lagMs: number }): string {
  return `import math
import numpy as np
import scipy.signal
import mne
from mne_connectivity import envelope_correlation, spectral_connectivity_epochs

SFREQ, EPOCH, BAND = 100.0, 200, (8.0, 12.0)
N_EPOCHS, MIX, COUPLING, LAG_MS = ${o.nEpochs}, ${o.mix}, ${o.coupling}, ${o.lagMs}
NOISE, ORDER, REPS = 0.5, 10, 20

${RNG}


def ar2(n, g, f0=10.0, r=0.96, burn=300):
    """AR(2) alpha oscillator with unit variance."""
    a1, a2 = 2 * r * math.cos(2 * math.pi * f0 / SFREQ), -r * r
    y1 = y2 = 0.0
    out = np.zeros(n)
    for t in range(-burn, n):
        y = a1 * y1 + a2 * y2 + g()
        y2, y1 = y1, y
        if t >= 0:
            out[t] = y
    var = ((1 - a2) / (1 + a2)) / ((1 - a2) ** 2 - a1**2)
    return out / math.sqrt(var)


def simulate(coupling=0.0, lag_ms=0, mix=0.0, amp_x=1.0, noise_x=NOISE, noise_y=NOISE, seed=1):
    """Sources X = amp_x*s1, Y = sqrt(1-c^2)*s2 + c*s1 delayed; sensors mix them at zero lag."""
    g = gaussian(mulberry32(seed))
    lag = math.floor(lag_ms / 1000 * SFREQ + 0.5)  # rounds halves up, like JavaScript
    T = N_EPOCHS * EPOCH
    s1 = ar2(T + lag, g)
    s2 = ar2(T, g)
    X = amp_x * s1[lag:]
    Y = math.sqrt(1 - coupling**2) * s2 + coupling * s1[:T]
    x, y = X + mix * Y, Y + mix * X
    x = x + noise_x * np.array([g() for _ in range(T)])
    y = y + noise_y * np.array([g() for _ in range(T)])
    return x, y


def granger(epochs, p, target, source):
    """ln(residual variance without / with the source), VAR(p) pooled over epochs."""
    d = epochs - epochs.mean(axis=2, keepdims=True)

    def resid_var(chans):
        X = np.vstack([np.hstack([e[chans, p - k - 1 : EPOCH - k - 1].T for k in range(p)]) for e in d])
        z = np.concatenate([e[target, p:] for e in d])
        r = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
        return r @ r / len(z)

    return np.log(resid_var([target]) / resid_var([target, source]))


def band_analytic(x):
    y = mne.filter.filter_data(x, SFREQ, *BAND, verbose=False)
    return scipy.signal.hilbert(y, N=2 ** math.ceil(math.log2(len(y))))[: len(y)]


METHODS = ["coh", "imcoh", "plv", "ppc", "pli", "wpli", "wpli2_debiased"]


def measures(x, y):
    epochs = np.stack([x.reshape(-1, EPOCH), y.reshape(-1, EPOCH)], axis=1)  # (epochs, 2, time)
    con = spectral_connectivity_epochs(epochs, method=METHODS, sfreq=SFREQ, mode="multitaper",
                                       mt_bandwidth=2.0, mt_adaptive=False, fmin=BAND[0],
                                       fmax=BAND[1], faverage=True, verbose=False)
    out = {m: float(c.get_data(output="dense")[1, 0, 0]) for m, c in zip(METHODS, con)}  # pair (y, x)
    out["imcoh"] = abs(out["imcoh"])
    cohy = spectral_connectivity_epochs(epochs, method="cohy", sfreq=SFREQ, mode="multitaper",
                                        mt_bandwidth=2.0, mt_adaptive=False, fmin=BAND[0],
                                        fmax=BAND[1], faverage=False, verbose=False).get_data(output="dense")[1, 0]
    out["lagged"] = float(np.mean(cohy.imag**2 / (1 - cohy.real**2)))  # Pascual-Marqui (not in MNE)
    a = np.array([[band_analytic(x), band_analytic(y)]])
    out["aec"] = float(envelope_correlation(a, orthogonalize=False).get_data(output="dense")[0, 1, 0, 0])
    out["aecOrth"] = float(envelope_correlation(a, orthogonalize="pairwise").get_data(output="dense")[0, 1, 0, 0])
    out["gcXY"] = granger(epochs, ORDER, target=1, source=0)
    out["gcYX"] = granger(epochs, ORDER, target=0, source=1)
    return out


SCENARIOS = {
    "No coupling, no mixing": {},
    "Volume conduction only": dict(mix=MIX),
    "Zero-lag coupling": dict(coupling=COUPLING),
    "Lagged coupling": dict(coupling=COUPLING, lag_ms=LAG_MS),
    "Lagged coupling + volume conduction": dict(coupling=COUPLING, lag_ms=LAG_MS, mix=MIX),
    "Volume conduction, X 3x stronger": dict(mix=MIX, amp_x=3.0),
    "Volume conduction, y 3x noisier": dict(mix=MIX, noise_y=3 * NOISE),
}
results = {name: [measures(*simulate(**kw, seed=1000 * (k + 1))) for k in range(REPS)]
           for name, kw in SCENARIOS.items()}

# Null: 95th percentile (nearest rank) of the first scenario
null = results["No coupling, no mixing"]
names = list(null[0])
thr = {m: np.sort([r[m] for r in null])[math.ceil(0.95 * REPS) - 1] for m in names}
for name, rs in results.items():
    cells = []
    for m in names:
        v = np.array([r[m] for r in rs])
        cells.append(f"{m} {v.mean():.3f} ({np.mean(v > thr[m]):.0%})")
    print(name + ": " + ", ".join(cells))`;
}

export function biasCode(o: { scenario: 'null' | 'coupled' }): string {
  return `import math
import numpy as np

# One complex Fourier coefficient per epoch and channel (the browser's frequency-domain model):
#   s2 = c e^(-i lag) s1 + sqrt(1 - c^2) z,  x = s1,  y = s2
COUPLING, LAG_DEG = ${o.scenario === 'null' ? '0.0, 0.0' : '0.3, 60.0'}
REPS = 200
rng = np.random.default_rng(0)  # NumPy's generator: values agree with the browser's within noise


def measures(x, y):
    S = x * np.conj(y)
    n = len(S)
    cohy = S.mean() / np.sqrt(np.mean(abs(x) ** 2) * np.mean(abs(y) ** 2))
    u = S / abs(S)
    im = S.imag
    out = dict(coh=abs(cohy), imcoh=abs(cohy.imag), plv=abs(u.mean()),
               ppc=(abs(u.sum()) ** 2 - n) / (n * (n - 1)),
               pli=abs(np.mean(np.sign(im))), wpli=abs(im.mean()) / np.mean(abs(im)))
    out["wpli2_debiased"] = (im.sum() ** 2 - (im**2).sum()) / (abs(im).sum() ** 2 - (im**2).sum())
    return out


for n in [5, 10, 20, 40, 80, 160, 320]:
    vals = []
    for _ in range(REPS):
        s1 = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        s2 = COUPLING * np.exp(-1j * np.deg2rad(LAG_DEG)) * s1 + math.sqrt(1 - COUPLING**2) * z
        vals.append(measures(s1, s2))
    print(f"{n:4d} epochs: " + ", ".join(f"{m} {np.mean([v[m] for v in vals]):.3f}" for m in vals[0]))`;
}
