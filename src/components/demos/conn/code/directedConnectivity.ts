/** Python code panels of the directed-connectivity page. */
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import type { DCScenario } from '../dcSim';

const f = (v: number) => {
  const s = String(v);
  return s.includes('.') ? s : `${s}.0`;
};

/** The browser's oscillator networks, VAR simulation and least-squares Granger causality. */
export const DC_HELPERS_PY = `${RNG_PY.trim()}


SFREQ, F0, R, LAG = 200.0, 10.0, 0.9, 2  # every node: a damped 10 Hz oscillator; couplings at 2 samples


def oscillator_network(n, couplings):
    """VAR matrices A[k] (target x source) for n oscillators and couplings (target, source, w, lag)."""
    p = max([2] + [c[3] for c in couplings])
    A = np.zeros((p, n, n))
    A[0] += np.eye(n) * 2 * R * np.cos(2 * np.pi * F0 / SFREQ)
    A[1] += np.eye(n) * -R**2
    for t, s, w, lag in couplings:
        A[lag - 1, t, s] += w
    return A


def simulate_var(A, n_times, g, burn=500):
    """x(t) = sum_k A[k] x(t-k-1) + e(t), unit noise, drawn time-major as in the browser."""
    p, n, _ = A.shape
    x = np.zeros((n, n_times + burn))
    for t in range(n_times + burn):
        x[:, t] = [g() for _ in range(n)]
        for k in range(min(p, t)):
            x[:, t] += A[k] @ x[:, t - k - 1]
    return x[:, burn:]


def residual_var(data, p):
    """Least-squares VAR(p) residual variance of the first row of data (ML: divided by N)."""
    n, T = data.shape
    X = np.hstack([data[:, p - k - 1 : T - k - 1].T for k in range(p)])  # lag 1 channels, lag 2, ...
    y = data[0, p:]
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return resid @ resid / len(y)


def granger(data, p, target, source, others=()):
    """Geweke's time-domain Granger causality source -> target, conditioned on others."""
    data = data - data.mean(axis=1, keepdims=True)
    full = residual_var(data[[target, source, *others]], p)
    reduced = residual_var(data[[target, *others]], p)
    return np.log(reduced / full)


def bic_order(data, maxlags):
    """Model order minimizing BIC (statsmodels; data demeaned, no constant)."""
    data = data - data.mean(axis=1, keepdims=True)
    return max(1, VAR(data.T).select_order(maxlags, trend="n").bic)


def gc_chance(p, n_obs):
    """95% level of N * GC ~ chi2(p) without causality (asymptotic, one source channel)."""
    return scipy.stats.chi2.ppf(0.95, p) / n_obs`;

export interface DcNetworkParams {
  xy: number;
  yz: number;
  xz: number;
  duration: number;
  seed: number;
  pair: [number, number];
}

export function dcNetworkCode(p: DcNetworkParams): string {
  const names = ['X', 'Y', 'Z'];
  return `import numpy as np
import scipy.stats
from statsmodels.tsa.api import VAR

${DC_HELPERS_PY}


# X -> Y -> Z, plus an optional direct X -> Z (the browser's random numbers)
A = oscillator_network(3, [(1, 0, ${f(p.xy)}, LAG), (2, 1, ${f(p.yz)}, LAG), (2, 0, ${f(p.xz)}, LAG)])
g = gaussian(mulberry32(${p.seed}))
data = simulate_var(A, int(round(${p.duration} * SFREQ)), g)

order = bic_order(data, 15)
print(f"BIC order {order}, chance level {gc_chance(order, data.shape[1] - order):.4f}")
names = ["X", "Y", "Z"]
for s in range(3):
    for t in range(3):
        if s != t:
            other = [3 - s - t]
            print(f"{names[s]}->{names[t]}: pairwise {granger(data, order, t, s):.3f}, "
                  f"conditional {granger(data, order, t, s, other):.3f}")

# PDC (column-normalized: outflow) and DTF (row-normalized: inflow) from the fitted model
res = VAR((data - data.mean(axis=1, keepdims=True)).T).fit(order, trend="n")
freqs = np.arange(0, 50.5, 0.5)
src, tgt = ${p.pair[1]}, ${p.pair[0]}  # ${names[p.pair[1]]} -> ${names[p.pair[0]]}
Abar = np.array([np.eye(3) - sum(res.coefs[k] * np.exp(-2j * np.pi * fr * (k + 1) / SFREQ) for k in range(order)) for fr in freqs])
H = np.linalg.inv(Abar)
pdc = np.abs(Abar[:, tgt, src]) / np.sqrt((np.abs(Abar[:, :, src]) ** 2).sum(axis=1))
dtf = np.abs(H[:, tgt, src]) / np.sqrt((np.abs(H[:, tgt, :]) ** 2).sum(axis=1))
k10 = np.flatnonzero(freqs == 10)[0]
print(f"at 10 Hz: PDC {pdc[k10]:.2f}, DTF {dtf[k10]:.2f}")
`;
}

export interface DcPitfallParams {
  scenario: DCScenario;
  mix: number;
  noiseA: number;
  noiseB: number;
  duration: number;
  seed: number;
  filtered: boolean;
  withZ: boolean;
  maxP: number;
}

export function dcPitfallCode(p: DcPitfallParams): string {
  const coup =
    p.scenario === 'true'
      ? 'A = oscillator_network(3, [(1, 0, 0.4, 2)])  # X -> Y'
      : p.scenario === 'common'
        ? 'A = oscillator_network(3, [(0, 2, 0.4, 2), (1, 2, 0.4, 6)])  # Z -> X (10 ms), Z -> Y (30 ms)'
        : 'A = oscillator_network(3, [])  # no coupling';
  return `import numpy as np
import scipy.stats
import mne
from statsmodels.tsa.api import VAR

${DC_HELPERS_PY}


scenario, mix, noise_a, noise_b = "${p.scenario}", ${f(p.mix)}, ${f(p.noiseA)}, ${f(p.noiseB)}
n = int(round(${p.duration} * SFREQ))
g = gaussian(mulberry32(${p.seed}))
${coup}
src = simulate_var(A, n, g)  # X, Y, Z
src = (src - src.mean(axis=1, keepdims=True)) / src.std(axis=1, keepdims=True)
na, nb = np.array([g() for _ in range(n)]), np.array([g() for _ in range(n)])
x, y = src[0], (src[0] if scenario == "single" else src[1])
m = 0.0 if scenario == "single" else mix
a = x + m * y + noise_a * na  # sensor A
b = y + m * x + noise_b * nb  # sensor B
data = np.array([a, b${p.withZ ? ', src[2]' : ''}])${p.withZ ? '  # Z recorded too: condition on it' : ''}
${p.filtered ? 'data = mne.filter.filter_data(data, SFREQ, 8.0, 12.0, verbose=False)  # band-pass: do not do this before GC\n' : ''}
order = bic_order(data, ${p.maxP})
others = ${p.withZ ? '[2]' : '[]'}
rev = data[:, ::-1]  # time-reversed copy
ab, ba = granger(data, order, 1, 0, others), granger(data, order, 0, 1, others)
ab_r, ba_r = granger(rev, order, 1, 0, others), granger(rev, order, 0, 1, others)
print(f"BIC order {order}; chance {gc_chance(order, n - order):.4f}")
print(f"A->B {ab:.3f}, B->A {ba:.3f}, net {ab - ba:+.3f}; time-reversed net {ab_r - ba_r:+.3f}")
print("consistent with time reversal" if np.sign(ab - ba) != np.sign(ab_r - ba_r) else
      "not robust to time reversal: the direction may come from noise or mixing")
`;
}

export function dcBetaCode(p: { m1s1: number; seed: number; duration: number }): string {
  return `import numpy as np
import scipy.stats
from statsmodels.tsa.api import VAR

${DC_HELPERS_PY.replace('SFREQ, F0, R, LAG = 200.0, 10.0, 0.9, 2', 'SFREQ, F0, R, LAG = 200.0, 20.0, 0.9, 2  # beta oscillators here')}


# S1 (0), M1 (1), area 7b (2): S1 -> M1, S1 -> 7b, 7b -> M1, optional feedback M1 -> S1
A = oscillator_network(3, [(1, 0, 0.12, LAG), (2, 0, 0.12, LAG), (1, 2, 0.08, LAG), (0, 1, ${f(p.m1s1)}, LAG)])
g = gaussian(mulberry32(${p.seed}))
data = simulate_var(A, int(round(${p.duration} * SFREQ)), g)
data -= data.mean(axis=1, keepdims=True)
order = bic_order(data, 15)


def spectra(coefs, sigma, f):
    """Transfer function H(f) and spectral matrix S(f) = H sigma H^H of a fitted VAR."""
    n = sigma.shape[0]
    H = np.linalg.inv(np.eye(n) - sum(coefs[k] * np.exp(-2j * np.pi * f * (k + 1) / SFREQ) for k in range(len(coefs))))
    return H, H @ sigma @ H.conj().T


full = VAR(data.T).fit(order, trend="n")
pair = VAR(data[:2].T).fit(order, trend="n")  # S1 and M1 alone: bivariate spectral GC (Geweke)
S2 = pair.sigma_u_mle
for f in (10.0, 20.0, 30.0):
    _, S = spectra(full.coefs, full.sigma_u_mle, f)
    coh = abs(S[0, 1]) / np.sqrt(S[0, 0].real * S[1, 1].real)
    H, Sp = spectra(pair.coefs, S2, f)
    s1_m1 = np.log(Sp[1, 1].real / (Sp[1, 1].real - (S2[0, 0] - S2[0, 1] ** 2 / S2[1, 1]) * abs(H[1, 0]) ** 2))
    m1_s1 = np.log(Sp[0, 0].real / (Sp[0, 0].real - (S2[1, 1] - S2[0, 1] ** 2 / S2[0, 0]) * abs(H[0, 1]) ** 2))
    print(f"{f:4.0f} Hz: coherence {coh:.2f}, GC S1->M1 {s1_m1:.2f}, M1->S1 {m1_s1:.2f}")

names = ["S1", "M1", "7b"]
for s in range(3):
    for t in range(3):
        if s != t:
            print(f"{names[s]}->{names[t]}: conditional GC {granger(data, order, t, s, [3 - s - t]):.3f}")
print(f"BIC order {order}, chance {gc_chance(order, data.shape[1] - order):.4f}")
`;
}
