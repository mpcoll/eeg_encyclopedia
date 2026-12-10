/**
 * Python code panels for the phase-amplitude coupling page. The simulation is a port of
 * simulatePac (src/lib/dsp/pac.ts) with the browser's random number generator, and the analysis
 * uses mne.filter.filter_data and scipy.signal.hilbert, so the printed values match the demos.
 * Checked against tensorpac and pactools in data/scripts/make_pac_fixtures.py.
 */

export const PAC_SIM_PY = `import math

import mne
import numpy as np
import scipy.signal


# ---- the browser's simulation (src/lib/dsp/pac.ts, simulatePac) ----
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
    X = np.fft.fft([randn() for _ in range(n)])
    f = np.minimum(np.arange(n), n - np.arange(n)) * sfreq / n
    X[(f < f1) | (f > f2)] = 0
    y = np.fft.ifft(X).real
    return y / np.sqrt(np.mean(y**2))


def pink_noise(n, randn):
    X = np.fft.fft([randn() for _ in range(n)])
    f = np.minimum(np.arange(n), n - np.arange(n)).astype(float)
    f[0] = 1
    y = np.fft.ifft(X / np.sqrt(f)).real
    y -= y.mean()
    return y / np.sqrt(np.mean(y**2))


def simulate_pac(seed, coupling, shape="mono", sharpness=0.0, n=16384, sfreq=512,
                 f_slow=6, slow_amp=1.0, f_fast=80, fast_half=10, fast_amp=0.15, noise=1.0):
    """A 6 Hz rhythm (wandering within 5-7 Hz), 70-90 Hz activity whose amplitude is
    scaled by 1 + coupling * cos(k * (phase - pi)), and pink noise."""
    randn = gaussian(mulberry32(seed))
    base = band_noise(n, sfreq, f_slow - 1, f_slow + 1, randn)
    fast = band_noise(n, sfreq, f_fast - fast_half, f_fast + fast_half, randn)
    bg = pink_noise(n, randn)
    z = scipy.signal.hilbert(base)
    phase, env = np.angle(z), np.abs(z)
    if sharpness > 0:  # same phase and envelope, sawtooth-like waveform
        k = np.arange(1, 21)[:, None]
        slow = env * np.sum(sharpness ** (k - 1) / k * np.sin(k * (phase + np.pi / 2)), axis=0)
        slow *= np.sqrt(n / np.sum(slow**2)) * slow_amp
    else:
        slow = slow_amp * base
    k = 2 if shape == "bi" else 1
    return slow + fast_amp * (1 + coupling * np.cos(k * (phase - np.pi))) * fast + noise * bg
`;

export const PAC_PIPE_PY = `

# ---- phase and amplitude: zero-phase FIR band-pass + Hilbert ----
def band_analytic(x, sfreq, l_freq, h_freq, trans):
    y = mne.filter.filter_data(x, sfreq, l_freq, h_freq, l_trans_bandwidth=trans,
                               h_trans_bandwidth=trans, verbose="error")
    return scipy.signal.hilbert(y)


def pac_signals(x, sfreq, f_phase, f_amp, amp_width, edge):
    """Phase band f_phase +/- 1 Hz; amplitude band f_amp +/- amp_width / 2."""
    sl = slice(edge, len(x) - edge)  # drop filter edges
    phase = np.angle(band_analytic(x, sfreq, f_phase - 1, f_phase + 1, 1.0))
    t = max(2.0, amp_width / 4)
    amp = np.abs(band_analytic(x, sfreq, f_amp - amp_width / 2, f_amp + amp_width / 2, t))
    # phase of the amplitude envelope in the phase band (for the PLV)
    amp_phase = np.angle(band_analytic(amp, sfreq, f_phase - 1, f_phase + 1, 1.0))
    return phase[sl], amp[sl], amp_phase[sl]


# ---- six estimators (tensorpac and pactools give the same values) ----
def pac_estimators(phase, amp, amp_phase, n_bins=18):
    e = np.exp(1j * phase)
    bins = np.minimum(((phase + np.pi) / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
    p = np.bincount(bins, amp, n_bins) / np.bincount(bins, minlength=n_bins)
    p /= p.sum()  # mean amplitude per phase bin, as a distribution
    X = np.c_[np.ones_like(phase), e.real, e.imag]
    resid = amp - X @ np.linalg.lstsq(X, amp, rcond=None)[0]
    return {
        "mvl": np.abs(np.mean(amp * e)),  # Canolty et al. 2006
        "mvl_norm": np.abs(np.sum(amp * e)) / np.sqrt(len(amp) * np.sum(amp**2)),  # Ozkurt & Schnitzler 2011
        "dpac": np.abs(np.mean(amp * (e - e.mean()))),  # van Driel et al. 2015
        "mi": np.sum(p * np.log(p * n_bins)) / np.log(n_bins),  # Tort et al. 2010
        "plv": np.abs(np.mean(np.exp(1j * (phase - amp_phase)))),  # Penny et al. 2008
        "glm": 1 - np.var(resid) / np.var(amp),  # R^2 of amp ~ 1 + cos + sin, Penny et al. 2008
    }


def surrogate_test(phase, amp, amp_phase, shifts):
    """Circularly shift the amplitude (and its phase) relative to the phase."""
    obs = pac_estimators(phase, amp, amp_phase)
    surr = [pac_estimators(phase, np.roll(amp, -s), np.roll(amp_phase, -s)) for s in shifts]
    out = {}
    for k, v in obs.items():
        s = np.array([d[k] for d in surr])
        out[k] = (v, (v - s.mean()) / s.std(ddof=1), (np.sum(s >= v) + 1) / (len(s) + 1))
    return out


def browser_shifts(n, n_surr, min_shift, seed):
    """The shifts drawn in the browser (any random shifts of at least min_shift will do)."""
    r = mulberry32(seed)
    return [min_shift + int(r() * (n - 2 * min_shift)) for _ in range(n_surr)]
`;

const pyNum = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

export function pacExplorerCode(o: { seed: number; coupling: number; shape: 'mono' | 'bi'; width: number | null }): string {
  const w = o.width === null ? '2 * (f_phase + 1)' : `${pyNum(o.width)}`;
  const wNote = o.width === null ? '  # amplitude band +/- (f_phase + 1) Hz: contains the side bands' : '';
  return `${PAC_SIM_PY}${PAC_PIPE_PY}

sfreq, edge = 512, 512  # 32 s of data; 1 s dropped at each end
x = simulate_pac(seed=${o.seed}, coupling=${pyNum(o.coupling)}${o.shape === 'bi' ? ', shape="bi"' : ''})

# Estimators at 6 Hz phase, 80 Hz amplitude, with 200 circular-shift surrogates
f_phase = 6
phase, amp, amp_phase = pac_signals(x, sfreq, f_phase, 80, ${w}, edge)${wNote}
shifts = browser_shifts(len(amp), 200, sfreq, seed=7)
for name, (value, z, p) in surrogate_test(phase, amp, amp_phase, shifts).items():
    print(f"{name:9s} {value:.4g}  z = {z:5.1f}  p = {p:.3f}")

# Comodulogram of the modulation index
f_phases, f_amps = np.arange(2, 15), np.arange(30, 151, 10)
comod = np.zeros((len(f_amps), len(f_phases)))
for j, f_phase in enumerate(f_phases):
    w = ${w}
    for i, f_amp in enumerate(f_amps):
        if f_amp - w / 2 < max(f_phase + 2, 2, w / 4):
            comod[i, j] = np.nan  # band overlaps the phase band, or reaches 0 Hz
            continue
        ph, am, _ = pac_signals(x, sfreq, f_phase, f_amp, w, edge)
        comod[i, j] = pac_estimators(ph, am, am)["mi"]
# tensorpac.Pac(idpac=(2, 0, 0)) or pactools.Comodulogram(method="tort") compute such maps
# on real data in a few lines; check their default filters and band widths.
`;
}

export function pacSpuriousCode(o: { seed: number; sharpness: number }): string {
  return `${PAC_SIM_PY}${PAC_PIPE_PY}

sfreq, edge = 512, 512
# No coupling at all: only the shape of the 6 Hz rhythm changes
x = simulate_pac(seed=${o.seed}, coupling=0.0, sharpness=${pyNum(o.sharpness)})

shifts = browser_shifts(len(x) - 2 * edge, 200, sfreq, seed=7)
for f_amp in (30, 80):
    phase, amp, amp_phase = pac_signals(x, sfreq, 6, f_amp, 14.0, edge)
    res = surrogate_test(phase, amp, amp_phase, shifts)
    print(f"6 Hz phase, {f_amp} Hz amplitude: MI z = {res['mi'][1]:.1f}, MVL z = {res['mvl'][1]:.1f}")

# Comodulogram (amplitude band +/- (f_phase + 1) Hz)
f_phases, f_amps = np.arange(2, 15), np.arange(20, 151, 10)
comod = np.zeros((len(f_amps), len(f_phases)))
for j, f_phase in enumerate(f_phases):
    w = 2 * (f_phase + 1)
    for i, f_amp in enumerate(f_amps):
        if f_amp - w / 2 < max(f_phase + 2, 2, w / 4):
            comod[i, j] = np.nan  # band overlaps the phase band, or reaches 0 Hz
            continue
        ph, am, _ = pac_signals(x, sfreq, f_phase, f_amp, w, edge)
        comod[i, j] = pac_estimators(ph, am, am)["mi"]

# The spectrum shows why: a sharp waveform has harmonics at 12, 18, 24 ... Hz
freqs, psd = scipy.signal.welch(x, sfreq, nperseg=2048)
`;
}
