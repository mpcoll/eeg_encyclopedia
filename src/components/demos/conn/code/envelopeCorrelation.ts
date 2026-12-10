/** Python code panels of the amplitude-envelope-correlation page. */
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import type { AECoupling } from '../aeSim';

/** The browser's band-limited noise (FFT mask) and analytic signal, in NumPy/MNE. */
export const AE_HELPERS_PY = `${RNG_PY.trim()}


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def band_noise(n, sfreq, f1, f2, g):
    """Gaussian noise band-limited to [f1, f2] Hz by an FFT mask, unit variance (as the browser)."""
    nfft = next_pow2(n)
    spec = np.fft.fft([g() for _ in range(nfft)])
    f = np.minimum(np.arange(nfft), nfft - np.arange(nfft)) * sfreq / nfft
    spec[(f < f1) | (f > f2)] = 0
    out = np.fft.ifft(spec).real[:n]
    return out / np.sqrt(np.mean(out**2))


def unit_sd(x):
    return (x - x.mean()) / x.std()


def band_analytic(x, sfreq, l_freq, h_freq):
    """MNE's default FIR band-pass, then the analytic signal (FFT zero-padded to a power of 2)."""
    y = mne.filter.filter_data(x, sfreq, l_freq, h_freq, verbose=False)
    return scipy.signal.hilbert(y, N=next_pow2(len(y)))[: len(y)]


def aec(a, b, orthogonalize=False):
    """Envelope correlation of two analytic signals with mne-connectivity."""
    conn = envelope_correlation(np.array([[a, b]]), orthogonalize=orthogonalize)
    return conn.get_data(output="dense")[0, 0, 1, 0]`;

export interface AeLeakageParams {
  coupling: AECoupling;
  rho: number;
  mix: number;
  duration: number;
  seed: number;
}

export function aeLeakageCode(p: AeLeakageParams): string {
  return `import numpy as np
import scipy.signal
import mne
from mne_connectivity import envelope_correlation  # pip install mne-connectivity

${AE_HELPERS_PY}


sfreq, duration, seed = 100.0, ${p.duration}, ${p.seed}
coupling, rho, mix, noise_sd = "${p.coupling}", ${p.rho}, ${p.mix}, 0.3
n = int(round(duration * sfreq))
g = gaussian(mulberry32(seed))
c1, c2 = band_noise(n, sfreq, 7, 13, g), band_noise(n, sfreq, 7, 13, g)  # alpha carriers
u1, u2 = band_noise(n, sfreq, 0.02, 0.4, g), band_noise(n, sfreq, 0.02, 0.4, g)  # slow log-amplitudes
na, nb = band_noise(n, sfreq, 1, 45, g), band_noise(n, sfreq, 1, 45, g)  # sensor noise
s1 = np.exp(u1 / 2) * c1
q = np.sqrt(max(0.0, 1 - rho**2))
if coupling == "envelope":  # shared amplitude fluctuations, independent phases
    s2 = np.exp((rho * u1 + q * u2) / 2) * c2
elif coupling == "none":
    s2 = np.exp(u2 / 2) * c2
else:  # a zero-lag or 25-ms-lagged copy of source 1
    lag = int(round(0.025 * sfreq)) if coupling == "lagged" else 0
    s1u, own = unit_sd(s1), unit_sd(np.exp(u2 / 2) * c2)
    s2 = rho * np.concatenate([np.zeros(lag), s1u[: n - lag]]) + q * own
s1, s2 = unit_sd(s1), unit_sd(s2)

# Volume conduction: each sensor picks up a fraction of the other source
A1, A2, Na, Nb = (band_analytic(x, sfreq, 8, 13) for x in (s1, s2, na, nb))
a = A1 + mix * A2 + noise_sd * Na
b = A2 + mix * A1 + noise_sd * Nb

print(f"sources:  plain {aec(A1, A2):.2f}, orthogonalized {aec(A1, A2, 'pairwise'):.2f}")
print(f"sensors:  plain {aec(a, b):.2f}, orthogonalized {aec(a, b, 'pairwise'):.2f}")
coh = np.sum(a * b.conj()) / np.sqrt(np.sum(abs(a) ** 2) * np.sum(abs(b) ** 2))
print(f"|coherency| {abs(coh):.2f}, |imaginary| {abs(coh.imag):.2f}")

# Chance level: circularly shift sensor B by k * n / 40 samples (k = 1..39)
null = np.array([[abs(aec(a, np.roll(b, -round(k * n / 40)), o)) for o in (False, "pairwise")] for k in range(1, 40)])
print("chance (95%): plain {:.2f}, orthogonalized {:.2f}".format(*np.sort(null, axis=0)[int(np.ceil(0.95 * 39)) - 1]))
`;
}

export interface AeRestParams {
  cond: 'open' | 'closed';
  band: string;
  lFreq: number;
  hFreq: number;
}

export function aeRestCode(p: AeRestParams): string {
  return `import numpy as np
import scipy.signal
import mne
from mne.datasets import eegbci
from mne_connectivity import envelope_correlation  # pip install mne-connectivity

# Resting-state EEG from the PhysioNet EEG Motor Movement/Imagery Dataset
# (https://physionet.org/content/eegmmidb/1.0.0/): run 1 = eyes open, run 2 = eyes closed.
# As in the demo: first 60 s, average reference over the 64 electrodes, 0.5 Hz high-pass.
CHANNELS = ["F7", "F3", "F4", "F8", "Cz", "Pz", "O1", "O2"]
run, (l_freq, h_freq) = ${p.cond === 'open' ? 1 : 2}, (${p.lFreq}, ${p.hFreq})  # eyes ${p.cond}, ${p.band}


def load_rest(subject, run):
    (fname,) = eegbci.load_data(subject, [run], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
    eegbci.standardize(raw)  # "O1.." -> "O1"
    raw.set_eeg_reference("average", verbose="error")
    raw.filter(0.5, None, verbose="error")
    return raw.crop(0, 60, include_tmax=False)  # 9600 samples at 160 Hz


def aec(analytic, orth):
    conn = envelope_correlation(analytic[np.newaxis], orthogonalize=orth)
    return conn.get_data(output="dense")[0, :, :, 0]  # channels x channels


signals = []
for subject in range(1, 21):
    raw = load_rest(subject, run)
    x = mne.filter.filter_data(raw.get_data(picks=CHANNELS), raw.info["sfreq"], l_freq, h_freq, verbose=False)
    signals.append(scipy.signal.hilbert(x, N=16384)[:, : x.shape[1]])  # zero-padded FFT, as the browser

n = len(CHANNELS)
off = ~np.eye(n, dtype=bool)
mats, chance = {}, {}
for orth in (False, "pairwise"):
    mats[orth] = np.mean([aec(a, orth) for a in signals], axis=0)
    # Chance: electrode i of one participant with electrode j != i of the next participant
    chance[orth] = np.mean([aec(np.vstack([a, signals[(s + 1) % 20]]), orth)[:n, n:][off] for s, a in enumerate(signals)])

pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
xyz = np.array([pos[ch] for ch in CHANNELS]) * 100  # cm
dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
iu = np.triu_indices(n, 1)
for orth, label in [(False, "plain"), ("pairwise", "orthogonalized")]:
    m = mats[orth]
    near, far = m[iu][dist[iu] < 8].mean(), m[iu][dist[iu] > 15].mean()
    print(f"{label:15s} neighbours (< 8 cm) {near:.2f}, far apart (> 15 cm) {far:.2f}, "
          f"O1-O2 {m[6, 7]:.2f}, chance {chance[orth]:.2f}")
`;
}

export interface AeBrunsParams {
  yBand: 'same' | 'other';
  rho: number;
  seed: number;
}

export function aeBrunsCode(p: AeBrunsParams): string {
  const yb = p.yBand === 'same' ? '(35, 45)' : '(15, 25)';
  return `import numpy as np
import scipy.signal
import mne
from scipy.special import gammaln
from mne_connectivity import envelope_correlation, spectral_connectivity_epochs

${AE_HELPERS_PY}


sfreq, duration, seed, rho = 250.0, 60, ${p.seed}, ${p.rho}
x_band, y_band = (35, 45), ${yb}
n = int(round(duration * sfreq))
g = gaussian(mulberry32(seed))
cx, cy = band_noise(n, sfreq, *x_band, g), band_noise(n, sfreq, *y_band, g)  # independent carriers
u, ux, uy = (band_noise(n, sfreq, 0.05, 1, g) for _ in range(3))  # slow log-amplitudes
nx, ny = band_noise(n, sfreq, 1, 100, g), band_noise(n, sfreq, 1, 100, g)  # independent broadband noise
x = unit_sd(np.exp(0.6 * (np.sqrt(rho) * u + np.sqrt(1 - rho) * ux)) * cx) + 0.3 * nx
y = unit_sd(np.exp(0.6 * (np.sqrt(rho) * u + np.sqrt(1 - rho) * uy)) * cy) + 0.3 * ny

# Envelope correlation, each signal in its own band
X, Y = band_analytic(x, sfreq, *x_band), band_analytic(y, sfreq, *y_band)
null = [aec(X, np.roll(Y, -round(k * n / 40))) for k in range(1, 40)]
print(f"AEC {aec(X, Y):.2f} (chance {np.sort(np.abs(null))[int(np.ceil(0.95 * 39)) - 1]:.2f})")

# Coherence spectrum: 2-s epochs, multitaper with 4 Hz bandwidth
epochs = np.stack([x, y]).reshape(2, -1, int(2 * sfreq)).transpose(1, 0, 2)
con = spectral_connectivity_epochs(epochs, method="coh", mode="multitaper", sfreq=sfreq, fmin=2.5, fmax=100,
                                   mt_bandwidth=4, mt_adaptive=False, indices=([0], [1]), verbose=False)
coh, freqs = con.get_data()[0], np.array(con.freqs)
k = epochs.shape[0] * 7  # epochs x DPSS tapers: |coherency|^2 ~ Beta(1, k - 1) without coupling
expected = np.exp(gammaln(k) - gammaln(k + 0.5)) * np.sqrt(np.pi) / 2  # mean |coherency| without coupling
for band in dict.fromkeys([x_band, y_band]):
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    print(f"mean coherence in {band} Hz {coh[in_band].mean():.2f} (expected without coupling {expected:.2f})")
print(f"95% chance at each frequency {np.sqrt(1 - 0.05 ** (1 / (k - 1))):.2f}")
`;
}
