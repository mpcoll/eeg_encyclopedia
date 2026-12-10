/** Python code panels for the coherence and phase-synchrony pages. */
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import type { ConnMethod } from '../../../../lib/dsp/connectivity';
import { REST } from '../connRest';

/** Python port of connSim.simulatePair (same draws as the browser). */
export const PAIR_SIM_PY = `
def simulate_pair(n_epochs, coupling, lag_deg, snr, mix, seed):
    """One complex Fourier coefficient per epoch for x and y (same draws as the browser)."""
    g = gaussian(mulberry32(seed))
    h = math.sqrt(0.5)
    sigma = 1 / math.sqrt(snr) if math.isfinite(snr) else 0.0
    c = coupling * np.exp(-1j * math.radians(lag_deg))  # y lags x by lag_deg
    r = math.sqrt(max(0.0, 1 - coupling**2))
    x, y = np.zeros(n_epochs, complex), np.zeros(n_epochs, complex)
    for e in range(n_epochs):
        s1, z, n1, n2 = (h * g() + 1j * h * g() for _ in range(4))
        s2 = c * s1 + r * z
        x[e] = s1 + sigma * n1
        y[e] = (1 - mix) * (s2 + sigma * n2) + mix * x[e]
    return x, y
`;

export function coherencyCode(o: { nEpochs: number; coupling: number; lagDeg: number; snrDb: number; mix: number; seed: number }): string {
  return `import numpy as np
${RNG_PY}${PAIR_SIM_PY}
x, y = simulate_pair(n_epochs=${o.nEpochs}, coupling=${o.coupling}, lag_deg=${o.lagDeg}, snr=10 ** (${o.snrDb} / 10), mix=${o.mix}, seed=${o.seed})
Sxy = x * y.conj()  # cross-spectrum of each epoch
cohy = Sxy.mean() / np.sqrt(np.mean(np.abs(x) ** 2) * np.mean(np.abs(y) ** 2))
print(f"coherence {abs(cohy):.2f}")                                    # mne-connectivity "coh"
print(f"imaginary coherency {cohy.imag:.2f}")                          # "imcoh" (Nolte et al., 2004)
print(f"lagged coherence {cohy.imag**2 / (1 - cohy.real**2):.2f}")     # Pascual-Marqui
print(f"phase {np.degrees(np.angle(cohy)):.0f} deg")
`;
}

export function restDataCode(method: ConnMethod): string {
  return `import mne
import numpy as np
from mne.datasets import eegbci
from mne_connectivity import spectral_connectivity_epochs

channels = ["F7", "F3", "F4", "F8", "Cz", "Pz", "O1", "O2"]
methods = ["coh", "imcoh", "plv", "pli", "wpli", "wpli2_debiased"]
results = {"open": [], "closed": []}
for subject in range(1, 21):
    for cond, run in [("open", 1), ("closed", 2)]:  # baseline runs: eyes open, eyes closed
        (fname,) = eegbci.load_data(subject, [run], update_path=True)
        raw = mne.io.read_raw_edf(fname, preload=True, verbose="error")
        eegbci.standardize(raw)
        raw.set_eeg_reference("average", verbose="error")   # over all 64 electrodes
        raw.filter(0.5, None, verbose="error")
        data = raw.get_data(picks=channels)[:, : 60 * 160] * 1e6   # first 60 s, µV
        n_ep = data.shape[1] // ${REST.epochLen}
        epochs = data[:, : n_ep * ${REST.epochLen}].reshape(len(channels), n_ep, ${REST.epochLen}).transpose(1, 0, 2)
        con = spectral_connectivity_epochs(
            epochs, method=methods, sfreq=160.0, mode="multitaper", mt_bandwidth=${REST.bandwidth}.0,
            fmin=4, fmax=30, verbose=False,
        )
        freqs = np.array(con[0].freqs)
        alpha = (freqs >= ${REST.band[0]}) & (freqs < ${REST.band[1]})        # COBIDAS alpha: 8 to < 13 Hz
        # dense (8, 8) matrices, lower triangle filled, averaged over the alpha bins
        results[cond].append({m: c.get_data("dense")[:, :, alpha].mean(-1) for m, c in zip(methods, con)})

tril = np.tril_indices(len(channels), -1)
for cond in ("closed", "open"):
    vals = np.mean([${method === 'imcoh' ? 'np.abs(r["imcoh"])' : `r["${method}"]`}[tril] for r in results[cond]], axis=0)
    print(f"${method}, eyes {cond}: mean over 28 pairs {vals.mean():.3f}")
# The browser's copy of these recordings is stored as 16-bit integers, so values can differ
# from these in the third decimal.
`;
}
