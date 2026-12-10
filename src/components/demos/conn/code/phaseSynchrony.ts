/** Python code panels for the phase-synchrony page. */
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import { PAIR_SIM_PY } from './coherence';
import { BIAS_N, BIAS_REPS, BIAS_SCEN } from '../connSim';

/** The measures, written out as mne-connectivity computes them from per-epoch cross-spectra. */
export const MEASURES_PY = `
def measures(x, y):
    """Phase-synchrony measures from one complex coefficient per epoch (mne-connectivity's formulas)."""
    S = x * y.conj()                       # cross-spectrum of each epoch
    n = len(S)
    u = S / np.abs(S)                      # unit phasors
    im = S.imag
    cohy = S.mean() / np.sqrt(np.mean(np.abs(x) ** 2) * np.mean(np.abs(y) ** 2))
    pli = abs(np.mean(np.sign(im)))
    return {
        "plv": abs(u.mean()),
        "ppc": (abs(u.sum()) ** 2 - n) / (n * (n - 1)),
        "imcoh": cohy.imag,
        "pli": pli,
        "pli2_unbiased": (n * pli**2 - 1) / (n - 1),
        "wpli": abs(im.sum()) / np.abs(im).sum(),
        "wpli2_debiased": (im.sum() ** 2 - (im**2).sum()) / (np.abs(im).sum() ** 2 - (im**2).sum()),
    }
`;

export function lagCode(o: { nEpochs: number; coupling: number; lag: number; snrDb: number; mix: number }): string {
  return `import math
import numpy as np
${RNG_PY}${PAIR_SIM_PY}${MEASURES_PY}
x, y = simulate_pair(n_epochs=${o.nEpochs}, coupling=${o.coupling}, lag_deg=${o.lag}, snr=10 ** (${o.snrDb} / 10), mix=${o.mix}, seed=1)
for name, value in measures(x, y).items():
    print(f"{name:15s} {abs(value) if name == 'imcoh' else value:.2f}")

# With real epochs, mne-connectivity computes the same quantities per frequency:
# from mne_connectivity import spectral_connectivity_epochs
# con = spectral_connectivity_epochs(epochs, method=["plv", "ppc", "pli", "wpli", "wpli2_debiased"],
#                                    mode="multitaper", fmin=8, fmax=13, faverage=True)
`;
}

export function biasCode(scen: keyof typeof BIAS_SCEN): string {
  const p = BIAS_SCEN[scen];
  return `import math
import numpy as np
${RNG_PY}${PAIR_SIM_PY}${MEASURES_PY}
names = ["plv", "ppc", "pli", "pli2_unbiased", "wpli", "wpli2_debiased"]
for n in [${BIAS_N.join(', ')}]:
    runs = [measures(*simulate_pair(n, coupling=${p.coupling}, lag_deg=${p.lagDeg}, snr=math.inf, mix=${p.mix}, seed=100 + k))
            for k in range(${BIAS_REPS})]
    print(f"{n:4d} epochs: " + "  ".join(f"{m} {np.mean([r[m] for r in runs]):.2f}" for m in names))
`;
}
