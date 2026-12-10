/** Python code panels for the connectivity-intro page. */
import { fsaverageForwardPy } from '../../source/code/sourceModel';
import { RNG_PY } from '../../source/code/sourceAnalysisPy';
import { VC } from '../connSim';

/** Python port of connSim.ts (simulateScalp, pickBackground) and the connectivity formulas. */
export const CONN_SIM_PY = `
def pick_background(n_src, count, seed, exclude):
    """Random distinct vertices, drawn as in the browser."""
    rand, out, used = mulberry32(seed), [], set(exclude)
    while len(out) < count:
        v = int(rand() * n_src)
        if v not in used:
            used.add(v)
            out.append(v)
    return out


def simulate_scalp(G, a, amp_a, background, amp_bg, noise, n_epochs, seed, b=None, amp_b=None, coupling=0.0, lag_deg=0.0):
    """Complex scalp coefficients (n_epochs, n_channels) at one frequency, same draws as the browser."""
    g = gaussian(mulberry32(seed))
    h = math.sqrt(0.5)
    phi = math.radians(lag_deg)
    r = math.sqrt(max(0.0, 1 - coupling**2))
    X = np.zeros((n_epochs, G.shape[0]), complex)
    for e in range(n_epochs):
        sa = h * g() + 1j * h * g()
        z = h * g() + 1j * h * g()
        X[e] += amp_a * sa * G[:, a]
        if b is not None:  # B lags A by lag_deg: s_B = c e^{-i phi} s_A + sqrt(1 - c^2) z
            X[e] += amp_b * (coupling * np.exp(-1j * phi) * sa + r * z) * G[:, b]
        for v in background:
            X[e] += amp_bg * (h * g() + 1j * h * g()) * G[:, v]
        n = np.array([h * g() + 1j * h * g() for _ in range(G.shape[0])])
        X[e] += noise * (n - n.mean())  # average-referenced sensor noise
    return X


def seed_connectivity(X, seed):
    """Coherence, imaginary coherency and debiased wPLI^2 (mne-connectivity's formulas) seed -> all."""
    S = X[:, [seed]] * X.conj()  # per-epoch cross-spectra, (n_epochs, n_channels)
    Sxx = np.abs(X[:, seed]) ** 2
    Syy = np.abs(X) ** 2
    cohy = S.mean(0) / np.sqrt(Sxx.mean() * Syy.mean(0))
    im = S.imag
    sum_im, sum_abs, sum_sq = im.sum(0), np.abs(im).sum(0), (im**2).sum(0)
    wpli2 = (sum_im**2 - sum_sq) / (sum_abs**2 - sum_sq)
    return np.abs(cohy), cohy.imag, wpli2
`;

export function volumeConductionCode(o: { scenario: 'one' | 'two'; seedName: string; nEpochs: number; lag: number }): string {
  const two = o.scenario === 'two';
  return `${fsaverageForwardPy('64')}${RNG_PY}${CONN_SIM_PY}
a, b = ${VC.a}, ${VC.b}  # left and right precentral gyrus (vertex indices into the lh+rh source space)
background = pick_background(G.shape[1], ${VC.nBackground}, seed=${VC.bgSeed}, exclude=[a, b])
X = simulate_scalp(
    G, a, amp_a=${VC.ampA}, background=background, amp_bg=${VC.ampBg}, noise=${VC.noise},
    n_epochs=${o.nEpochs}, seed=${VC.seed},${two ? `\n    b=b, amp_b=${VC.ampB}, coupling=${VC.coupling}, lag_deg=${o.lag},` : ''}
)
seed = ch_names.index("${o.seedName}")
coh, imcoh, wpli2 = seed_connectivity(X, seed)
for name in ${JSON.stringify(['C4', 'T8', 'Pz'].filter((n) => n !== o.seedName))}:
    j = ch_names.index(name)
    print(f"${o.seedName}-{name}: coherence {coh[j]:.2f}, |imag. coherency| {abs(imcoh[j]):.2f}, wPLI2 {wpli2[j]:.2f}")

# With real epochs, mne-connectivity computes the same measures from the data:
# from mne_connectivity import spectral_connectivity_epochs
# con = spectral_connectivity_epochs(epochs, method=["coh", "imcoh", "wpli2_debiased"],
#                                    mode="multitaper", fmin=8, fmax=13, faverage=True)
`;
}
