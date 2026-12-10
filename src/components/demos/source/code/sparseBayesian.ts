/**
 * MNE-Python code for the demo of the Sparse and Bayesian methods page (source/sparse-bayesian).
 * Same template model, noise covariance, sources and time courses as the browser; the noise is drawn
 * with NumPy. Checked with MNE 1.13.
 */
import { fsaverageForwardPy } from './sourceModel';

export function sparseCode(scenario: 'two' | 'patch', method: 'mxne' | 'gamma' | 'dspm', snr: number, alpha: number, gAlpha: number, sources: number[], centres: number[]): string {
  const truth =
    scenario === 'two'
      ? `# Two focal sources (ico-3 indices): an 8-Hz burst and a bump at 80 ms
src_idx = [${sources.join(', ')}]
S = np.array([a, b])`
      : `# One extended patch: every ico-3 source within 2.5 cm (along the cortex) of the centre, sharing
# three times the bump of one focal source
src_idx = [${sources.join(', ')}]
S = np.tile(b * 3 / len(src_idx), (len(src_idx), 1))`;
  const inv = {
    mxne: `stc = mne.inverse_sparse.mixed_norm(evoked, fwd, noise_cov, alpha=${alpha}, loose=0.0, depth=0.8, rank=rank)
print(f"MxNE (alpha = ${alpha}% of alpha_max): {len(stc.data)} active sources")`,
    gamma: `stc = mne.inverse_sparse.gamma_map(evoked, fwd, noise_cov, alpha=${gAlpha}, loose=0.0, depth=0.8, maxit=600,
                                   tol=1e-6, rank=rank)
keep = np.abs(stc.data).max(axis=1) > 1e-3 * np.abs(stc.data).max()
print(f"Gamma-MAP (alpha = ${gAlpha}): {keep.sum()} active sources")`,
    dspm: `inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True, rank=rank,
                                             depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2=1 / 9, method="dSPM")
print(f"dSPM: values at all {len(stc.data)} sources")`,
  }[method];
  return `${fsaverageForwardPy('64', { spacing: 'ico3' })}
n, T, sfreq = len(ch_names), 30, 200.0
fwd["sol"]["data"] = G  # µV per nA·m, average-referenced
info = mne.io.RawArray(np.zeros((n, 1)), info).set_eeg_reference(projection=True).info
rank = dict(eeg=n - 1)
P = np.eye(n) - 1.0 / n
pos = np.concatenate([s["rr"][s["vertno"]] for s in fwd["src"]])  # source positions (m)

# Noise: 200 evenly spaced cortical sources of 3 nA·m plus 1 µV white sensor noise (known covariance)
bg = (np.arange(200) * G.shape[1]) // 200
N = P @ ((3.0 * G[:, bg]) @ (3.0 * G[:, bg]).T + np.eye(n)) @ P
noise_cov = mne.Covariance(N, ch_names, bads=[], projs=info["projs"], nfree=1)

t = np.arange(T) / sfreq
a = 30 * np.sin(2 * np.pi * 8 * t) * np.sin(np.pi * (np.arange(T) + 0.5) / T)
b = 25 * np.exp(-(((t - 0.08) / 0.025) ** 2))
${truth}
signal = G[:, src_idx] @ S
snr = ${snr}  # RMS of the signal over the expected RMS of the noise
signal *= snr * np.sqrt(np.trace(N) / n) / np.sqrt(np.mean(signal**2))
rng = np.random.default_rng(7)
noise = np.linalg.cholesky(N + 1e-10 * np.trace(N) / n * np.eye(n)) @ rng.standard_normal((n, T))
evoked = mne.EvokedArray(signal + noise, info, tmin=0.0, nave=1)

${inv}
idx = np.searchsorted(vertices[:642], stc.vertices[0]).tolist() + \\
      (642 + np.searchsorted(vertices[642:], stc.vertices[1])).tolist()  # ico-3 indices of stc rows
rms = np.sqrt(np.mean(stc.data**2, axis=1))
for s in [${centres.join(', ')}]:  # ${centres.length === 2 ? 'the two sources' : 'the patch centre'}
    d = np.linalg.norm(pos[idx] - pos[s], axis=1)
    pick = d.argmin() if "${method}" != "dspm" else rms.argmax()
    print(f"source {s}: {'nearest estimate' if '${method}' != 'dspm' else 'peak'} {100 * d[pick]:.1f} cm away")
`;
}
