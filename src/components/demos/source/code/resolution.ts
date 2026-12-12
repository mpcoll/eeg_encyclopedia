/**
 * MNE-Python code for the demos of the pages resolution-analysis and compare-inverse: the
 * template forward model (shared preamble from ./sourceModel), the background noise covariance and
 * the inverse operators as the browser builds them (src/components/demos/source/resShared.ts).
 * Checked with MNE 1.13 (the numbers match the browser to rounding; see the page report).
 */
import type { MontageName } from '../../../../lib/data/sourceModel';
import { fsaverageForwardPy, pyList } from './sourceModel';
import type { LinMethod } from '../resShared';

/** Lines after the forward preamble: average-referenced forward, noise covariance, options. */
export function operatorSetupPy(): string {
  return `
fwd["sol"]["data"] = G  # the average-referenced forward, in µV per nA·m, as in the browser
info = mne.io.RawArray(np.zeros((len(ch_names), 1)), info).set_eeg_reference(projection=True).info
n = len(ch_names)
rank = {"eeg": n - 1}  # the average reference removes one dimension

# Background noise: distributed, uncorrelated cortical sources plus sensor noise, equal power
GG = G @ G.T
noise = 0.5 * n * GG / np.trace(GG) + 0.5 * np.eye(n)
noise_cov = mne.Covariance(noise, ch_names, bads=[], projs=[], nfree=1)
depth = dict(exp=0.8, limit=10.0, allow_fixed_depth=True)  # depth weighting of the fixed forward
lambda2 = 1.0 / 9.0
pos = np.vstack([s["rr"][s["vertno"]] for s in fwd["src"]])  # source positions (m)
`;
}

/** Python expression building the resolution matrix R (5124 × 5124) for one method. */
export function resolutionMatrixPy(method: LinMethod): string {
  if (method === 'LCMV')
    return `# LCMV: data covariance = background + distributed task activity of the same power
data_cov = mne.Covariance(noise + n * GG / np.trace(GG), ch_names, bads=[], projs=[], nfree=1)
filters = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=0.05, noise_cov=noise_cov,
                                   weight_norm="unit-noise-gain", rank=rank)
R = mne.beamformer.make_lcmv_resolution_matrix(filters, fwd, info)`;
  const base = method.replace('0', '');
  const noDepth = method === 'MNE0' || method === 'dSPM0' || method === 'sLORETA0';
  const d = base === 'eLORETA' || noDepth ? 'None' : 'depth';
  return `inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True,
                                             depth=${d}, rank=rank)${base === 'eLORETA' ? '  # eLORETA has its own weights' : ''}
R = mne.minimum_norm.make_inverse_resolution_matrix(fwd, inv, method="${base}", lambda2=lambda2)`;
}

const METRICS_PY = `

def metrics(f, v):
    """Peak error and spatial dispersion (mm) of a PSF or CTF f around source v."""
    f = np.abs(f)
    d2 = ((pos - pos[v]) ** 2).sum(axis=1)
    ple = np.sqrt(d2[f.argmax()])
    sd = np.sqrt((d2 * f**2).sum() / (f**2).sum())
    return 1000 * ple, 1000 * sd
`;

export function psfCtfCode(method: LinMethod, v: number): string {
  return `${fsaverageForwardPy('64')}${operatorSetupPy()}
${resolutionMatrixPy(method)}  # columns = PSFs, rows = CTFs
${METRICS_PY}
v = ${v}  # source index: 0-2561 left hemisphere, 2562-5123 right
psf, ctf = R[:, v], R[v, :]
for name, f in (("PSF", psf), ("CTF", ctf)):
    ple, sd = metrics(f, v)
    rel = abs(f[v]) / np.abs(f).max()
    print(f"{name}: peak error {ple:.0f} mm, spatial dispersion {sd:.0f} mm, at source / at peak {rel:.2f}")
`;
}

export function metricMapsCode(method: LinMethod, kind: 'psf' | 'ctf', montage: MontageName): string {
  return `${fsaverageForwardPy(montage)}${operatorSetupPy()}
${resolutionMatrixPy(method)}

from mne.minimum_norm import resolution_metrics
ple = 10 * resolution_metrics(R, fwd["src"], function="${kind}", metric="peak_err").data[:, 0]  # cm -> mm
sd = 10 * resolution_metrics(R, fwd["src"], function="${kind}", metric="sd_ext").data[:, 0]
amp = np.abs(R).sum(axis=${kind === 'psf' ? 0 : 1})  # overall amplitude of each ${kind.toUpperCase()}

# Keep the 1284 ico-3 sources (one value per ico-3 source, as in the browser)
src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
ico3 = np.concatenate([np.searchsorted(src[0]["vertno"], src3[0]["vertno"]),
                       2562 + np.searchsorted(src[1]["vertno"], src3[1]["vertno"])])
ple, sd, amp = ple[ico3], sd[ico3], amp[ico3] / amp[ico3].max()
for name, x in (("peak localization error (mm)", ple), ("spatial dispersion (mm)", sd), ("overall amplitude", amp)):
    print(f"{name}: median {np.median(x):.2f}, 90th percentile {np.percentile(x, 90):.2f}")
print(f"zero error at {100 * np.mean(ple < 0.5):.0f}% of sources")
`;
}

export function classicHaukCode(v: number, vOcc: number): string {
  return `${fsaverageForwardPy('64')}${operatorSetupPy()}${METRICS_PY}
v, v_occ = ${v}, ${vOcc}  # the chosen source and the occipital reference source
for method in ("MNE", "dSPM", "sLORETA"):  # no depth weighting, as in Hauk et al. (2011)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True,
                                                 depth=None, rank=rank)
    R = mne.minimum_norm.make_inverse_resolution_matrix(fwd, inv, method=method, lambda2=lambda2)
    ple, sd = metrics(R[:, v], v)
    amp = np.abs(R[:, v]).sum() / np.abs(R[:, v_occ]).sum()
    print(f"{method}: peak error {ple:.0f} mm, SD {sd:.0f} mm, amplitude vs occipital {amp:.3f}")
`;
}

export { pyList };
