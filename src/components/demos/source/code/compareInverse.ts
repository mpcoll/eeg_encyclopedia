/**
 * MNE-Python code for the compare-inverse demos (arena and ERP CORE N170). The arena snippet
 * rebuilds the scenario, runs the six methods and scores them as the browser does
 * (src/lib/dsp/inverseCompare.ts). With 'Unlimited data' the numbers match the browser; with one
 * recording the noise is drawn with NumPy, so the numbers differ a little from the browser's.
 */
import { fsaverageForwardPy, pyList } from './sourceModel';
import { operatorSetupPy } from './resolution';
import { erpcoreLoader } from '../../erp/code/erpcore';
import { ARENA_MXNE_ALPHA, ARENA_MXNE_DECIM, ARENA_NTIMES, ARENA_SFREQ, SCENARIO_LABEL, type ArenaData, type ScenarioId } from '../../../../lib/dsp/inverseCompare';

const SCORE_PY = `

# Scores, as in the browser: peak error, sources found, area >= half maximum
tris = np.vstack([np.searchsorted(fwd["src"][h]["vertno"], fwd["src"][h]["use_tris"]) + 2562 * h for h in (0, 1)])
area = np.zeros(len(pos))
for t in tris:
    a = 0.5 * np.linalg.norm(np.cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]]))
    area[t] += a / 3
neighbours = [set() for _ in pos]
for t in tris:
    for i in t:
        neighbours[i].update(t)


def score(m):
    m = m / m.max()
    dist = lambda vs: np.min(np.linalg.norm(pos[:, None, :] - pos[vs][None], axis=2), axis=1)
    near_all = dist(sum(sources, []))
    local_max = np.array([all(m[k] <= m[i] for k in neighbours[i]) for i in range(len(m))])
    strong = (m >= 0.5) & (m >= 2 * np.median(m)) & local_max
    found = [bool(np.any(strong & (dist(vs) <= 0.02))) for vs in sources]
    half = m >= 0.5
    return (1000 * near_all[m.argmax()], sum(found), 1e4 * area[half].sum(),
            100 * area[half & (near_all <= 0.02)].sum() / area[half].sum())
`;

export function arenaCode(p: { scenario: ScenarioId; snr: number; data: ArenaData; vertices: number[][]; rho: number }): string {
  const src = p.vertices.length ? `[${p.vertices.map((vs) => `[${vs.join(', ')}]`).join(', ')}]` : '[]';
  const k = p.vertices.length;
  return `${fsaverageForwardPy('64')}${operatorSetupPy()}
# Scenario: ${SCENARIO_LABEL[p.scenario]}
sources = ${src}  # source indices: 0-2561 left, 2562-5123 right
T, sfreq = ${ARENA_NTIMES}, ${ARENA_SFREQ}.0
t = np.arange(T)
env = np.sin(np.pi * t / (T - 1)) ** 2
a = env * np.sin(2 * np.pi * 7 * t / sfreq)  # 7 Hz burst
courses = [a]
${
  k > 1
    ? `b = env * np.sin(2 * np.pi * 11 * t / sfreq + 0.4)  # 11 Hz burst
b = b - (a @ b) / (a @ a) * a                       # orthogonal to a ...
b *= np.sqrt((a @ a) / (b @ b))                     # ... same energy
rho = ${p.rho}
courses.append(rho * a + np.sqrt(1 - rho**2) * b)   # correlation rho with a`
    : ''
}
topo = [10 * G[:, vs].sum(axis=1) / len(vs) for vs in sources]  # 10 nA·m per source
signal = sum(np.outer(g, c) for g, c in zip(topo, courses))
snr = ${p.snr}
P = np.eye(n) - 1.0 / n
noise_p = P @ noise @ P
${
  p.data === 'exact'
    ? `# Unlimited data: the exact second moment of signal + noise
S_sig = signal @ signal.T / T
S = S_sig + np.trace(S_sig) / np.trace(noise_p) / snr**2 * noise_p
w, V = np.linalg.eigh(S)
X = V * np.sqrt(np.clip(w, 0, None) * n)  # n virtual samples with X X^T / n = S
X_mxne = X`
    : `# One recording: coloured noise (NumPy's random numbers, so results differ slightly from the browser)
rng = np.random.default_rng(1)
z = np.linalg.cholesky(noise + 1e-10 * np.trace(noise) / n * np.eye(n)) @ rng.standard_normal((n, T))
z = P @ z
z *= np.sqrt((signal**2).sum() / (z**2).sum()) / snr
X = signal + z
S = X @ X.T / T
X_mxne = X[:, ::${ARENA_MXNE_DECIM}]  # every ${ARENA_MXNE_DECIM}th sample`
}
evoked = mne.EvokedArray(X, info, tmin=0.0, nave=1)
maps = {}
for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True,
                                                 depth=None if method == "eLORETA" else depth, rank=rank)
    stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method)
    maps[method] = np.sqrt((stc.data**2).mean(axis=1))  # RMS over time
data_cov = mne.Covariance(S, ch_names, bads=[], projs=info["projs"], nfree=T)
filters = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=0.05, noise_cov=noise_cov,
                                   weight_norm="unit-noise-gain", rank=rank)
maps["LCMV"] = np.sqrt(mne.beamformer.apply_lcmv_cov(data_cov, filters).data[:, 0])  # RMS = sqrt(power)
stc_mx = mne.inverse_sparse.mixed_norm(mne.EvokedArray(X_mxne, info, tmin=0.0, nave=1), fwd, noise_cov,
                                       alpha=${ARENA_MXNE_ALPHA}, loose=0.0, depth=0.8, rank=rank)
m = np.zeros(len(pos))
vertno = [s["vertno"] for s in fwd["src"]]  # stc vertices are surface vertex numbers: map them to source indices
idx = np.r_[np.searchsorted(vertno[0], stc_mx.vertices[0]), len(vertno[0]) + np.searchsorted(vertno[1], stc_mx.vertices[1])]
m[idx] = np.sqrt((stc_mx.data**2).mean(axis=1))
maps["MxNE"] = m
${SCORE_PY}
for name, mp in maps.items():
    err, nfound, a, near = score(mp)
    print(f"{name:8s} peak error {err:3.0f} mm, found {nfound} of {len(sources)}, area {a:6.1f} cm², {near:3.0f}% near the truth")
`;
}

export function realN170Code(): string {
  const subjects = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40];
  const chans = ['Fp1', 'F3', 'F7', 'FC3', 'C3', 'C5', 'P3', 'P7', 'PO7', 'PO3', 'O1', 'Oz', 'Pz', 'CPz', 'Fp2', 'Fz', 'F4', 'F8', 'FC4', 'FCz', 'Cz', 'C4', 'C6', 'P4', 'P8', 'PO8', 'PO4', 'O2'];
  const fwdPy = fsaverageForwardPy('64').replace(/ch_names = \[[\s\S]*?\n\]/, `ch_names = ${pyList(chans)}  # the 28 scalp channels of the excerpt`);
  return `${erpcoreLoader('N170', subjects)}

# Per-participant faces - cars difference waves (ERPLAB bins 1 = faces, 2 = cars)
SUBJECTS = ${JSON.stringify(subjects).replace(/,/g, ', ')}  # the 37 included participants
diffs = []
for s in SUBJECTS:
    faces = erpcore_average("N170", s, 1)
    cars = erpcore_average("N170", s, 2)
    diffs.append(mne.combine_evoked([faces, cars], weights=[1, -1]))
ch = ${pyList(chans)}
D = np.array([d.copy().pick(ch).resample(256).data * 1e6 for d in diffs])  # µV, participants x channels x times
times = diffs[0].copy().resample(256).times
${fwdPy.replace(/^import mne\nimport numpy as np\n/, '')}${operatorSetupPy()}
n_sub = len(D)
base = (times >= -0.2) & (times <= 0.0)
post = (times >= 0.0) & (times <= 0.5)
win = (times >= 0.110) & (times <= 0.150)
moment = lambda sel: np.einsum("sct,sdt->cd", D[:, :, sel], D[:, :, sel]) / (sel.sum() * n_sub) / n_sub
noise_cov = mne.Covariance(moment(base), ch_names, bads=[], projs=[], nfree=1)  # noise of the grand average
data_cov = mne.Covariance(moment(post), ch_names, bads=[], projs=[], nfree=1)
ga = D.mean(axis=0)
x = ga[:, win].mean(axis=1)
evoked = mne.EvokedArray(x[:, None], info, tmin=0.0, nave=1)
est = {}
for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True,
                                                 depth=None if method == "eLORETA" else depth, rank=rank)
    est[method] = np.abs(mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method).data[:, 0])
filters = mne.beamformer.make_lcmv(info, fwd, data_cov, reg=0.05, noise_cov=noise_cov,
                                   weight_norm="unit-noise-gain", rank=rank)
est["LCMV"] = np.abs(mne.beamformer.apply_lcmv(evoked, filters).data[:, 0])
stc_mx = mne.inverse_sparse.mixed_norm(mne.EvokedArray(ga[:, win], info, tmin=0.0, nave=1), fwd, noise_cov,
                                       alpha=${ARENA_MXNE_ALPHA}, loose=0.0, depth=0.8, rank=rank)
labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
vert = [s["vertno"] for s in fwd["src"]]


def region(i):
    hemi, v = (0, vert[0][i]) if i < len(vert[0]) else (1, vert[1][i - len(vert[0])])
    for lab in labels:
        if lab.hemi == ("lh", "rh")[hemi] and v in lab.vertices:
            return lab.name
    return ("lh", "rh")[hemi] + " medial wall"


for name, e in est.items():
    print(f"{name:8s} peak in {region(e.argmax())}",
          "r =", " ".join(f"{np.corrcoef(e, est[o])[0, 1]:.2f}" for o in est))
mx_idx = np.r_[np.searchsorted(vert[0], stc_mx.vertices[0]), len(vert[0]) + np.searchsorted(vert[1], stc_mx.vertices[1])]
print("MxNE active sources:", ", ".join(f"{i} ({region(i)})" for i in mx_idx))
`;
}
