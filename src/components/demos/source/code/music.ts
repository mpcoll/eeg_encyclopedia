/**
 * MNE-Python code for the demo panels of source/music. The browser's RAP-MUSIC is checked against
 * mne.beamformer.rap_music and trap_music (src/lib/dsp/__tests__/dipoleMusic.test.ts).
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { templatePreamble } from './dipoleFitting';

function sourceIndex(v: number, nLh: number, fsVertno: [number[], number[]], srcVar = 'src4'): string {
  const hemi = v < nLh ? 0 : 1;
  const fsv = fsVertno[hemi][hemi ? v - nLh : v];
  return `${hemi ? `len(${srcVar}[0]["vertno"]) + ` : ''}int(np.searchsorted(${srcVar}[${hemi}]["vertno"], ${fsv}))`;
}

const FORWARDS = `# Simulation: the ico-4 cortex with current along the normal (as the browser).
src4 = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
fwd4 = mne.make_forward_solution(info, trans=trans, src=src4, bem=bem, eeg=True, meg=False)
fwd4 = mne.convert_forward_solution(fwd4, surf_ori=True, force_fixed=True)
G4 = fwd4["sol"]["data"] * 1e-3  # µV per nA·m
G4 -= G4.mean(0)  # average reference
# Scan: the ico-3 cortex (1284 positions), free orientation.
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
fwd3 = mne.make_forward_solution(info, trans=trans, src=src3, bem=bem, eeg=True, meg=False)
`;

function noiseCode(snr: number): string {
  return `noise = np.random.default_rng(2).standard_normal(signal.shape)
noise -= noise.mean(0)  # average reference
noise *= np.linalg.norm(signal) / np.linalg.norm(noise) / ${snr}  # amplitude SNR ${snr}
data = signal + noise  # µV, channels x times
`;
}

export function musicScanCode(o: { vertices: number[]; fsVertno: [number[], number[]]; nLh: number; rho: number; snr: number; rank: number; montage: string[] }): string {
  return `${templatePreamble(o.montage)}${FORWARDS}
t = np.arange(200) / 200.0  # 1 s at 200 Hz
s1 = 20 * np.sin(2 * np.pi * 7 * t)
s2 = 20 * (${o.rho} * np.sin(2 * np.pi * 7 * t) + np.sqrt(1 - ${o.rho} ** 2) * np.cos(2 * np.pi * 7 * t))
v = [${o.vertices.map((v) => sourceIndex(v, o.nLh, o.fsVertno)).join(', ')}]
signal = np.outer(G4[:, v[0]], s1) + np.outer(G4[:, v[1]], s2)
${noiseCode(o.snr)}
# Whitening for equal noise on every channel under the average reference: an orthonormal basis
# of the space orthogonal to the constant vector (what MNE's whitener does, up to a scale).
n = len(chans)
W = np.linalg.eigh(np.eye(n) - 1 / n)[1][:, 1:].T  # (n - 1) x n
G = W @ fwd3["sol"]["data"]  # head coordinates; the scan does not depend on the frame
Y = W @ data
eigval, eigvec = np.linalg.eigh(Y @ Y.T)
phi = eigvec[:, ::-1][:, :${o.rank}]  # signal subspace: the ${o.rank} largest
print("share of variance:", np.round(eigval[::-1][:6] / eigval.sum(), 4))

corr = np.empty(G.shape[1] // 3)
for j in range(len(corr)):  # subspace correlation, as MNE's _compute_subcorr
    U = np.linalg.svd(G[:, 3 * j:3 * j + 3], full_matrices=False)[0]
    corr[j] = np.linalg.svd(U.T @ phi, compute_uv=False)[0]
rr3 = np.concatenate([s["rr"][s["vertno"]] for s in src3])
order = np.argsort(corr)[::-1]
peaks = []
for j in order:  # the two highest peaks at least 2.5 cm apart
    if all(np.linalg.norm(rr3[j] - rr3[p]) >= 0.025 for p in peaks):
        peaks.append(j)
    if len(peaks) == 2:
        break
rr4 = np.concatenate([s["rr"][s["vertno"]] for s in src4])
for p in peaks:
    err = min(np.linalg.norm(rr3[p] - rr4[q]) for q in v)
    print(f"peak {corr[p]:.3f}, {err * 1e3:.0f} mm from the nearest true source")
`;
}

export function rapMusicCode(o: { vertices: number[]; fsVertno: [number[], number[]]; nLh: number; snr: number; montage: string[] }): string {
  return `${templatePreamble(o.montage)}${FORWARDS}
t = np.arange(200) / 200.0
tc = [20 * np.sin(2 * np.pi * 7 * t), 20 * np.sin(2 * np.pi * 11 * t + 1), 15 * np.sin(2 * np.pi * 4 * t + 2)]
v = [${o.vertices.map((v) => sourceIndex(v, o.nLh, o.fsVertno)).join(', ')}]
signal = sum(np.outer(G4[:, vi], s) for vi, s in zip(v, tc))
${noiseCode(o.snr)}
info_avg = mne.io.RawArray(np.zeros((len(chans), 1)), info).set_eeg_reference(projection=True).info
evoked = mne.EvokedArray(data * 1e-6, info_avg, tmin=0.0)
cov = mne.make_ad_hoc_cov(evoked.info)
dipoles = mne.beamformer.rap_music(evoked, fwd3, cov, n_dipoles=3)  # or trap_music
rr4 = np.concatenate([s["rr"][s["vertno"]] for s in src4])
for d in dipoles:
    pos = mne.transforms.apply_trans(trans, d.pos[0])  # MRI coordinates
    err = min(np.linalg.norm(pos - rr4[q]) for q in v)
    print(f"dipole {np.round(pos * 1e3)} mm, {err * 1e3:.0f} mm from the nearest true source")
g = sum(d.gof for d in dipoles) / 100  # MNE splits each time point's GOF among the dipoles
w = (data ** 2).sum(0)  # pool over time, weighting each sample by its power
print(f"GOF of the three together: {100 * (g * w).sum() / w.sum():.1f}%")
`;
}

export function musicRealCode(o: { paradigm: 'n170' | 'mmn' | 'p3' | 'n400'; subjects: number[]; channels: string[]; window: [number, number]; nDipoles: number }): string {
  const P = { n170: 'N170', mmn: 'MMN', p3: 'P3', n400: 'N400' }[o.paradigm] as ErpcorePythonParadigm;
  return `${erpcoreLoader(P, o.subjects)}

mne.set_log_level("error")
SUBJECTS = [${o.subjects.join(', ')}]
CHANNELS = [${o.channels.map((c) => `"${c}"`).join(', ')}]
diffs = []
for s in SUBJECTS:  # bin 1 minus bin 2 (the authors' difference wave)
    a = erpcore_average("${P}", s, 1).pick(CHANNELS)
    b = erpcore_average("${P}", s, 2).pick(CHANNELS)
    diffs.append(a.get_data() - b.get_data())
evoked = mne.EvokedArray(np.mean(diffs, axis=0), a.info, tmin=a.times[0])
evoked.set_eeg_reference(projection=True)
evoked.crop(${(o.window[0] / 1000).toFixed(3)}, ${(o.window[1] / 1000).toFixed(3)})  # the authors' measurement window

fs_dir = mne.datasets.fetch_fsaverage()
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=fs_dir.parent, add_dist=False)
fwd3 = mne.make_forward_solution(evoked.info, trans=trans, src=src3, bem=bem, eeg=True, meg=False)
cov = mne.make_ad_hoc_cov(evoked.info)

Y = evoked.copy().apply_proj().data
s = np.linalg.svd(Y, compute_uv=False) ** 2
print("share of variance:", np.round(s[:6] / s.sum(), 3))
dipoles = mne.beamformer.rap_music(evoked, fwd3, cov, n_dipoles=${o.nDipoles})
for d in dipoles:
    print(np.round(mne.transforms.apply_trans(trans, d.pos[0]) * 1e3), "mm (MRI)")
g = sum(d.gof for d in dipoles) / 100  # MNE splits each time point's GOF among the dipoles
w = (Y ** 2).sum(0)
print(f"GOF {100 * (g * w).sum() / w.sum():.1f}%")
`;
}
