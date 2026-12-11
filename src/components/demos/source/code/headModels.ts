/** MNE-Python code for the demos of the "Head models" page (checked with MNE 1.13). */
import { DEFAULT_MONTAGES } from '../../../../lib/data/sourceModel';
import { pyList } from './sourceModel';

const SETUP = `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()
subjects_dir = fs_dir.parent
trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")  # head -> MRI
ch_names = ${pyList(DEFAULT_MONTAGES['64'])}
info = mne.create_info(ch_names, 1000.0, "eeg")
info.set_montage(mne.channels.make_standard_montage("colin27_1005"))  # "standard_1005" before MNE 1.13
info = mne.io.RawArray(np.zeros((len(ch_names), 1)), info).set_eeg_reference(projection=True).info
src = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # 1284 sources, MRI coordinates (m)


def bem_model(ratio):
    """Three-layer BEM of fsaverage (brain, skull, scalp) with brain:skull = ratio:1 (a few minutes each)."""
    surfs = mne.make_bem_model("fsaverage", ico=4, conductivity=(0.3, 0.3 / ratio, 0.3), subjects_dir=subjects_dir)
    return mne.make_bem_solution(surfs)


# Three-shell sphere fitted to the scalp; skull between 0.92 and 0.97 of the scalp radius, brain:skull 50.
# MNE 1.13 checks sphere models in a mix of head and MRI coordinates, so work with head = MRI.
scalp = mne.read_bem_surfaces(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem.fif")[0]["rr"]
A = np.c_[2 * scalp, np.ones(len(scalp))]
c = np.linalg.lstsq(A, (scalp ** 2).sum(1), rcond=None)[0][:3]
sphere = mne.make_sphere_model(r0=c, head_radius=np.linalg.norm(scalp - c, axis=1).mean(),
                               relative_radii=[0.92, 0.97, 1.0], sigmas=[0.3, 0.006, 0.3])
info_mri = info.copy()
for ch in info_mri["chs"]:
    ch["loc"][:6] = np.r_[mne.transforms.apply_trans(trans, ch["loc"][:3]), mne.transforms.apply_trans(trans, ch["loc"][3:6])]
ident = mne.transforms.Transform("head", "mri", np.eye(4))


def leadfield(model):
    """Fixed-orientation, average-referenced leadfield (uV per nA.m, 64 x 1284)."""
    sph = model is sphere
    fwd = mne.make_forward_solution(info_mri if sph else info, trans=ident if sph else trans, src=src,
                                    bem=model, eeg=True, meg=False, mindist=0.0)
    G = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)["sol"]["data"] * 1e-3
    return G - G.mean(axis=0)`;

const MODEL = (m: string) => (m === 'sphere' ? 'sphere' : `bem_model(${m.replace('bem', '')})`);

export function modelMapsCode(o: { k: number }): string {
  return `${SETUP}


models = {"sphere": sphere, "bem15": bem_model(15), "bem25": bem_model(25), "bem50": bem_model(50), "bem80": bem_model(80)}
G = {name: leadfield(m) for name, m in models.items()}
k = ${o.k}  # ico-3 source
ref = 10 * G["bem25"][:, k]  # 10 nA.m, the reference model
for name, g in G.items():
    m = 10 * g[:, k]
    i = np.argmax(np.abs(m))
    print(f"{name:6s} peak {m[i]:6.2f} uV at {ch_names[i]:4s}  x{np.linalg.norm(m) / np.linalg.norm(ref):.3g}  "
          f"r = {m @ ref / np.linalg.norm(m) / np.linalg.norm(ref):.4g}")
    print(f"       median column norm {np.median(np.linalg.norm(g, axis=0)):.3f}")`;
}

export function wrongModelCode(o: { truth: string; assumed: string }): string {
  const sph = o.assumed === 'sphere';
  return `${SETUP}


true_model, fit_model = ${MODEL(o.truth)}, ${MODEL(o.assumed)}
# Noise-free data: each "time point" is a different 10 nA.m source (every 16th ico-3 source, as in
# the browser), simulated with the true model
idx = np.arange(0, 1284, 16)
evoked = mne.EvokedArray(leadfield(true_model)[:, idx] * 10 * 1e-6, ${sph ? 'info_mri' : 'info'}, tmin=0.0)
cov = mne.make_ad_hoc_cov(info)
dip, _ = mne.fit_dipole(evoked, cov, fit_model, ${sph ? 'ident' : 'trans'}, n_jobs=4)  # free position and orientation
pos = ${sph ? 'dip.pos  # already MRI coordinates' : 'mne.transforms.apply_trans(trans, dip.pos)  # head -> MRI'}
err = np.linalg.norm(pos - rr[idx], axis=1) * 1000
out = (rr[idx] - c) / np.linalg.norm(rr[idx] - c, axis=1, keepdims=True)
radial = np.einsum("ij,ij->i", pos - rr[idx], out) * 1000  # + = towards the scalp
print(f"error mean {err.mean():.1f} mm, median {np.median(err):.1f}, max {err.max():.1f}")
print(f"{np.mean(radial > 0):.0%} outward, mean radial shift {radial.mean():+.1f} mm; median GOF {np.median(dip.gof):.1f}%")`;
}

/** BEM mesh resolution: ico-3 vs ico-4 three-layer BEM, leadfields at the 1284 ico-3 sources. */
export function bemResolutionCode(): string {
  return `${SETUP}
from scipy.spatial import cKDTree

cond = (0.3, 0.006, 0.3)
bem3 = mne.make_bem_solution(mne.make_bem_model("fsaverage", ico=3, conductivity=cond, subjects_dir=subjects_dir))
bem4 = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"  # the same model at ico=4, shipped with MNE


def gain(bem):
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, meg=False, mindist=0.0)
    G = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)["sol"]["data"]
    return G - G.mean(axis=0)  # average reference


a, b = gain(bem3), gain(bem4)
rdm = np.linalg.norm(a / np.linalg.norm(a, axis=0) - b / np.linalg.norm(b, axis=0), axis=0)  # 0 = same shape
mag = np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)  # 1 = same strength
inner = mne.read_surface(fs_dir / "bem" / "inner_skull.surf")[0] / 1000
dist = cKDTree(inner).query(rr)[0] * 1000  # mm from each source to the inner skull
print(f"RDM median {np.median(rdm):.3f}, 95th percentile {np.percentile(rdm, 95):.3f}, max {rdm.max():.3f}")
print(f"magnitude ratio median {np.median(mag):.3f}; r(RDM, distance) = {np.corrcoef(rdm, dist)[0, 1]:.2f}")

# A single-layer BEM is for MEG only: EEG raises an error
bem1 = mne.make_bem_solution(mne.make_bem_model("fsaverage", ico=4, conductivity=[0.3], subjects_dir=subjects_dir))
try:
    mne.make_forward_solution(info, trans=trans, src=src, bem=bem1, eeg=True, meg=False)
except RuntimeError as err:
    print(err)  # Cannot use a homogeneous (1-layer BEM) model for EEG forward calculations, ...`;
}
