/** MNE-Python code for the demos of the "Source space" and "The leadfield" pages (checked with MNE 1.13). */
import type { MontageName } from '../../../../lib/data/sourceModel';
import { fsaverageForwardPy } from './sourceModel';

/** Source positions, normals and electrodes in MRI coordinates, as the browser uses them. */
const GEOMETRY = `trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")  # head -> MRI
rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # white-matter surface, MRI coordinates (m)
nn = np.concatenate([s["nn"][s["vertno"]] for s in src])  # cortical normals = fixed orientations
el = mne.transforms.apply_trans(trans, np.array([ch["loc"][:3] for ch in info["chs"]]))
d_near = np.linalg.norm(rr[:, None] - el[None], axis=2).min(axis=1) * 1000  # nearest electrode (mm)`;

export function leadfieldCode(o: { montage: MontageName; vertex: number }): string {
  return `${fsaverageForwardPy(o.montage)}
${GEOMETRY}
centre = np.array([0.8, -16.5, -1.9]) / 1000  # sphere fitted to the 86 10-10 electrodes

v = ${o.vertex}  # column of G: 0-2561 left hemisphere, 2562-5123 right
hemi = int(v >= 2562)
labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir)
fs_vertex = src[hemi]["vertno"][v - 2562 * hemi]
print([lab.name for lab in labels if lab.hemi == ("lh", "rh")[hemi] and fs_vertex in lab.vertices])

col = 10 * G[:, v]  # scalp map of a 10 nA.m dipole (uV)
peak = np.argmax(np.abs(col))
norms = np.linalg.norm(G, axis=0)
median = np.sort(norms)[len(norms) // 2]
radial = (rr[v] - centre) / np.linalg.norm(rr[v] - centre)
angle = np.rad2deg(np.arccos(min(1.0, abs(nn[v] @ radial))))
print(f"{angle:.0f} deg from radial; nearest electrode {d_near[v]:.0f} mm")
print(f"largest {col[peak]:.2f} uV at {ch_names[peak]}; norm {norms[v] / median:.2f} x the median")

evoked = mne.EvokedArray(col[:, None] * 1e-6, info)  # uV -> V
evoked.plot_topomap(times=0.0, units="uV", scalings=1e6, time_format="")`;
}

export function depthCode(o: { montage: MontageName }): string {
  return `${fsaverageForwardPy(o.montage)}
${GEOMETRY}

norms = np.linalg.norm(G, axis=0)
srt = np.sort(norms)
rel = norms / srt[len(norms) // 2]  # norm relative to the median source
n = len(norms)
p10, p90 = srt[int(0.1 * (n - 1))], srt[int(0.9 * (n - 1))]
print(f"80% of sources within {p10 / srt[n // 2]:.2f}-{p90 / srt[n // 2]:.2f} x the median")
print(f"extremes {rel.min():.2f} and {rel.max():.2f}")
print(f"r(log norm, distance to nearest electrode) = {np.corrcoef(np.log(norms), d_near)[0, 1]:.2f}")

stc = mne.SourceEstimate(rel[:, None], [s["vertno"] for s in src], tmin=0, tstep=1, subject="fsaverage")
stc.plot(subjects_dir=subjects_dir, hemi="lh", surface="pial", views=["lat", "med"],
         clim=dict(kind="value", lims=[0.4, 1.0, 1.6]), colormap="viridis")`;
}

export function orientationCode(o: { k: number; tilt: number; az: number }): string {
  return `${fsaverageForwardPy('64', { free: true, spacing: 'ico3' })}
# Free orientation: three columns per source (x, y, z), rotated into MRI coordinates
trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")  # head -> MRI
Gf = fwd_free["sol"]["data"].reshape(len(ch_names), -1, 3) * 1e-3
Gf = (Gf - Gf.mean(axis=0)) @ trans["trans"][:3, :3].T  # average reference; L_mri = L_head R^T
nn = np.concatenate([s["nn"][s["vertno"]] for s in src])  # cortical normals (MRI coordinates)

k = ${o.k}  # ico-3 source
n = nn[k]
t1 = np.cross(n, [0, 0, 1]); t1 /= np.linalg.norm(t1)  # horizontal direction in the tangent plane
t2 = np.cross(n, t1)
tilt, az = np.deg2rad(${o.tilt}), np.deg2rad(${o.az})
ori = np.cos(tilt) * n + np.sin(tilt) * (np.cos(az) * t1 + np.sin(az) * t2)

fixed_map = 10 * Gf[:, k] @ n  # what the fixed-orientation model allows (uV, 10 nA.m)
chosen_map = 10 * Gf[:, k] @ ori  # any orientation: a weighted sum of the x, y, z maps
r = fixed_map @ chosen_map / (np.linalg.norm(fixed_map) * np.linalg.norm(chosen_map))
print(f"r = {r:.2f}; strength ratio {np.linalg.norm(chosen_map) / np.linalg.norm(fixed_map):.2f}")`;
}

const ICO3_AND_GRAPH = `from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # white-matter surface (m)
tris = np.concatenate([np.searchsorted(s["vertno"], s["use_tris"]) + 2562 * h for h, s in enumerate(src)])
# Area per source: a third of each of its triangles (m^2)
tri_area = 0.5 * np.linalg.norm(np.cross(rr[tris[:, 1]] - rr[tris[:, 0]], rr[tris[:, 2]] - rr[tris[:, 0]]), axis=1)
area = np.bincount(tris.ravel(), np.repeat(tri_area / 3, 3), minlength=len(rr))
# Graph of mesh edges for geodesic (along-the-surface) distances
edges = np.unique(np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1), axis=0)
length = np.linalg.norm(rr[edges[:, 0]] - rr[edges[:, 1]], axis=1)
graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(len(rr), len(rr))).tocsr()


def cancellation(cols, w):
    """Ahlfors et al. (2010): 1 - |sum of the maps| / sum of their sizes."""
    a = cols * w
    return max(0.0, 1 - np.linalg.norm(a.sum(axis=1)) / np.linalg.norm(a, axis=0).sum())  # >= 0 up to rounding`;

export function cancellationCode(o: { mode: 'dipoles' | 'patch'; centre: number; radius: number }): string {
  if (o.mode === 'dipoles')
    return `${fsaverageForwardPy('64')}
${ICO3_AND_GRAPH}

rng = np.random.default_rng(0)
for n in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5124]:
    ic = []
    for _ in range(200):  # 200 random sets of n sources with Gaussian amplitudes
        idx = rng.choice(G.shape[1], n, replace=False)
        ic.append(cancellation(G[:, idx], rng.standard_normal(n)))
    print(f"n = {n:4d}: mean I_C = {np.mean(ic):.2f}")
# Another random generator than the browser's: the means agree within about 0.02`;
  return `${fsaverageForwardPy('64')}
${ICO3_AND_GRAPH}

# One patch: every source within a geodesic radius, all with the same polarity
centre, radius = ${o.centre}, ${o.radius / 1000}
d = dijkstra(graph, directed=False, indices=centre, limit=radius)
patch = np.flatnonzero(d <= radius)
print(f"{len(patch)} sources, {area[patch].sum() * 1e6:.0f} mm^2, I_C = {cancellation(G[:, patch], area[patch]):.2f}")
scalp = G[:, patch] @ (0.5 * area[patch] * 1e6)  # 0.5 nA.m per mm^2 (uV)
print(f"largest {scalp[np.argmax(np.abs(scalp))]:.1f} uV")

# Mean over patches centred on the 1284 ico-3 sources (MNE's ico3 vertices are a subset)
src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
ico3 = np.concatenate([np.searchsorted(src[h]["vertno"], src3[h]["vertno"]) + 2562 * h for h in (0, 1)])
radii = np.arange(1, 51) / 1000
ic = np.zeros((len(ico3), len(radii)))
for i, c in enumerate(ico3):
    d = dijkstra(graph, directed=False, indices=c, limit=radii[-1])
    for j, r in enumerate(radii):
        p = np.flatnonzero(d <= r)
        ic[i, j] = cancellation(G[:, p], area[p])
for r in (5, 10, 20, 30, 50):
    print(f"radius {r} mm: mean I_C = {ic[:, r - 1].mean():.2f}")`;
}

/** Spacing viewer: the sources of one MNE spacing on fsaverage, and the numbers of the table. */
export function spacingViewerCode(o: { spacing: string }): string {
  return `import mne
import numpy as np

fs_dir = mne.datasets.fetch_fsaverage()
subjects_dir = fs_dir.parent

src = mne.setup_source_space("fsaverage", spacing="${o.spacing}", subjects_dir=subjects_dir, add_dist=False)
lh = src[0]
print(lh["nuse"], "sources in the left hemisphere,", sum(s["nuse"] for s in src), "in both")

# Mean distance between neighbouring sources: edges of the decimated triangulation (use_tris)
e = np.unique(np.sort(np.r_[lh["use_tris"][:, [0, 1]], lh["use_tris"][:, [1, 2]], lh["use_tris"][:, [0, 2]]], axis=1), axis=0)
print(f"{np.linalg.norm(lh['rr'][e[:, 0]] - lh['rr'][e[:, 1]], axis=1).mean() * 1e3:.2f} mm")  # left hemisphere only

# White-matter surface area per source (both hemispheres)
area = sum(0.5 * np.linalg.norm(np.cross(s["rr"][s["tris"][:, 1]] - s["rr"][s["tris"][:, 0]],
                                          s["rr"][s["tris"][:, 2]] - s["rr"][s["tris"][:, 0]]), axis=1).sum() for s in src)
print(f"{area * 1e4:.0f} cm^2 in all, {area / sum(s['nuse'] for s in src) * 1e6:.1f} mm^2 per source")

# Draw the sources on the cortex (needs a 3D backend) or in MRI slices (matplotlib only)
src.plot(subjects_dir=subjects_dir)  # 3D
mne.viz.plot_bem("fsaverage", subjects_dir=subjects_dir, orientation="coronal", slices=[114, 118, 122],
                 brain_surfaces="white", src=src)  # each slice shows the sources nearest to it`;
}

/** ico4 vs its ico3 subset: the same noise-free source estimated with both source spaces. */
export function spacingEffectCode(o: { method: string; vertex: number }): string {
  return `${fsaverageForwardPy('64')}
names = ch_names
info = mne.io.RawArray(np.zeros((len(names), 1)), info).set_eeg_reference(projection=True).info
cov = mne.Covariance(np.eye(len(names)), names, [], [], nfree=1)  # white sensor noise

# The ico3 subset of the ico4 forward model: same leadfield columns, a quarter of the sources
src3 = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
fwd3 = mne.forward.restrict_forward_to_stc(
    fwd, mne.SourceEstimate(np.zeros((1284, 1)), [s["vertno"] for s in src3], 0, 1, subject="fsaverage"))
pos4 = np.concatenate([s["rr"][s["vertno"]] for s in fwd["src"]])
pos3 = np.concatenate([s["rr"][s["vertno"]] for s in fwd3["src"]])


def inverse(f):
    return mne.minimum_norm.make_inverse_operator(
        info, f, cov, loose=0.0, fixed=True, rank={"eeg": len(names) - 1},
        depth=dict(exp=0.8, limit=10.0, allow_fixed_depth=True))


inv4, inv3 = inverse(fwd), inverse(fwd3)
j = ${o.vertex}  # true source: an ico4 source (0-2561 left hemisphere)
evoked = mne.EvokedArray(G[:, [j]] * 1e-8, info, tmin=0.0, nave=1)  # noise-free, 10 nA.m (V)
for name, inv, pos in (("ico4", inv4, pos4), ("ico3", inv3, pos3)):
    f = mne.minimum_norm.apply_inverse(evoked, inv, 1.0 / 9.0, "${o.method}").data[:, 0]
    d = np.linalg.norm(pos - pos4[j], axis=1)
    ple = d[np.argmax(np.abs(f))] * 1e3
    sd = np.sqrt((f ** 2 * d ** 2).sum() / (f ** 2).sum()) * 1e3
    print(f"{name}: peak error {ple:.1f} mm, spatial dispersion {sd:.1f} mm, nearest source {d.min() * 1e3:.1f} mm")`;
}
