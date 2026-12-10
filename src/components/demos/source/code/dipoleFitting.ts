/**
 * MNE-Python code for the demo panels of source/dipole-fitting. Every snippet was run with MNE 1.13
 * (data/scripts/make_dipole_music_data.py builds the browser's data with the same calls).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';

function pyList(xs: string[], indent = '    ', perLine = 12): string {
  const rows: string[] = [];
  for (let i = 0; i < xs.length; i += perLine) rows.push(indent + xs.slice(i, i + perLine).map((x) => `"${x}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
}

/** fsaverage, the ico-4 source space and the BEM, as the browser uses them. */
export function templatePreamble(channels: string[]): string {
  return `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # fsaverage (FreeSurfer) with its 3-layer BEM
subjects_dir = fs_dir.parent
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")  # head -> MRI
chans = ${pyList(channels)}
info = mne.create_info(chans, 1000.0, "eeg")
info.set_montage(mne.channels.make_standard_montage("colin27_1005"))  # = standard_1005
`;
}

const PATCH_CODE = `src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, meg=False)
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)  # current along the normal
G = fwd["sol"]["data"] * 1e-3  # µV per nA·m, channels x 5124 sources
G -= G.mean(0)  # average reference
rr = np.concatenate([s["rr"][s["vertno"]] for s in src])  # source positions (MRI, m)

# Neighbouring sources through the ico-4 triangulation (both hemispheres in one list).
offs = [0, len(src[0]["vertno"])]
tris = np.concatenate([np.searchsorted(s["vertno"], s["use_tris"]) + o for s, o in zip(src, offs)])
nb = [set() for _ in rr]
for a, b, c in tris:
    nb[a] |= {b, c}; nb[b] |= {a, c}; nb[c] |= {a, b}


def patch(centre, radius):
    """Sources connected to \`centre\` through the mesh and within \`radius\` (m) of it."""
    out, todo = {centre}, [centre]
    while todo:
        for w in nb[todo.pop()]:
            if w not in out and np.linalg.norm(rr[w] - rr[centre]) <= radius:
                out.add(w); todo.append(w)
    return sorted(out)
`;

const FIT_CODE = `def fit(y):
    """One rotating dipole (MNE: grid search, then simplex on the BEM). y in µV."""
    evoked = mne.EvokedArray(y[:, None] * 1e-6, info, tmin=0.0)
    evoked.set_eeg_reference(projection=True)
    cov = mne.make_ad_hoc_cov(evoked.info)  # the same noise on every channel
    dip, _ = mne.fit_dipole(evoked, cov, bem, trans=trans)
    pos = mne.transforms.apply_trans(trans, dip.pos[0])  # MRI coordinates (m)
    return dip, pos
`;

function fsIndex(centreVertex: number, nLh: number, fsVertno: [number[], number[]]): string {
  const hemi = centreVertex < nLh ? 0 : 1;
  const fsv = fsVertno[hemi][hemi ? centreVertex - nLh : centreVertex];
  return `# The browser's source ${centreVertex} is FreeSurfer vertex ${fsv} of the ${hemi ? 'right' : 'left'} hemisphere.
centre = ${hemi ? 'len(src[0]["vertno"]) + ' : ''}int(np.searchsorted(src[${hemi}]["vertno"], ${fsv}))`;
}

export function singleFitCode(o: { centreVertex: number; fsVertno: [number[], number[]]; nLh: number; radiusMm: number; total: number; montage: string[]; snr: number }): string {
  const noise = Number.isFinite(o.snr)
    ? `noise = np.random.default_rng(1).standard_normal(len(y))
noise -= noise.mean()
y = y + noise * np.linalg.norm(y) / np.linalg.norm(noise) / ${o.snr}  # amplitude SNR ${o.snr}
`
    : '';
  return `${templatePreamble(o.montage)}${PATCH_CODE}
${fsIndex(o.centreVertex, o.nLh, o.fsVertno)}
verts = patch(centre, ${(o.radiusMm / 1000).toFixed(3)})
per = ${o.total} / len(verts)  # nA·m per source
y = G[:, verts].sum(1) * per  # scalp map, µV
${noise}
${FIT_CODE}
dip, pos = fit(y)
centroid = rr[verts].mean(0)
net = (src_nn := np.concatenate([s["nn"][s["vertno"]] for s in src]))[verts].sum(0) * per
print(f"{len(verts)} sources, net moment {np.linalg.norm(net):.1f} nA·m")
print(f"GOF {dip.gof[0]:.2f}%, moment {dip.amplitude[0] * 1e9:.1f} nA·m")
print(f"error {np.linalg.norm(pos - centroid) * 1e3:.1f} mm from the patch centre")
`;
}

export function twoFitCode(o: { montage: string[]; vertices: number[]; fsVertno: [number[], number[]]; nLh: number; snr: number; nDipoles: number }): string {
  const lines = o.vertices.map((v) => {
    const hemi = v < o.nLh ? 0 : 1;
    const fsv = o.fsVertno[hemi][hemi ? v - o.nLh : v];
    return `${hemi ? 'len(src[0]["vertno"]) + ' : ''}int(np.searchsorted(src[${hemi}]["vertno"], ${fsv}))`;
  });
  const noise = Number.isFinite(o.snr)
    ? `noise = np.random.default_rng(1).standard_normal(len(y))
noise -= noise.mean()
y = y + noise * np.linalg.norm(y) / np.linalg.norm(noise) / ${o.snr}  # amplitude SNR ${o.snr}
`
    : '';
  return `${templatePreamble(o.montage)}${PATCH_CODE}
# Two 20 nA·m sources (left and right Heschl's gyrus in the browser's default).
sources = [
    ${lines.join(',\n    ')},
]
y = G[:, sources].sum(1) * 20.0
${noise}
${FIT_CODE}
dip, pos = fit(y)  # ONE dipole for two sources
print(f"one dipole: GOF {dip.gof[0]:.1f}% at {np.round(pos * 1e3)} mm")

# Several dipoles: MNE's fit_dipole fits one at a time. A joint fit at chosen positions is a
# least-squares problem; here a simple alternating grid search on a 10 mm volume grid, as the browser.
vol = mne.setup_volume_source_space("fsaverage", pos=10.0, bem=bem, subjects_dir=subjects_dir, mindist=5.0)
fv = mne.make_forward_solution(info, trans=trans, src=vol, bem=bem, eeg=True, meg=False)
Gv = fv["sol"]["data"].reshape(len(chans), -1, 3) * 1e-3
Gv -= Gv.mean(0)
pv = vol[0]["rr"][vol[0]["vertno"]]


def gof(points):
    A = np.concatenate([Gv[:, p] for p in points], axis=1)
    r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - (r @ r) / (y @ y)


pts = []
for k in range(${o.nDipoles}):  # greedy start, then re-scan each dipole given the others
    pts.append(max(range(len(pv)), key=lambda p: gof(pts + [p])))
for sweep in range(6):
    for i in range(len(pts)):
        others = pts[:i] + pts[i + 1:]
        pts[i] = max(range(len(pv)), key=lambda p: gof(others + [p]) if p not in others else -1)
print(f"${o.nDipoles} dipoles on the grid: GOF {100 * gof(pts):.1f}% at", np.round(pv[pts] * 1e3), "mm (head coordinates)")
`;
}

export function mmnFitCode(o: { lo: number; hi: number; model: 'one' | 'two' | 'symmetric'; subjects: number[]; channels: string[] }): string {
  return `${erpcoreLoader('MMN', o.subjects)}

mne.set_log_level("error")
FILES_SUBJECTS = [${o.subjects.join(', ')}]
CHANNELS = ${pyList(o.channels)}  # the 28 scalp channels of the demo file (P9/P10 were the reference)
diffs = []
for s in FILES_SUBJECTS:
    dev = erpcore_average("MMN", s, 1).pick(CHANNELS)  # bin 1: deviants
    std = erpcore_average("MMN", s, 2).pick(CHANNELS)  # bin 2: standards preceded by a standard
    diffs.append(dev.get_data() - std.get_data())
info, times = dev.info, dev.times
diff = np.mean(diffs, axis=0)  # grand average deviants - standards (V)
win = (times >= ${o.lo.toFixed(3)}) & (times <= ${o.hi.toFixed(3)})
y = diff[:, win].mean(1)
y -= y.mean()  # average reference

fs_dir = mne.datasets.fetch_fsaverage()
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
evoked = mne.EvokedArray(y[:, None], info, tmin=0.0)
evoked.set_eeg_reference(projection=True)
cov = mne.make_ad_hoc_cov(evoked.info)
dip, _ = mne.fit_dipole(evoked, cov, bem, trans=trans)
pos = mne.transforms.apply_trans(trans, dip.pos[0])
print(f"one dipole: GOF {dip.gof[0]:.2f}% at {np.round(pos * 1e3, 1)} mm (MRI), {dip.amplitude[0] * 1e9:.1f} nA·m")
${
  o.model === 'one'
    ? ''
    : `
# ${o.model === 'symmetric' ? 'A mirror-symmetric pair' : 'Two free dipoles'} on a 10 mm grid inside the inner skull.
vol = mne.setup_volume_source_space("fsaverage", pos=10.0, bem=bem, subjects_dir=fs_dir.parent, mindist=5.0)
fv = mne.make_forward_solution(evoked.info, trans=trans, src=vol, bem=bem, eeg=True, meg=False)
Gv = fv["sol"]["data"].reshape(len(y), -1, 3) * 1e-3
Gv -= Gv.mean(0)
pv = vol[0]["rr"][vol[0]["vertno"]]  # MRI coordinates (m)


def gof(points):
    A = np.concatenate([Gv[:, p] for p in points], axis=1)
    r = y * 1e6 - A @ np.linalg.lstsq(A, y * 1e6, rcond=None)[0]
    return 1 - (r @ r) / (y @ y * 1e12)

${
  o.model === 'symmetric'
    ? `key = {tuple(np.round(p * 1e3).astype(int)): i for i, p in enumerate(pv)}
pairs = [(i, key.get((-x, yy, z))) for i, (x, yy, z) in enumerate(np.round(pv * 1e3).astype(int)) if x < -5]
pairs = [p for p in pairs if p[1] is not None]
best = max(pairs, key=gof)
print(f"symmetric pair: GOF {100 * gof(best):.2f}% at ±{abs(pv[best[0], 0]) * 1e3:.0f} mm,", np.round(pv[best[0]] * 1e3), "mm")
# GOF of the best pair at each distance from the midline
for x in range(10, 70, 10):
    cand = [p for p in pairs if round(-pv[p[0], 0] * 1e3) == x]
    print(f"|x| = {x} mm: best GOF {100 * max(map(gof, cand)):.2f}%")`
    : `pts = []
for k in range(2):
    pts.append(max(range(len(pv)), key=lambda p: gof(pts + [p])))
for sweep in range(6):
    for i in range(2):
        other = pts[1 - i]
        pts[i] = max(range(len(pv)), key=lambda p: gof([other, p]) if p != other else -1)
print(f"two dipoles (grid): GOF {100 * gof(pts):.2f}% at", np.round(pv[pts] * 1e3), "mm")`
}
`
}`;
}
