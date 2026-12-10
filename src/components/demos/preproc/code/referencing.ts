/**
 * MNE-Python code for the demo panels of preprocessing/referencing and compare-references.
 * Every snippet was run with MNE 1.13 (see data/scripts and the page reports).
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { scalpOf, type ChannelSet, type Scenario, type Scheme } from '../rfSim';

/* ---------------- shared simulation preamble ---------------- */

function pyList(xs: string[], indent = '    ', perLine = 12): string {
  const rows: string[] = [];
  for (let i = 0; i < xs.length; i += perLine) rows.push(indent + xs.slice(i, i + perLine).map((x) => `"${x}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
}

/** Montage, sphere model and helpers shared by the simulations (same geometry as the demos). */
export function simPreamble(set: ChannelSet): string {
  return `import mne
import numpy as np

mne.set_log_level("error")
HEAD_R = 0.09  # m; four-shell sphere with MNE's default radii and conductivities
std = mne.channels.make_standard_montage("standard_1005").get_positions()
names64 = mne.channels.make_standard_montage("biosemi64").ch_names + ["TP9", "TP10"]
pts = np.array([std["ch_pos"][n] for n in names64])
A = np.c_[2 * pts, np.ones(len(pts))]
centre = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)[0][:3]  # best-fitting sphere


def unit(p):
    d = p - centre
    return d / np.linalg.norm(d)


SCALP = ${pyList(scalpOf(set))}  # the cap: used by the average, REST and CSD
names = SCALP + [n for n in ("TP9", "TP10") if n not in SCALP] + ["Nose"]
u = {n: unit(std["ch_pos"][n]) for n in names if n != "Nose"}
u["Nose"] = unit(std["nasion"])
info = mne.create_info(names, 1000.0, "eeg")
info.set_montage(mne.channels.make_dig_montage({n: HEAD_R * u[n] for n in names}, coord_frame="head"))
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=HEAD_R)


def under(name, depth, nAm, ori=None):
    """A dipole \`depth\` m below electrode \`name\`, radial unless \`ori\` is given."""
    o = u[name] if ori is None else np.asarray(ori, float)
    return (HEAD_R - depth) * u[name], nAm * 1e-9 * o / np.linalg.norm(o)


def potentials(dipoles):
    """Potentials (µV, relative to infinity) of a list of (position, moment) dipoles."""
    pos = np.array([d[0] for d in dipoles])
    mom = np.array([d[1] for d in dipoles])
    amp = np.linalg.norm(mom, axis=1)
    dip = mne.Dipole(np.zeros(len(pos)), pos, amp, mom / amp[:, None], np.full(len(pos), 100.0))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    return fwd["sol"]["data"] @ amp * 1e6
`;
}

const SCENARIO_PY: Record<Scenario, string> = {
  posterior: `DIPOLES = [under("Pz", 0.025, 20)]  # parietal, radial (P3-like)\nTARGET = "Pz"`,
  temporal: `DIPOLES = [((s * 0.05, 0.005, 0.012), 15e-9 * np.array((-0.25 * s, 0.1, -1.0)) / np.linalg.norm((-0.25 * s, 0.1, -1.0)))
           for s in (-1, 1)]  # superior temporal plane, current pointing down (auditory N1)
TARGET = "Cz"`,
  n170: `DIPOLES = [((s * 0.042, -0.05, 0.005), 12e-9 * np.array((-0.25 * s, 0.55, 0.8)) / np.linalg.norm((-0.25 * s, 0.55, 0.8)))
           for s in (-1, 1)]  # occipito-temporal, positive pole toward the vertex (N170/VPP)
TARGET = "P8"`,
  vertex: `DIPOLES = [under("Cz", 0.02, 15)]  # radial source under the vertex\nTARGET = "Cz"`,
};

const REREF_PY = `

def rest_forward(model="four-shell"):
    """Forward model for REST: a 15 mm volume grid inside the brain (the centre left out)."""
    bem = sphere if model == "four-shell" else mne.make_sphere_model(  # no skull: 0.33 S/m throughout
        r0=(0.0, 0.0, 0.0), head_radius=HEAD_R, relative_radii=(0.9, 1.0), sigmas=(0.33, 0.33))
    src = mne.setup_volume_source_space(sphere=sphere, pos=15.0, exclude=10.0)
    return mne.make_forward_solution(info, trans=None, src=src, bem=bem, eeg=True, meg=False)


def rereference(evoked, scheme, fwd=None):
    """evoked holds potentials relative to infinity; returns the same data under \`scheme\`."""
    e = evoked.copy()
    if scheme == "Cz":
        return e.set_eeg_reference(["Cz"])
    if scheme == "linked mastoids":
        return e.set_eeg_reference(["TP9", "TP10"])  # computed offline: the mean of the two
    if scheme == "nose":
        return e.set_eeg_reference(["Nose"])
    if scheme == "average":
        return e.set_eeg_reference(SCALP)  # mean of the cap (the nose and extra mastoids excluded)
    if scheme == "REST":
        return e.pick(SCALP).set_eeg_reference("REST", forward=fwd)
    if scheme == "CSD":
        return mne.preprocessing.compute_current_source_density(e.pick(SCALP), sphere=(0.0, 0.0, 0.0, HEAD_R))
    return e  # infinity
`;

/** Infinity / reference comparison for one scenario (referencing page). */
export function infinityCode(p: { scenario: Scenario; set: ChannelSet; scheme: Scheme; restModel: 'right' | 'wrong' }): string {
  return `${simPreamble(p.set)}
${SCENARIO_PY[p.scenario]}${REREF_PY}
v_inf = potentials(DIPOLES)
evoked = mne.EvokedArray(v_inf[:, None] * 1e-6, info)  # volts, relative to infinity
fwd = rest_forward(${p.restModel === 'right' ? '"four-shell"' : '"homogeneous"'})  # REST's head model${p.restModel === 'wrong' ? ' (wrong on purpose)' : ''}
truth = v_inf[[names.index(n) for n in SCALP]]
for scheme in ("Cz", "linked mastoids", "nose", "average", "REST", "CSD"):
    e = rereference(evoked, scheme, fwd)
    v = e.copy().pick(SCALP).data[:, 0] * 1e6
    at = e.data[e.ch_names.index(TARGET), 0] * 1e6
    if scheme == "CSD":
        print(f"{scheme:16s} {TARGET} {at / 1e4:8.2f} µV/cm²")
    else:
        err = np.linalg.norm(v - truth) / np.linalg.norm(truth)
        print(f"{scheme:16s} {TARGET} {at:6.2f} µV (truth {v_inf[names.index(TARGET)]:.2f})"
              f"   error over the cap {100 * err:4.0f}%")
`;
}

/** The N170/VPP classic simulation. */
export function n170ClassicCode(): string {
  return `${simPreamble('64')}
# Two occipito-temporal dipoles whose moments follow a Gaussian time course peaking at 170 ms
DIPOLES = [((s * 0.042, -0.05, 0.005), 12e-9 * np.array((-0.25 * s, 0.55, 0.8)) / np.linalg.norm((-0.25 * s, 0.55, 0.8)))
           for s in (-1, 1)]
times = np.arange(-0.1, 0.4, 0.002)
course = np.exp(-0.5 * ((times - 0.17) / 0.025) ** 2)
evoked = mne.EvokedArray(potentials(DIPOLES)[:, None] * course[None, :] * 1e-6, info, tmin=times[0])
refs = {"nose": ["Nose"], "linked mastoids": ["TP9", "TP10"], "average": SCALP, "infinity": []}
for name, ref in refs.items():
    e = evoked.copy().set_eeg_reference(ref) if ref else evoked.copy()
    po8 = e.copy().pick("PO8").data[0] * 1e6
    cz = e.copy().pick("Cz").data[0] * 1e6
    i = np.argmin(np.abs(times - 0.17))
    print(f"{name:16s} N170 at PO8 {po8[i]:6.2f} µV   VPP at Cz {cz[i]:5.2f} µV   PO8 - Cz {po8[i] - cz[i]:6.2f} µV")
`;
}

/* ---------------- real data (ERP CORE) ---------------- */

export type RealRef = 'published' | 'average' | 'cz' | 'fp' | 'oz' | 'csd';
export const REAL_REF_LABEL: Record<RealRef, string> = {
  published: 'As published',
  average: 'Average (28)',
  cz: 'Cz',
  fp: 'Fp1 + Fp2',
  oz: 'Oz',
  csd: 'CSD',
};

/** Sphere for the CSD, in MNE head coordinates: centre fitted to the BioSemi 64 + TP9/TP10 sites of standard_1005
 * (the same projection as the demo maps), radius 9.5 cm. */
export const CSD_SPHERE_PY = '(-0.00084, 0.01439, 0.0422, 0.095)';

const REAL_REREF_PY = `
mne.set_log_level("error")


def rereference(evoked, ref):
    e = evoked.copy()
    if ref == "average":
        return e.set_eeg_reference("average")  # mean of the 28 scalp channels in the files
    if ref == "Cz":
        return e.set_eeg_reference(["Cz"])
    if ref == "Fp1 + Fp2":
        return e.set_eeg_reference(["Fp1", "Fp2"])
    if ref == "Oz":
        return e.set_eeg_reference(["Oz"])
    if ref == "CSD":  # V/m²; the sphere of the demo's electrode projection
        return mne.preprocessing.compute_current_source_density(e, sphere=${CSD_SPHERE_PY})
    return e  # as published by the authors
`;

const N170_SUBJECTS = [2, 3, 4, 6, 7];

export function explorerCode(ref: RealRef, mapMs: number): string {
  return `${erpcoreLoader('N170', N170_SUBJECTS)}${REAL_REREF_PY}
# Grand averages of 5 participants (the demo averages all 37 included participants)
SUBJECTS = [${N170_SUBJECTS.join(', ')}]
ga = {c: mne.grand_average([erpcore_average("N170", s, b) for s in SUBJECTS]) for c, b in (("faces", 1), ("cars", 2))}
diff = mne.combine_evoked([ga["faces"], ga["cars"]], weights=[1, -1])
REF = "${REAL_REF_LABEL[ref].replace('As published', 'published').replace('Average (28)', 'average')}"
d = rereference(diff, REF)
scale, unit = (1e2, "µV/cm²") if REF == "CSD" else (1e6, "µV")
for ch in ("PO8", "Cz"):
    print(f"faces - cars at {ch}, 110-150 ms: {d.copy().pick(ch).crop(0.110, 0.150).data.mean() * scale:.2f} {unit}")
d.plot_topomap(times=${(mapMs / 1000).toFixed(3)}, scalings=scale, units=unit, sphere=${CSD_SPHERE_PY})
`;
}

/** Real-data arena: one component under every reference, for a few participants. */
export const ARENA_PARADIGMS: { id: string; py: ErpcorePythonParadigm; label: string }[] = [
  { id: 'n170', py: 'N170', label: 'N170' },
  { id: 'mmn', py: 'MMN', label: 'MMN' },
  { id: 'n2pc', py: 'N2pc', label: 'N2pc' },
  { id: 'n400', py: 'N400', label: 'N400' },
  { id: 'p3', py: 'P3', label: 'P3' },
  { id: 'lrp', py: 'LRP', label: 'LRP' },
  { id: 'ern', py: 'ERN', label: 'ERN' },
];

export function realArenaCode(p: { paradigm: ErpcorePythonParadigm; subjects: number[]; channel: string; window: [number, number]; lateral: boolean }): string {
  const [w0, w1] = p.window;
  const ch = (c: string) => c.replace('FP', 'Fp');
  const [left, right] = p.channel.split('/').map(ch);
  const measure = p.lateral
    ? `        L, R = (rereference(erpcore_average("${p.paradigm}", s, b), ref) for b in (1, 2))  # left / right
        contra = (L.copy().pick("${right}").data + R.copy().pick("${left}").data) / 2
        ipsi = (L.copy().pick("${left}").data + R.copy().pick("${right}").data) / 2
        wave, times = (contra - ipsi)[0], L.times`
    : `        a, b = (rereference(erpcore_average("${p.paradigm}", s, k), ref) for k in (1, 2))
        wave, times = (a.copy().pick("${ch(p.channel)}").data - b.copy().pick("${ch(p.channel)}").data)[0], a.times`;
  return `${erpcoreLoader(p.paradigm, p.subjects)}${REAL_REREF_PY}
SUBJECTS = [${p.subjects.join(', ')}]
for ref in ("published", "average", "Cz", "Fp1 + Fp2", "Oz", "CSD"):
    scores = []
    for s in SUBJECTS:
${measure}
        i0, i1 = (np.argmin(np.abs(times - t)) for t in (${w0 / 1000}, ${w1 / 1000}))  # nearest samples, as ERPLAB
        scores.append(wave[i0:i1 + 1].mean() * (1e2 if ref == "CSD" else 1e6))  # µV/cm² for the CSD
    scores = np.array(scores)
    print(f"{ref:10s} mean {scores.mean():7.2f}  SD {scores.std(ddof=1):6.2f}  d_z {scores.mean() / scores.std(ddof=1):5.2f}")
`;
}
