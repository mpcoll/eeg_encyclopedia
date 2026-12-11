/**
 * MNE-Python code for the demo panels of preprocessing/referencing and compare-references.
 * Every snippet was run with MNE 1.13 (see data/scripts and the page reports).
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { erpcoreRawLoader } from './erpcoreRaw';
import { scalpOf, type ChannelSet, type Scenario, type Scheme } from '../rfSim';
import { CN_SENSOR2, CN_SIGMA2, FAR_CM } from '../rfConstants';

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

const BACKGROUND_PY = `
# Background: 400 directions spread evenly over the sphere (Fibonacci lattice), upper head only;
# one radial dipole 1.5 cm below the scalp in each, independent, variance 1 (nA·m)²
k = np.arange(400)
z = 1 - 2 * (k + 0.5) / 400
dirs = np.c_[np.sqrt(1 - z**2) * np.cos(np.pi * (3 - np.sqrt(5)) * k),
             np.sqrt(1 - z**2) * np.sin(np.pi * (3 - np.sqrt(5)) * k), z][z >= -0.35]
pos = (HEAD_R - 0.015) * dirs
dip = mne.Dipole(np.zeros(len(pos)), pos, np.full(len(pos), 1e-9), dirs, np.full(len(pos), 100.0))
fwd_bg, _ = mne.make_forward_dipole(dip, sphere, info)
L = fwd_bg["sol"]["data"] * 1e-9  # V per source of 1 nA·m: one column per source
SIGMA2, SENSOR2 = ${CN_SIGMA2}, ${CN_SENSOR2} * 1e-12  # source variance (nA·m)², sensor noise (V²)


def covariance(scheme, fwd=None):
    """Channel covariance under a scheme: re-reference the lead field and the sensor noise like data."""
    as_data = lambda X: mne.EvokedArray(X, info.copy())
    ML = rereference(as_data(L), scheme, fwd)
    MI = rereference(as_data(np.eye(len(names))), scheme, fwd)
    C = SIGMA2 * ML.data @ ML.data.T + SENSOR2 * MI.data @ MI.data.T
    return C, ML.ch_names
`;

/** Correlations produced by the reference alone (connectivity demo). */
export function connectivityCode(scheme: Scheme, seed: string): string {
  const py: Record<string, string> = { infinity: 'infinity', cz: 'Cz', mastoids: 'linked mastoids', average: 'average', rest: 'REST', csd: 'CSD' };
  return `${simPreamble('64')}${REREF_PY}${BACKGROUND_PY}
fwd = rest_forward("four-shell")
far = {}
for scheme in ("infinity", "Cz", "linked mastoids", "average", "REST", "CSD"):
    C, ch = covariance(scheme, fwd)
    sd = np.sqrt(np.diag(C))
    ok = sd > 1e-9 * sd.max()  # Cz is flat under the Cz reference: left out
    sd[~ok] = np.inf
    R = C / np.outer(sd, sd)
    idx = [i for i, n in enumerate(ch) if n in SCALP and ok[i]]
    U = np.array([u[ch[i]] for i in idx])
    dist = 100 * HEAD_R * np.linalg.norm(U[:, None] - U[None], axis=2)  # cm
    iu = np.triu_indices(len(idx), 1)
    r, dd = R[np.ix_(idx, idx)][iu], dist[iu]
    far[scheme] = np.abs(r[dd >= ${FAR_CM}]).mean()
    print(f"{scheme:16s} mean |r| of pairs >= ${FAR_CM} cm apart: {far[scheme]:.2f}")
    if scheme == "${py[scheme]}":
        s = ch.index("${seed}")
        others = [i for i in idx if i != s and 100 * HEAD_R * np.linalg.norm(u[ch[i]] - u["${seed}"]) >= ${FAR_CM}]
        print(f"  ${seed} with electrodes >= ${FAR_CM} cm away: mean r {R[s, others].mean():+.2f}")
`;
}

/** Compare page: one source under every scheme, with background activity (arena). */
export function arenaCode(p: { scenario: Scenario; set: ChannelSet }): string {
  return `${simPreamble(p.set)}
${SCENARIO_PY[p.scenario]}${REREF_PY}${BACKGROUND_PY}
v_inf = potentials(DIPOLES)
evoked = mne.EvokedArray(v_inf[:, None] * 1e-6, info)
fwd = rest_forward("four-shell")
truth = v_inf[[names.index(n) for n in SCALP]]
print(f"{'scheme':16s} {'at ' + TARGET:>9s} {'SNR':>5s} {'error':>6s} {'shape r':>8s} {'far |r|':>8s}")
for scheme in ("infinity", "Cz", "linked mastoids", "nose", "average", "REST", "CSD"):
    e = rereference(evoked, scheme, fwd)
    C, ch = covariance(scheme, fwd)
    scale = 1e2 if scheme == "CSD" else 1e6  # µV/cm² or µV
    v = e.copy().pick(SCALP).data[:, 0] * 1e6
    t = ch.index(TARGET)
    amp = e.data[e.ch_names.index(TARGET), 0] * scale
    noise = np.sqrt(C[t, t])  # SD of the background at the target (zero at the reference site itself)
    snr = f"{abs(e.data[e.ch_names.index(TARGET), 0]) / noise:5.2f}" if noise > 0 else "  n/a"
    err = f"{100 * np.linalg.norm(v - truth) / np.linalg.norm(truth):5.0f}%" if scheme != "CSD" else "   n/a"
    shape = np.corrcoef(v, truth)[0, 1]
    sd = np.sqrt(np.diag(C))
    ok = sd > 1e-9 * sd.max()
    sd[~ok] = np.inf
    R = C / np.outer(sd, sd)
    idx = [i for i, n in enumerate(ch) if n in SCALP and ok[i]]
    U = np.array([u[ch[i]] for i in idx])
    iu = np.triu_indices(len(idx), 1)
    far = np.abs(R[np.ix_(idx, idx)][iu][(100 * HEAD_R * np.linalg.norm(U[:, None] - U[None], axis=2))[iu] >= ${FAR_CM}]).mean()
    print(f"{scheme:16s} {amp:9.2f} {snr} {err} {shape:8.3f} {far:8.2f}")
`;
}

/** Compare page classic: alpha asymmetry under four references (in the spirit of Hagemann et al., 2001). */
export function hagemannCode(p: { frontalRatio: number; centralRatio: number; nSubjects: number; seed: number }): string {
  return `${simPreamble('32')}${REREF_PY}${BACKGROUND_PY}
# Alpha sources: radial dipoles under PO3/PO4 (3 cm deep), C3/C4 and F3/F4 (2.5 cm deep), 10 nA·m at power 1
SOURCES = [under(n, 0.03 if n.startswith("PO") else 0.025, 10) for n in ("PO3", "PO4", "C3", "C4", "F3", "F4")]
SCHEMES = ("Cz", "linked mastoids", "average", "CSD")
pick = ["F3", "F4", "P3", "P4"]
G_src = np.array([potentials([src]) for src in SOURCES]).T * 1e-6  # channels x sources, V
field, bg, noise = {}, {}, {}
for scheme in SCHEMES:
    e = rereference(mne.EvokedArray(G_src, info.copy()), scheme)
    field[scheme] = e.copy().pick(pick).data * 1e6  # µV (or µV/m² for the CSD) per source
    # background power at each channel: re-referenced background lead field and sensor noise
    ML = rereference(mne.EvokedArray(L, info.copy()), scheme).pick(pick).data * 1e6
    MI = rereference(mne.EvokedArray(np.eye(len(names)), info.copy()), scheme).pick(pick).data
    bg[scheme], noise[scheme] = (ML**2).sum(1), (MI**2).sum(1)


def mulberry32(seed):
    """The demo's random-number generator, so that the same seed gives the same participants."""
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rand


def gaussian(rand):
    spare = []

    def g():
        if spare:
            return spare.pop()
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        r = np.sqrt(-2 * np.log(u))
        spare.append(r * np.sin(2 * np.pi * v))
        return r * np.cos(2 * np.pi * v)

    return g


FRONTAL_RATIO, CENTRAL_RATIO, N, SEED = ${p.frontalRatio}, ${p.centralRatio}, ${p.nSubjects}, ${p.seed}
g = gaussian(mulberry32(SEED))
asym = {s: {"frontal": [], "posterior": []} for s in SCHEMES}
true_frontal = []
for _ in range(N):
    post = 0.5 * g(); a_post = 0.3 * g()  # log power of each source pair and its asymmetry
    cent = post + np.log(CENTRAL_RATIO) + 0.5 * g(); a_cent = 0.3 * g()
    front = post + np.log(FRONTAL_RATIO) + 0.3 * g(); a_front = 0.3 * g()
    bg_pow = 0.02 * np.exp(0.3 * g())
    pw = np.exp([post - a_post / 2, post + a_post / 2, cent - a_cent / 2, cent + a_cent / 2,
                 front - a_front / 2, front + a_front / 2])
    true_frontal.append(a_front)
    for s in SCHEMES:
        power = (field[s] ** 2) @ pw + bg_pow * bg[s] + 0.25 * noise[s]  # F3, F4, P3, P4 (independent sources add)
        asym[s]["frontal"].append(np.log(power[1]) - np.log(power[0]))  # ln F4 - ln F3
        asym[s]["posterior"].append(np.log(power[3]) - np.log(power[2]))  # ln P4 - ln P3
for region in ("frontal", "posterior"):
    print(region, "asymmetry: correlation between references")
    print(np.round(np.corrcoef([asym[s][region] for s in SCHEMES]), 2))
print("frontal, correlation with the true asymmetry:",
      {s: round(float(np.corrcoef(asym[s]["frontal"], true_frontal)[0, 1]), 2) for s in SCHEMES})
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
i0, i1 = (np.argmin(np.abs(d.times - t)) for t in (0.110, 0.150))  # nearest samples, as ERPLAB
for ch in ("PO8", "Cz"):
    print(f"faces - cars at {ch}, 110-150 ms: {d.copy().pick(ch).data[0, i0:i1 + 1].mean() * scale:.3f} {unit}")
k = np.argmin(np.abs(d.times - ${(mapMs / 1000).toFixed(3)}))  # the sample nearest to the map latency
print(f"map vs as published: r = {np.corrcoef(d.data[:, k], diff.data[:, k])[0, 1]:.3f}")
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

/* ---------------- raw recording with bad channels (compare page) ---------------- */

export function rawBadCode(p: { ref: 'none' | 'p9p10' | 'average' | 'cz' | 'csd'; bad: 'keep' | 'drop' | 'interpolate' }): string {
  const refLine: Record<string, string> = {
    none: '# no reference: every channel stays relative to the CMS/DRL circuit',
    p9p10: 'raw.set_eeg_reference(["P9", "P10"])',
    average: 'raw.set_eeg_reference("average")  # mean of the channels present',
    cz: 'raw.set_eeg_reference(["Cz"])',
    csd: `raw = mne.preprocessing.compute_current_source_density(raw, sphere=${CSD_SPHERE_PY})`,
  };
  const badLine: Record<string, string> = {
    keep: '# bad channels kept',
    drop: 'raw.drop_channels(["F3", "C4"])',
    interpolate: `raw.info["bads"] = ["F3", "C4"]
raw.interpolate_bads(origin=${CSD_SPHERE_PY.replace(', 0.095)', ')')})  # spherical splines, same centre as the demo`,
  };
  return `${erpcoreRawLoader([31])}
mne.set_log_level("error")
raw = erpcore_excerpt(31, 0.0, 150.0)  # participant 31: F3 and C4 carry heavy 60 Hz noise
raw.pick("eeg")
${badLine[p.bad]}
${refLine[p.ref]}
scale, unit = (1e2, "µV/cm²") if ${p.ref === 'csd' ? 'True' : 'False'} else (1e6, "µV")
spec = raw.compute_psd(method="welch", n_fft=2560)  # 10 s Hamming windows, no overlap
band = (spec.freqs >= 57) & (spec.freqs <= 63)
rms = np.sqrt(spec.get_data()[:, band].sum(axis=1) * (spec.freqs[1] - spec.freqs[0])) * scale
good = [i for i, ch in enumerate(raw.ch_names) if ch not in ("F3", "C4")${p.ref === 'cz' ? ' and ch != "Cz"' : ''}]
print("57-63 Hz RMS at Pz:", round(rms[raw.ch_names.index("Pz")], 3), unit)
print("median of the other channels:", round(float(np.median(rms[good])), 3), unit)
for ch in ("F3", "C4"):
    if ch in raw.ch_names:
        print(f"{ch}: {rms[raw.ch_names.index(ch)]:.2f} {unit}")
print("rank of the data:", np.linalg.matrix_rank(raw.get_data()), "of", len(raw.ch_names), "channels")
`;
}

/** Rank demo: three simulated channels with numpy, then the real recording with MNE (checked with
 * MNE 1.13.2 and python-picard 0.8; the browser uses the stored ICA of the same participant). */
export function rankCode(): string {
  return `${erpcoreRawLoader([13])}
mne.set_log_level("error")

# Three channels: rank = number of singular values above numpy's tolerance
rng = np.random.default_rng(3)
S = rng.standard_normal((3, 400)) * [[7], [7], [5]]       # three independent sources
A = np.array([[1.0, 0.6, -0.3], [0.7, -0.2, 0.9], [0.4, -1.0, 0.5]])
fz, cz, pz = A @ S
cases = {
    "independent": [fz, cz, pz],
    "average reference": [fz, cz, pz] - np.mean([fz, cz, pz], axis=0),
    "Cz interpolated": [fz, (fz + pz) / 2, pz],
    "Fz-Cz bridged": [fz, fz + 0.02 * fz.std() * rng.standard_normal(400), pz],
    "one IC removed": A[:, 1:] @ S[1:],
}
for name, x in cases.items():
    x = np.asarray(x)
    s = np.linalg.svd(x - x.mean(axis=1, keepdims=True), compute_uv=False)
    print(f"{name:18s} s/s1 = {np.array2string(s / s[0], precision=2)}  rank {np.linalg.matrix_rank(x)}")
# the bridged pair: rank 3, but the third singular value is about 1% of the first;
# np.linalg.matrix_rank(x, tol=0.05 * s[0]) calls it 2

# 30 channels of a real recording (ERP CORE participant 13, 150 s at 256 Hz)
raw = erpcore_excerpt(13, 140, 290).pick("eeg")  # as recorded: relative to CMS/DRL, no reference
avg = raw.copy().set_eeg_reference("average")
interp = raw.copy()
interp.info["bads"] = ["F7", "PO4"]  # pretend these two were bad
interp.interpolate_bads(reset_bads=True).set_eeg_reference("average")
ica = mne.preprocessing.ICA(n_components=None, method="picard", random_state=97,
                            fit_params=dict(ortho=False, extended=True))
ica.fit(avg.copy().filter(1.0, 100.0))
print("ICA components:", ica.n_components_)  # 29: with n_components=None, ICA stops at the rank
ica.exclude = [0, 1, 2]  # say three components were judged artifacts
clean = ica.apply(avg.copy())


def rank(inst):
    x = inst.get_data()
    return np.linalg.matrix_rank(x - x.mean(axis=1, keepdims=True))


for name, inst in [("as recorded", raw), ("P9/P10 reference", raw.copy().set_eeg_reference(["P9", "P10"])),
                   ("average reference", avg), ("2 interpolated + average", interp),
                   ("average + 3 ICs removed", clean)]:
    print(f"{name:26s} rank {rank(inst)}   mne.compute_rank {mne.compute_rank(inst, rank=None)['eeg']}")
# as recorded 30 30 · P9/P10 29 29 · average 29 29 · interpolated 27 27 · 3 ICs removed 26 27:
# ica.apply adds the ICA's mean back along the removed directions, a constant offset that
# compute_rank (which does not remove the mean) counts as one more dimension; high-pass or
# subtract each channel's mean first and it reports 26
print("ICA after interpolation:", mne.preprocessing.ICA(n_components=None, method="picard",
      random_state=97).fit(interp.copy().filter(1.0, 100.0)).n_components_)  # 27
`;
}

/** RFLaplacian: potentials and the one-dimensional CSD on the toy head's scalp arc. */
export function laplacianToyCode(p: { nElec: number; sepCm: number; depthCm: number; ref: 'infinity' | 'average' | 'left' }): string {
  const refLine = { infinity: 'v_ref = v  # relative to infinity', average: 'v_ref = v - v.mean()  # average reference', left: 'v_ref = v - v[0]  # left-edge electrode as the reference' }[p.ref];
  return `import mne
import numpy as np

mne.set_log_level("error")
R = 0.09  # scalp radius (m); four-shell sphere with MNE's default radii and conductivities
sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=R)
n_elec, sep_cm, depth = ${p.nElec}, ${p.sepCm.toFixed(1)}, ${(p.depthCm / 100).toFixed(4)}

# Electrodes evenly spaced on the scalp arc from -80 to 80 degrees, through the vertex
deg = np.deg2rad(np.linspace(-80, 80, n_elec))
el = R * np.c_[np.sin(deg), np.zeros(n_elec), np.cos(deg)]
names = [f"E{i}" for i in range(n_elec)]
info = mne.create_info(names, 1000.0, "eeg")
info.set_montage(mne.channels.make_dig_montage(dict(zip(names, el)), coord_frame="head"))

# Two radial dipoles of 10 nA.m, sep_cm apart along the scalp, at the chosen depth
th = np.array([-1, 1]) * sep_cm / 2 / 100 / R
u = np.c_[np.sin(th), np.zeros(2), np.cos(th)]
dip = mne.Dipole(np.zeros(2), u * (R - depth), np.full(2, 1e-9), u, np.ones(2))
fwd, _ = mne.make_forward_dipole(dip, sphere, info)
v = fwd["sol"]["data"] @ np.full(2, 10e-9) * 1e6  # uV
${refLine}

# CSD along the arc: minus the second difference between neighbours over the squared spacing.
# A constant (the reference) cancels; the two edge electrodes have no value.
h_cm = np.deg2rad(160) * R * 100 / (n_elec - 1)
csd = np.full(n_elec, np.nan)
csd[1:-1] = -(v_ref[:-2] - 2 * v_ref[1:-1] + v_ref[2:]) / h_cm**2  # uV/cm^2
print(f"spacing {h_cm:.2f} cm, peak potential {v_ref.max():.2f} uV, peak CSD {np.nanmax(csd):.3f} uV/cm^2")

# On a real cap, MNE estimates the surface Laplacian with spherical splines (Perrin et al., 1989):
# csd_inst = mne.preprocessing.compute_current_source_density(inst)  # V/m^2; lambda2=1e-5, order 4
`;
}
