/**
 * MNE-Python code for the demos of the visualization page, built from each demo's controls.
 * ERP CORE data are loaded with the shared loader (src/components/demos/erp/code/erpcore.ts).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import { fsaverageForwardPy, pyList } from '../../source/code/sourceModel';
import { N170_CHANNELS, N170_SUBJECTS } from '../../source/code/sourceAnalysisPy';
import { EEGBCI_SCRIPT, EEGBCI_SOURCE } from '../../tf/code/morlet';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** Grand averages of two ERPLAB bins over the given participants. */
function grandAverages(paradigm: 'N170' | 'P3' | 'N400' | 'MMN', subjects: number[], c1: string, c2: string): string {
  return `${erpcoreLoader(paradigm, subjects)}
subjects = [${subjects.join(', ')}]
# ERPLAB bin 1 = ${c1}, bin 2 = ${c2}
ev1 = [erpcore_average("${paradigm}", s, 1) for s in subjects]
ev2 = [erpcore_average("${paradigm}", s, 2) for s in subjects]
ga1 = mne.grand_average(ev1)
ga2 = mne.grand_average(ev2)
diff = mne.combine_evoked([ga1, ga2], weights=[1, -1])  # ${c1} − ${c2}
`;
}

export function colormapCode(p: { subjects: number[]; map: string; centred: boolean }): string {
  const cmap = p.map === 'jet' ? 'jet' : p.map === 'viridis' ? 'viridis' : 'RdBu_r';
  return `${grandAverages('N170', p.subjects, 'faces', 'cars')}
# Mean over 110-150 ms, one map
data = diff.copy().crop(0.110, 0.150).data.mean(axis=1)
${p.centred ? 'vlim = (-np.abs(data).max(), np.abs(data).max())  # MNE\'s default for EEG: symmetric around 0' : 'vlim = (data.min(), data.max())  # not centred: 0 µV no longer sits in the middle of the map'}
fig, ax = plt.subplots()
im, _ = mne.viz.plot_topomap(data, diff.info, cmap="${cmap}", vlim=vlim, axes=ax, show=False)
fig.colorbar(im, ax=ax, label="µV")

# How the map looks in greyscale or to colour-blind readers: colorspacious (Machado et al., 2009)
from colorspacious import cspace_convert
rgb = plt.get_cmap("${cmap}")(np.linspace(0, 1, 256))[:, :3]
lightness = cspace_convert(rgb, "sRGB1", "CIELab")[:, 0]  # should rise (or fall) monotonically
deut = cspace_convert(rgb, {"name": "sRGB1+CVD", "cvd_type": "deuteranomaly", "severity": 100}, "sRGB1")
`.replace('import mne\n', 'import matplotlib.pyplot as plt\nimport mne\n');
}

export function topoCode(p: {
  paradigm: string;
  subjects: number[];
  wave: 'diff' | 'c1' | 'c2';
  c1: string;
  c2: string;
  t0: number;
  t1: number;
  extent: 'local' | 'head' | 'box';
  show: 'spline' | 'nearest' | 'dots';
  montage: 'all' | '1020';
  ref: 'provided' | 'average' | 'Cz';
  limits: 'map' | 'epoch';
  vmax: number;
  contours: boolean;
}): string {
  const ev = p.wave === 'diff' ? 'diff' : p.wave === 'c1' ? 'ga1' : 'ga2';
  const lines: string[] = [grandAverages(p.paradigm as 'N170', p.subjects, p.c1.toLowerCase(), p.c2.toLowerCase())];
  lines.push(`evoked = ${ev}.copy()`);
  if (p.montage === '1020')
    lines.push(`evoked.pick(["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "C3", "Cz", "C4", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"])`);
  if (p.ref === 'average') lines.push('evoked.set_eeg_reference("average")');
  if (p.ref === 'Cz') lines.push('evoked.set_eeg_reference(["Cz"])');
  lines.push('');
  lines.push('# Butterfly plot with the global field power, and maps at chosen times');
  lines.push('evoked.plot(gfp=True, spatial_colors=True)');
  lines.push(`evoked.plot_joint(times=[${num((p.t0 + p.t1) / 2)}])`);
  lines.push('');
  const avgWin = p.t1 - p.t0 > 1e-6 ? `, average=${num(p.t1 - p.t0)}` : '';
  const interp = p.show === 'nearest' ? ', image_interp="nearest"' : '';
  const sensors = p.show === 'dots' ? '\n# Electrodes only: plot the values as coloured markers instead of an interpolated map' : '';
  const vlim = p.limits === 'map' ? '' : `, vlim=(-${num(p.vmax, 2)}, ${num(p.vmax, 2)})`;
  lines.push(`# One map: the mean over ${Math.round(p.t0 * 1000)} to ${Math.round(p.t1 * 1000)} ms${sensors}`);
  lines.push(
    `evoked.plot_topomap(times=${num((p.t0 + p.t1) / 2)}${avgWin}, extrapolate="${p.extent}"${interp}, contours=${p.contours ? 6 : 0}, cmap="RdBu_r"${vlim})${p.limits === 'map' ? '' : '  # µV: ± max over the epoch'}`,
  );
  lines.push('# MNE interpolates in the 2-D projection (image_interp="cubic", Clough-Tocher) and sets the added');
  lines.push('# extrapolation points to the mean of their neighbours (border="mean"); the demo uses spherical');
  lines.push('# splines, so the map between and beyond the electrodes differs slightly.');
  return lines.join('\n') + '\n';
}

export function uncertaintyCode(p: { subjects: number[]; band: string; negUp: boolean }): string {
  const ci = p.band === 'between' ? 'ci=0.95' : p.band === 'within' ? 'ci=within_ci' : 'ci=False';
  return `${erpcoreLoader('N170', p.subjects)}
from scipy import stats

subjects = [${p.subjects.join(', ')}]
faces = [erpcore_average("N170", s, 1) for s in subjects]
cars = [erpcore_average("N170", s, 2) for s in subjects]


def within_ci(x, n_conditions=2):
    """Cousineau-Morey interval for data already normalized (see below)."""
    n = x.shape[0]
    half = stats.t.ppf(0.975, n - 1) * x.std(axis=0, ddof=1) / np.sqrt(n)
    half *= np.sqrt(n_conditions / (n_conditions - 1))
    m = x.mean(axis=0)
    return np.array([m - half, m + half])


evokeds = {"Faces": faces, "Cars": cars}
${
  p.band === 'within'
    ? `# Within-participant intervals: remove each participant's mean over conditions, add the grand mean
norm = {"Faces": [], "Cars": []}
for f, c in zip(faces, cars):
    subj_mean = (f.data + c.data) / 2
    grand = (mne.grand_average(faces).data + mne.grand_average(cars).data) / 2
    for name, ev in (("Faces", f), ("Cars", c)):
        e = ev.copy()
        e.data = ev.data - subj_mean + grand
        norm[name].append(e)
evokeds = norm
`
    : p.band === 'subjects'
      ? '# Every participant: plot the individual evokeds as thin lines, e.g. with matplotlib\n'
      : ''
}
# Between-participant 95% bands (ci=0.95) are bootstrapped by MNE; the demo uses t intervals.
mne.viz.plot_compare_evokeds(evokeds, picks="PO8", ${ci}, invert_y=${p.negUp ? 'True' : 'False'},
                             colors={"Faces": "C1", "Cars": "C0"})

# The difference wave with its own interval (the one to look at for the effect)
diffs = [mne.combine_evoked([f, c], weights=[1, -1]) for f, c in zip(faces, cars)]
mne.viz.plot_compare_evokeds({"Faces - cars": diffs}, picks="PO8", ci=0.95, invert_y=${p.negUp ? 'True' : 'False'})
`;
}

export function erpImageCode(p: { cond: 'rare' | 'frequent'; order: 'recording' | 'rt'; sigma: number }): string {
  const bin = p.cond === 'rare' ? 1 : 2;
  return `${erpcoreLoader('P3', [13])}
# One participant (13); the demo pools the accepted trials of every participant.
epochs, bins, flagged = load_erpcore("P3", 13)
keep = np.flatnonzero(np.array([${bin} in b for b in bins]) & ~flagged)  # bin ${bin} = ${p.cond}
ep = epochs[keep].apply_baseline((-0.2, 0))

# Response time of each epoch: the first event after the stimulus in the EEGLAB epoch structure
# (ms; NaN when the response fell after the end of the epoch)
eeg = loadmat(Path(pooch.os_cache("erpcore")) / (FILES["P3", 13][0] + ".set"),
              squeeze_me=True, struct_as_record=False)["EEG"]
rts = []
for e in eeg.epoch:
    lat = np.atleast_1d(e.eventlatency).astype(float)
    later = lat[lat > 0]
    rts.append(later[0] / 1000 if later.size else np.nan)
rt = np.array(rts)[keep]
${p.order === 'rt' ? 'order = np.argsort(rt)                 # fastest first (NaN last)\n' : 'order = None                           # recording order\n'}mne.viz.plot_epochs_image(ep, picks="Pz", order=order, sigma=${p.sigma}, overlay_times=${p.order === 'rt' ? 'rt' : 'None'},
                          vmin=-30, vmax=30, cmap="RdBu_r")
`;
}

export function tfMaskCode(p: { unit: 'db' | 'percent' | 'zscore'; display: string; thresh: string; limits: string; nTrials: string }): string {
  const mode = p.unit === 'db' ? 'logratio' : p.unit === 'percent' ? 'percent' : 'zscore';
  const style = p.display === 'mask' ? 'mask_style="mask", mask_alpha=0.25' : p.display === 'outline' ? 'mask_style="contour"' : '';
  const alpha = p.thresh === '05' ? '0.05' : p.thresh === '001' ? '0.001' : '0.05 / p.size   # Bonferroni over the pixels shown';
  const pick = p.nTrials === 'all' ? '' : `[:${p.nTrials}]`;
  return `import numpy as np
from scipy import stats

# epochs: PhysioNet EEG Motor Movement/Imagery Dataset (${EEGBCI_SOURCE}), loaded with
# mne.datasets.eegbci and epoched around the cues (tmin=-2.5, tmax=7.0) as in ${EEGBCI_SCRIPT}
freqs = np.geomspace(4, 35, 24)
n_cycles = np.maximum(3, freqs / 2)
power = epochs["right"]${pick}.compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, picks="C3",
                                          average=False, decim=4)${pick ? `  # trials are stored participant by participant` : ''}

# Per-pixel test across trials: each trial's change in dB from its own baseline mean
base = power.copy().crop(-1.5, -0.5).data.mean(axis=-1, keepdims=True)
dB = 10 * np.log10(power.data / base)[:, 0]               # trials x freqs x times
t, p = stats.ttest_1samp(dB, 0, axis=0)                   # freqs x times

# Baseline-correct the average before cropping (the baseline lies outside the window shown)
avg = power.average()
avg.apply_baseline((-1.5, -0.5), mode="${mode}")${p.unit === 'db' ? '\navg.data *= 10                                  # logratio is log10: x 10 for dB' : p.unit === 'percent' ? '\navg.data *= 100                                 # percent mode returns fractions' : ''}
view = (avg.times >= -1.0) & (avg.times <= 5.5)
avg.crop(-1.0, 5.5)
p = p[:, view]
mask = p < ${alpha}                                    # same shape as one channel: freqs x times
${p.limits === 'sym' ? 'lim = np.abs(avg.data).max()\nvlim = (-lim, lim)                               # 0 in the middle of RdBu_r' : 'vlim = (avg.data.min(), avg.data.max())          # 0 is no longer white'}
avg.plot(picks="C3", vlim=vlim, cmap="RdBu_r"${p.display === 'none' ? '' : `, mask=mask, ${style}`})
`;
}

/**
 * The demo's data in Python: every participant's faces - cars difference (28 channels, 256 Hz, µV), the
 * fsaverage forward model and operator options as the browser builds them, and the noise covariance of
 * the grand average from the baselines (as on the compare-inverse page). Defines fwd, info, D, times,
 * ch_names, noise_cov, depth, rank and subjects_dir.
 */
function n170EffectPy(): string {
  const fwdPy = fsaverageForwardPy('64').replace(/ch_names = \[[\s\S]*?\n\]/, `ch_names = ${pyList(N170_CHANNELS)}  # the 28 scalp channels`);
  return `${erpcoreLoader('N170', N170_SUBJECTS)}
# Example data, as in the demo: the ERP CORE N170 effect (faces - cars) of the 37 included participants
SUBJECTS = ${JSON.stringify(N170_SUBJECTS).replace(/,/g, ', ')}
diffs = [mne.combine_evoked([erpcore_average("N170", s, 1), erpcore_average("N170", s, 2)], weights=[1, -1])
         for s in SUBJECTS]
ch = ${pyList(N170_CHANNELS)}
D = np.array([d.copy().pick(ch).resample(256).data * 1e6 for d in diffs])  # µV, participants x channels x times
times = diffs[0].copy().resample(256).times
${fwdPy.replace(/^import mne\nimport numpy as np\n/, '')}fwd["sol"]["data"] = G  # the average-referenced forward, in µV per nA·m, as in the browser
info = mne.io.RawArray(np.zeros((len(ch_names), 1)), info).set_eeg_reference(projection=True).info
rank = {"eeg": len(ch_names) - 1}  # the average reference removes one dimension
depth = dict(exp=0.8, limit=10.0, allow_fixed_depth=True)  # depth weighting of the fixed forward
base = (times >= -0.2) & (times <= 0.0)
noise_cov = mne.Covariance(np.einsum("sct,sdt->cd", D[:, :, base], D[:, :, base]) / (base.sum() * len(D)) / len(D),
                           ch_names, bads=[], projs=[], nfree=1)  # noise of the grand average
`;
}

export function sourceThresholdCode(p: { thr: number; inflated: boolean }): string {
  const t = p.thr / 100;
  return `${n170EffectPy()}
# stc: dSPM estimate of the N170 effect on fsaverage, as on the source/compare-inverse page
evoked = mne.EvokedArray(D.mean(axis=0), mne.create_info(ch_names, 256.0, "eeg"), tmin=times[0], nave=1)
evoked.set_eeg_reference(projection=True)
inv = mne.minimum_norm.make_inverse_operator(info, fwd, noise_cov, loose=0.0, fixed=True, depth=depth, rank=rank)
stc = mne.minimum_norm.apply_inverse(evoked, inv, lambda2=1 / 9, method="dSPM")

stc_abs = abs(stc.copy().crop(0.110, 0.150).mean())
vmax = stc_abs.data.max()
# Values below the first limit are transparent (transparent=True): that limit is the threshold.
brain = stc_abs.plot(subject="fsaverage", subjects_dir=subjects_dir, surface="${p.inflated ? 'inflated' : 'pial'}",
                     hemi="split", views=["lateral", "ventral"], transparent=True,
                     clim=dict(kind="value", lims=[${num(t, 2)} * vmax, ${num((1 + t) / 2, 3)} * vmax, vmax]))

# Point-spread function of one source at the peak, through the same inverse operator
from mne.minimum_norm import make_inverse_resolution_matrix, get_point_spread
R = make_inverse_resolution_matrix(fwd, inv, method="dSPM", lambda2=1 / 9)
peak = np.argmax(stc_abs.data[:, 0])
psf = get_point_spread(R, fwd["src"], [peak], norm=True)
`;
}
