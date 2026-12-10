/**
 * MNE-Python code panels for preprocessing/pipeline-order.
 * multiverseCode() mirrors poMultiverse.ts: the same forks, computed on participant averages from
 * the authors' ERP CORE epochs (loader shared with the ERP pages).
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { ERPCORE_FILES } from '../../erp/code/erpcoreFiles';
import type { ErpcoreParadigm } from '../../../../lib/data/erpcore';
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';

interface PyForks {
  chans: string[];
  pairs?: [string, string][];
  base: [number, number][];
  win: [number, number];
  sign: 1 | -1;
}

const FORKS: Record<ErpcoreParadigm, PyForks> = {
  n170: { chans: ['PO8', 'P8', 'O2'], base: [[-200, 0], [-100, 0]], win: [110, 150], sign: -1 },
  mmn: { chans: ['FCz', 'Fz', 'Cz'], base: [[-200, 0], [-100, 0]], win: [125, 225], sign: -1 },
  n2pc: {
    chans: [],
    pairs: [['PO7', 'PO8'], ['P7', 'P8'], ['PO3', 'PO4']],
    base: [[-200, 0], [-100, 0]],
    win: [200, 275],
    sign: -1,
  },
  n400: { chans: ['CPz', 'Cz', 'Pz'], base: [[-200, 0], [-100, 0]], win: [300, 500], sign: -1 },
  p3: { chans: ['Pz', 'CPz', 'Cz'], base: [[-200, 0], [-100, 0]], win: [300, 600], sign: 1 },
  lrp: {
    chans: [],
    pairs: [['C3', 'C4'], ['FC3', 'FC4'], ['C5', 'C6']],
    base: [[-800, -600], [-700, -600], [-200, 0]],
    win: [-100, 0],
    sign: -1,
  },
  ern: { chans: ['FCz', 'Fz', 'Cz'], base: [[-400, -200], [-300, -200], [-200, 0]], win: [0, 100], sign: -1 },
};

const s = (ms: number) => String(ms / 1000);
const pair = ([a, b]: [number, number]) => `(${s(a)}, ${s(b)})`;

export function multiverseCode(py: ErpcorePythonParadigm, p: ErpcoreParadigm): string {
  const f = FORKS[p];
  const subjects = Object.keys(ERPCORE_FILES[py]).map(Number).sort((a, b) => a - b).slice(0, 3);
  const lat = !!f.pairs;
  const [w0, w1] = f.win;
  const elec = lat
    ? `[${f.pairs!.map(([a, b]) => `[("${a}", "${b}")]`).join(', ')}, [${f.pairs!.map(([a, b]) => `("${a}", "${b}")`).join(', ')}]]`
    : `[${f.chans.map((c) => `["${c}"]`).join(', ')}, [${f.chans.map((c) => `"${c}"`).join(', ')}]]`;
  const diff = lat
    ? `def difference_wave(subject, ref, elec):
    """Contralateral minus ipsilateral (bin 1 = left, bin 2 = right); the reference cancels."""
    left, right = (ev.get_data(picks=SCALP) * 1e6 for ev in evokeds[subject])
    ch = {name: i for i, name in enumerate(SCALP)}
    waves = [(left[ch[r]] + right[ch[l]]) / 2 - (left[ch[l]] + right[ch[r]]) / 2 for l, r in elec]
    return np.mean(waves, axis=0)`
    : `def difference_wave(subject, ref, elec):
    """Bin 1 minus bin 2 at the channel(s), optionally re-referenced to the scalp average."""
    a, b = (ev.get_data(picks=SCALP) * 1e6 for ev in evokeds[subject])
    d = a - b
    if ref == "average":
        d = d - d.mean(axis=0)  # same as set_eeg_reference("average") on both conditions
    return d[[SCALP.index(c) for c in elec]].mean(axis=0)`;
  return `${erpcoreLoader(py, subjects)}


# A small multiverse, with the same forks as the demo. Each participant average is the
# authors' processed data (0.1 Hz high-pass, ICA, artifact flags fixed); what varies is
# the low-pass, reference, baseline, channel(s), window and measure.
import itertools

from scipy import stats

PARADIGM = "${py}"
SUBJECTS = [${subjects.join(', ')}]  # add participants to get the demo's group statistics
SCALP = ["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
         "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2"]
evokeds = {s: [erpcore_average(PARADIGM, s, b) for b in (1, 2)] for s in SUBJECTS}
times = evokeds[SUBJECTS[0]][0].times
sfreq = evokeds[SUBJECTS[0]][0].info["sfreq"]

FORKS = dict(
    lp=[None, 30, 20, 15],  # low-pass (Hz); None = authors (no extra low-pass)
    ref=["orig", "average"],  # orig = authors' P9/P10 average
    base=[${f.base.map(pair).join(', ')}],
    elec=${elec},
    win=[${pair([w0, w1])}, ${pair([w0 - 50, w1 - 50])}, ${pair([w0 + 50, w1 + 50])}],
    measure=["mean", "peak"],
)
SIGN = ${f.sign}  # polarity of the component, for the peak measure


${diff}


def nearest(t):
    return int(np.argmin(np.abs(times - t)))


def window_mean(x, win):  # ERPLAB: nearest samples, both ends included
    return x[nearest(win[0]):nearest(win[1]) + 1].mean()


def score(x, base, win, measure):
    b = window_mean(x, base)
    if measure == "mean":
        return window_mean(x, win) - b
    seg = x[nearest(win[0]):nearest(win[1]) + 1]
    return SIGN * np.max(SIGN * seg) - b


results = []
for lp, ref, elec in itertools.product(FORKS["lp"], FORKS["ref"], FORKS["elec"]):
    waves = []
    for subject in SUBJECTS:
        d = difference_wave(subject, ref, elec)
        if lp is not None:  # MNE's default zero-phase FIR, padded as Evoked.filter does
            d = mne.filter.filter_data(d, sfreq, None, lp, pad="edge", verbose="error")
        waves.append(d)
    for base, win, measure in itertools.product(FORKS["base"], FORKS["win"], FORKS["measure"]):
        x = np.array([score(d, base, win, measure) for d in waves])
        t, p = stats.ttest_1samp(x, 0)
        results.append(dict(lp=lp, ref=ref, elec=elec, base=base, win=win, measure=measure,
                            mean=x.mean(), dz=x.mean() / x.std(ddof=1), p=p))

authors = results[0]  # first option of every fork
print(f"{len(results)} pipelines; authors' pipeline: {authors['mean']:.2f} µV, dz = {authors['dz']:.2f}")
dz = np.array([r["dz"] for r in results])
print(f"dz from {dz.min():.2f} to {dz.max():.2f}; p < .05 in {np.mean([r['p'] < .05 for r in results]):.0%}")
`;
}

const EVENTS_PY = `# Stimulus events from the annotations (codes 11-55; rare when both digits are equal),
# moved 26 ms later for the monitor delay, as the authors did
sfreq = raw.info["sfreq"]
ann = raw.annotations
code = np.array([int(d) if d.isdigit() else 0 for d in ann.description])
onset = np.round(ann.onset * 1024) / 1024  # events sit on samples of the 1024 Hz recording
sample = raw.first_samp + np.round((onset - raw.first_time) * sfreq).astype(int)
is_stim = (code >= 11) & (code <= 55)
stim = np.column_stack([sample[is_stim] + round(0.026 * sfreq), np.zeros(is_stim.sum(), int),
                        np.where(code[is_stim] % 11 == 0, 1, 2)])
EVENT_ID = dict(rare=1, frequent=2)


def p3(epochs):
    """Rare minus frequent, mean over the samples inside 300-600 ms (µV), and the wave."""
    d = (epochs["rare"].average().data[0] - epochs["frequent"].average().data[0]) * 1e6
    t = epochs.times
    return d[(t >= 0.3) & (t <= 0.6)].mean(), d`;

export function orderPairsCode(o: { swap: 'filter' | 'reference' | 'linear'; hp: number; src: 'line' | 'failure' }): string {
  const typ = ERPCORE_RAW_EXCERPTS.typical;
  const kw = `tmin=-0.2, tmax=0.8, picks=["Pz"], preload=True,
                    reject_by_annotation=False, verbose="error"`;
  if (o.swap === 'filter')
    return `${erpcoreRawLoader([typ.subject])}


raw = erpcore_excerpt(${typ.subject}, ${typ.tmin}, ${typ.tmax})  # the demo's 150 s at 256 Hz
raw.set_eeg_reference(["P9", "P10"], verbose="error")
${EVENTS_PY}


HP = ${o.hp}
# Order 1: filter the continuous recording, then epoch
filtered = raw.copy().filter(HP, 30.0, picks=["Pz"], verbose="error")
epochs_1 = mne.Epochs(filtered, stim, EVENT_ID, baseline=(-0.2, 0.0), ${kw})
# Order 2: epoch, then filter each 1 s epoch (MNE warns that the filter is longer than the data)
epochs_2 = mne.Epochs(raw, stim, EVENT_ID, baseline=None, ${kw})
epochs_2.filter(HP, 30.0, verbose="error").apply_baseline((-0.2, 0.0), verbose="error")

(a, wave_1), (b, wave_2) = p3(epochs_1), p3(epochs_2)
print(f"rare - frequent, 300-600 ms: {a:.3f} µV filtering first, {b:.3f} µV epoching first")
print(f"largest difference between the two waves: {np.abs(wave_1 - wave_2).max():.3f} µV")
`;
  if (o.swap === 'linear')
    return `${erpcoreRawLoader([typ.subject])}


raw = erpcore_excerpt(${typ.subject}, ${typ.tmin}, ${typ.tmax})  # the demo's 150 s at 256 Hz
raw.set_eeg_reference(["P9", "P10"], verbose="error")
${EVENTS_PY}


epochs = mne.Epochs(raw, stim, EVENT_ID, baseline=None, ${kw})
# Order 1: low-pass each epoch, then baseline and average
e1 = epochs.copy().filter(None, 30.0, verbose="error").apply_baseline((-0.2, 0.0), verbose="error")
_, wave_1 = p3(e1)
# Order 2: baseline and average, then low-pass the average
e2 = epochs.copy().apply_baseline((-0.2, 0.0), verbose="error")
diff = mne.combine_evoked([e2["rare"].average(), e2["frequent"].average()], weights=[1, -1])
wave_2 = diff.filter(None, 30.0, verbose="error").apply_baseline((-0.2, 0.0), verbose="error").data[0] * 1e6
print(f"largest difference between the two orders: {np.abs(wave_1 - wave_2).max():.1e} µV")
`;
  const line = o.src === 'line';
  const ex = line ? ERPCORE_RAW_EXCERPTS.badchan : { subject: 35, tmin: 205, tmax: 235 };
  const bad = line ? '["F3", "C4"]' : '["PO3"]';
  const show = line ? 'Cz' : 'Oz';
  const measure = line
    ? `def measure(x):  # line noise: RMS of the 55-65 Hz band (µV)
    return np.sqrt(np.mean(mne.filter.filter_data(x, raw.info["sfreq"], 55.0, 65.0, verbose="error") ** 2))`
    : `def measure(x):  # standard deviation (µV)
    return x.std(ddof=1)`;
  return `${erpcoreRawLoader([ex.subject])}


raw = erpcore_excerpt(${ex.subject}, ${ex.tmin}, ${ex.tmax})  # the demo's ${ex.tmax - ex.tmin} s at 256 Hz, unfiltered
BAD = ${bad}  # the authors interpolated ${line ? 'both' : 'PO3 (and O1)'}
scalp = mne.pick_types(raw.info, eeg=True)
good = [raw.ch_names[i] for i in scalp if raw.ch_names[i] not in BAD]

marked = raw.copy()
marked.info["bads"] = BAD  # MNE leaves channels marked bad out of the average reference
refs = {
    "P9/P10": raw.copy().set_eeg_reference(["P9", "P10"], verbose="error"),
    # average reference first, bad channels included (they are dropped only afterwards)
    "average incl. bad": raw.copy().set_eeg_reference("average", verbose="error"),
    # bad channels marked first, then the average of the others
    "bad removed first": marked.set_eeg_reference("average", verbose="error"),
}


${measure}


for name, r in refs.items():
    x = r.get_data(picks=good) * 1e6
    at = measure(x[good.index("${show}")])
    med = np.median([measure(row) for row in x])
    print(f"{name:>18}: ${show} {at:.3f} µV, median over the {len(good)} good channels {med:.3f} µV")
`;
}
