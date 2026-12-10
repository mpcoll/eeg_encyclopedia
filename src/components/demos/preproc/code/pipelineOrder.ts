/**
 * MNE-Python code panels for preprocessing/pipeline-order.
 * multiverseCode() mirrors poMultiverse.ts: the same forks, computed on participant averages from
 * the authors' ERP CORE epochs (loader shared with the ERP pages).
 */
import { erpcoreLoader, type ErpcorePythonParadigm } from '../../erp/code/erpcore';
import { ERPCORE_FILES } from '../../erp/code/erpcoreFiles';
import type { ErpcoreParadigm } from '../../../../lib/data/erpcore';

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
        if lp is not None:  # MNE's default zero-phase FIR, as Evoked.filter would apply it
            d = mne.filter.filter_data(d, sfreq, None, lp, verbose="error")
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
