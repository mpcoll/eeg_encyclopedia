/**
 * MNE-Python code for the demos on the analysis/erp-components page, built from each demo's
 * current controls.
 */
import type { Component } from '../ecShared';
import { erpcoreLoader, type ErpcorePythonParadigm } from './erpcore';
import { ERPCORE_FILES } from './erpcoreFiles';

/** Number formatting for Python literals: always a float, trailing zeros removed. */
const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

const compLines = (cs: Component[]) =>
  cs.map((c) => `    ("${c.name}", ${num(c.lat / 1000)}, ${num(c.sd / 1000)}, ${num(c.amp, 2)}),`).join('\n');

/** ECSuperposition: two simulated conditions built from Gaussian components, peaks measured with get_peak. */
export function superpositionCode(a: Component[], b: Component[]): string {
  return `import numpy as np
import mne

sfreq = 500.0
times = np.arange(-0.1, 0.8 + 1 / sfreq, 1 / sfreq)
info = mne.create_info(["Pz"], sfreq, ch_types="eeg")

def erp(components):
    """Sum of Gaussian components: (name, peak latency s, width SD s, amplitude µV)."""
    y = sum(amp * np.exp(-0.5 * ((times - lat) / sd) ** 2) for _, lat, sd, amp in components)
    return mne.EvokedArray(y[np.newaxis] * 1e-6, info, tmin=times[0])  # MNE works in volts

cond_a = erp([
${compLines(a)}
])
cond_b = erp([
${compLines(b)}
])

for name, ev in [("A", cond_a), ("B", cond_b)]:
    _, lat_p2, amp_p2 = ev.get_peak(tmin=0.15, tmax=0.25, mode="pos", return_amplitude=True)
    _, lat_p3, amp_p3 = ev.get_peak(tmin=0.3, tmax=0.6, mode="pos", return_amplitude=True)
    print(f"{name}: P2 peak {lat_p2 * 1e3:.0f} ms, {amp_p2 * 1e6:.1f} µV; "
          f"P3 peak {lat_p3 * 1e3:.0f} ms, {amp_p3 * 1e6:.1f} µV")

mne.viz.plot_compare_evokeds({"A": cond_a, "B": cond_b}, picks="Pz", show_sensors=False)
`;
}

/** ECClassicSutton: simulated certain vs uncertain averages, P3 mean amplitude. */
export function suttonCode(p: { prob: number; nTrials: number; noise: number; p3Max: number; seed: number }): string {
  return `import numpy as np
import mne

# Simulated, in the spirit of Sutton et al. (1965): the same click, presented when the
# participant knows it is coming (certain) or when it was only one of the possible stimuli.
rng = np.random.default_rng(${p.seed})
sfreq = 250.0
times = np.arange(-0.1, 0.7, 1 / sfreq)
info = mne.create_info(["Cz"], sfreq, ch_types="eeg")

def gauss(lat, sd, amp):
    return amp * np.exp(-0.5 * ((times - lat) / sd) ** 2)

sensory = gauss(0.1, 0.02, -5.0) + gauss(0.18, 0.03, 4.0)  # N1 and P2: the same in both conditions
p_stim = ${num(p.prob, 2)}  # probability of the stimulus that was presented, when uncertain
p3_amp = {"certain": 0.0, "uncertain": ${num(p.p3Max, 1)} * (1 - p_stim)}  # assumed: P3 grows with improbability

evokeds = {}
for cond, amp in p3_amp.items():
    trials = sensory + gauss(0.32, 0.07, amp) + rng.normal(0, ${num(p.noise, 1)}, (${p.nTrials}, times.size))
    epochs = mne.EpochsArray(trials[:, np.newaxis] * 1e-6, info, tmin=times[0])
    evokeds[cond] = epochs.average()
    n1 = evokeds[cond].copy().crop(0.08, 0.12).data.mean() * 1e6
    p3 = evokeds[cond].copy().crop(0.25, 0.4).data.mean() * 1e6
    print(f"{cond}: N1 {n1:.1f} µV (80-120 ms), P3 {p3:.1f} µV (250-400 ms)")

mne.viz.plot_compare_evokeds(evokeds, picks="Cz", show_sensors=False)
`;
}

/** ECAtlas: grand averages, difference wave, window mean and a scalp map, from the authors' ERP CORE epochs. */
const ATLAS: Record<string, { py: ErpcorePythonParadigm; conds: [string, string]; chan: string; win: [number, number]; lateral: boolean }> = {
  n170: { py: 'N170', conds: ['faces', 'cars'], chan: 'PO8', win: [110, 150], lateral: false },
  mmn: { py: 'MMN', conds: ['deviants', 'standards'], chan: 'FCz', win: [125, 225], lateral: false },
  n2pc: { py: 'N2pc', conds: ['target_left', 'target_right'], chan: 'PO7/PO8', win: [200, 275], lateral: true },
  n400: { py: 'N400', conds: ['unrelated', 'related'], chan: 'CPz', win: [300, 500], lateral: false },
  p3: { py: 'P3', conds: ['rare', 'frequent'], chan: 'Pz', win: [300, 600], lateral: false },
  lrp: { py: 'LRP', conds: ['left_response', 'right_response'], chan: 'C3/C4', win: [-100, 0], lateral: true },
  ern: { py: 'ERN', conds: ['incorrect', 'correct'], chan: 'FCz', win: [0, 100], lateral: false },
};

export function atlasCode(paradigm: string, mapMs: number): string {
  const a = ATLAS[paradigm];
  const subjects = Object.keys(ERPCORE_FILES[a.py]).map(Number).sort((x, y) => x - y).slice(0, 5);
  const [w0, w1] = a.win;
  const measure = a.lateral
    ? `left, right = "${a.chan.split('/')[0]}", "${a.chan.split('/')[1]}"
d0, d1 = (ga["${a.conds[0]}"], ga["${a.conds[1]}"])
ch = lambda ev, name: ev.copy().pick(name).data[0]
contra = (ch(d0, right) + ch(d1, left)) / 2  # electrode opposite the target / response hand
ipsi = (ch(d0, left) + ch(d1, right)) / 2
diff = contra - ipsi
times = d0.times`
    : `diff_ev = mne.combine_evoked([ga["${a.conds[0]}"], ga["${a.conds[1]}"]], weights=[1, -1])
diff = diff_ev.copy().pick("${a.chan}").data[0]
times = diff_ev.times`;
  const map = a.lateral
    ? `# Scalp map of ${a.conds[0]} minus ${a.conds[1]}: the component appears over one hemisphere, mirrored over the other
mne.combine_evoked([d0, d1], weights=[1, -1]).plot_topomap(times=[${num(mapMs / 1000)}], average=0.02)`
    : `diff_ev.plot_topomap(times=[${num(mapMs / 1000)}], average=0.02)`;
  return `${erpcoreLoader(a.py, subjects)}

# Grand averages over the first ${subjects.length} included participants (use all included ones for the full ERP CORE
# grand average; each participant is a separate download of about 8 MB)
SUBJECTS = [${subjects.join(', ')}]
ga = {cond: mne.grand_average([erpcore_average("${a.py}", s, erplab_bin) for s in SUBJECTS])
      for erplab_bin, cond in [(1, "${a.conds[0]}"), (2, "${a.conds[1]}")]}

${measure}
win = (times >= ${num(w0 / 1000)} - 1e-9) & (times <= ${num(w1 / 1000)} + 1e-9)  # ERP CORE window, ${w0} to ${w1} ms
print(f"${a.py} at ${a.chan}: mean of the difference {diff[win].mean() * 1e6:.2f} µV")

${map}
`;
}
