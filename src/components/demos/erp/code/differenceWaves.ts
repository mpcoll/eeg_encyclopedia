/**
 * MNE-Python code for the demos on the analysis/difference-waves page. The demos are simulated;
 * each snippet applies the same computation to example epochs (ERP CORE participant 1, or simulated
 * epochs for the CDA), which the reader can replace with their own mne.Epochs.
 */
import { erpcoreLoader } from './erpcore';

const num = (v: number, d = 3) => {
  const s = v.toFixed(d).replace(/\.?0+$/, '');
  return s.includes('.') ? s : `${s}.0`;
};

/** DWSubtraction: A − B, its mean amplitude in a window, and baseline noise of each average. */
export function subtractionCode(p: { win: [number, number] }): string {
  return `${erpcoreLoader('MMN', [1])}

# Example data: ERP CORE participant 1, passive auditory oddball (ERPLAB bins 1 = deviants, 2 = standards).
# With your own data: an mne.Epochs with two conditions, e.g. "deviant" and "standard"
epochs, bins, flagged = load_erpcore("MMN", 1)
epochs.events[:, 2] = [1 if 1 in b else 2 for b in bins]
epochs.event_id = dict(deviant=1, standard=2)
epochs = epochs[np.flatnonzero(~flagged)].apply_baseline(BASELINE["MMN"])  # flagged epochs left out

pick = "FCz"
evoked_a = epochs["deviant"].average()
evoked_b = epochs["standard"].average()

# The difference wave A - B. Pass the weights explicitly: weights="nave"
# would weight by trial counts and not give a difference.
diff = mne.combine_evoked([evoked_a, evoked_b], weights=[1, -1])

# Mean amplitude in a window chosen before looking at the data
win = (${num(p.win[0])}, ${num(p.win[1])})
mean_uv = diff.copy().crop(*win).get_data(picks=pick).mean() * 1e6
print(f"A - B, {win[0]}-{win[1]} s: {mean_uv:.2f} µV")

# Noise: SD over the baseline of each average and of the difference.
# For independent averages with equal noise, the difference is about sqrt(2) noisier.
for name, ev in [("A", evoked_a), ("B", evoked_b), ("A - B", diff)]:
    base = ev.copy().crop(None, 0.0).get_data(picks=pick)[0] * 1e6
    print(f"baseline SD, {name}: {base.std(ddof=1):.2f} µV")

diff.plot(picks=pick)
`;
}

/** DWLateralized: single subtraction vs the LRP double subtraction. */
export function lateralizedCode(p: { win: [number, number] }): string {
  return `${erpcoreLoader('LRP', [1])}

# Example data: ERP CORE participant 1, flankers task, epochs from -0.8 to 0.2 s around the button press
# (ERPLAB bins 1 = left-hand response, 2 = right-hand response).
# With your own data: response-locked mne.Epochs with "left" and "right" conditions for the responding hand
epochs, bins, flagged = load_erpcore("LRP", 1)
epochs.events[:, 2] = [1 if 1 in b else 2 for b in bins]
epochs.event_id = dict(left=1, right=2)
epochs = epochs[np.flatnonzero(~flagged)].apply_baseline(BASELINE["LRP"])  # flagged epochs left out

left = epochs["left"].average(picks=["C3", "C4"])
right = epochs["right"].average(picks=["C3", "C4"])


def uv(evoked, ch):
    return evoked.get_data(picks=ch)[0] * 1e6


# One hand only: includes any C3/C4 asymmetry that does not depend on the hand
single = uv(right, "C3") - uv(right, "C4")

# LRP: contralateral minus ipsilateral, averaged over the two hands
lrp = ((uv(right, "C3") - uv(right, "C4")) + (uv(left, "C4") - uv(left, "C3"))) / 2

times = right.times
w = (times >= ${num(p.win[0])}) & (times <= ${num(p.win[1])})
print(f"mean ${Math.round(p.win[0] * 1000)} to ${Math.round(p.win[1] * 1000)} ms: C3 - C4 (right hand) {single[w].mean():.2f} µV, "
      f"LRP {lrp[w].mean():.2f} µV")
`;
}

/** DWClassicCDA: contralateral − ipsilateral at PO7/PO8 by set size. */
export function cdaCode(p: { win: [number, number] }): string {
  return `import mne
import numpy as np

# Example data: simulated epochs at PO7 and PO8 (not a recording), 100 per cued side and set size:
# a contralateral negativity of -0.4 µV per item held from 0.3 s, for a capacity of 3 items, in 10 µV noise.
# With your own data: one participant's epochs, locked to the memory array, with tags for the cued
# hemifield and the set size, e.g. "left/2", "right/2", "left/4", "right/4"
rng = np.random.default_rng(0)
times = np.arange(-0.2, 1.2, 0.01)
event_id = {"left/2": 1, "right/2": 2, "left/4": 3, "right/4": 4}
data, codes = [], []
for tag, code in event_id.items():
    side, n_items = tag.split("/")
    x = rng.normal(0, 10, (100, 2, times.size))  # µV; channels PO7, PO8
    x[:, 1 if side == "left" else 0] += -0.4 * min(int(n_items), 3) * (times >= 0.3)
    data.append(x * 1e-6)
    codes += [code] * 100
events = np.c_[np.arange(len(codes)) * 200, np.zeros(len(codes), int), codes]
epochs = mne.EpochsArray(np.concatenate(data), mne.create_info(["PO7", "PO8"], 100.0, "eeg"),
                         events, tmin=times[0], event_id=event_id)

win = (${num(p.win[0])}, ${num(p.win[1])})


def cda(set_size):
    """Contralateral minus ipsilateral at PO7/PO8, averaged over cued sides (µV)."""
    left = epochs[f"left/{set_size}"].average(picks=["PO7", "PO8"])
    right = epochs[f"right/{set_size}"].average(picks=["PO7", "PO8"])
    contra = (right.get_data(picks="PO7")[0] + left.get_data(picks="PO8")[0]) / 2
    ipsi = (left.get_data(picks="PO7")[0] + right.get_data(picks="PO8")[0]) / 2
    wave = (contra - ipsi) * 1e6
    mask = (left.times >= win[0]) & (left.times <= win[1])
    return wave, wave[mask].mean()


amp = {n: cda(n)[1] for n in (2, 4)}
print(f"CDA 2 items: {amp[2]:.2f} µV, 4 items: {amp[4]:.2f} µV, "
      f"increase: {amp[2] - amp[4]:.2f} µV")
# Across participants, correlate this increase with capacity K from the
# behavioural change-detection task (K = set size x (hit rate - false-alarm rate)).
`;
}

export type DWParadigm = 'N2pc' | 'LRP' | 'MMN';

const REAL: Record<DWParadigm, { bins: string; win: [number, number]; body: string }> = {
  N2pc: {
    bins: '1 = target on the left, 2 = target on the right',
    win: [0.2, 0.275],
    body: `first = erpcore_average("N2pc", s, 1)  # left target
second = erpcore_average("N2pc", s, 2)  # right target
cond_a = (uv(second, "PO7") + uv(first, "PO8")) / 2  # contralateral to the target
cond_b = (uv(first, "PO7") + uv(second, "PO8")) / 2  # ipsilateral`,
  },
  LRP: {
    bins: '1 = left-hand response, 2 = right-hand response',
    win: [-0.1, 0.0],
    body: `first = erpcore_average("LRP", s, 1)  # left hand
second = erpcore_average("LRP", s, 2)  # right hand
cond_a = (uv(second, "C3") + uv(first, "C4")) / 2  # contralateral to the hand
cond_b = (uv(first, "C3") + uv(second, "C4")) / 2  # ipsilateral`,
  },
  MMN: {
    bins: '1 = deviants, 2 = standards preceded by a standard',
    win: [0.125, 0.225],
    body: `first = erpcore_average("MMN", s, 1)  # deviants
second = erpcore_average("MMN", s, 2)  # standards
cond_a = uv(first, "FCz")
cond_b = uv(second, "FCz")`,
  },
};

/** DWRealData: one participant's ERP CORE difference wave and its mean amplitude. */
export function realDataCode(paradigm: DWParadigm, subject: number): string {
  const r = REAL[paradigm];
  return `${erpcoreLoader(paradigm, [subject])}

s = ${subject}  # ERP CORE participant
# ERPLAB bins: ${r.bins}


def uv(evoked, ch):
    return evoked.get_data(picks=ch)[0] * 1e6


${r.body}
diff = cond_a - cond_b

# Mean amplitude in the ERP CORE window, from the samples nearest its edges (as ERPLAB does)
times = first.times
win = (${num(r.win[0])}, ${num(r.win[1])})
i0, i1 = (int(np.argmin(np.abs(times - w))) for w in win)
print(f"participant {s}, ${paradigm}: {diff[i0:i1 + 1].mean():.2f} µV")
`;
}
