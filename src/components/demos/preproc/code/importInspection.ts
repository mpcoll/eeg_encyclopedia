/**
 * MNE-Python code for the demos on the "Import and inspection" page, built from each demo's
 * current controls. The raw excerpts come from erpcoreRaw.ts (the same processing as the demo files).
 */
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';

type Recording = 'typical' | 'badchan';
type Ref = 'none' | 'p9p10' | 'average';

const refLine = (ref: Ref) =>
  ref === 'none'
    ? '# no re-referencing: the data as recorded (single-ended, relative to the CMS/DRL circuit)'
    : ref === 'p9p10'
      ? 'raw.set_eeg_reference(["P9", "P10"])  # the authors\' reference for the P3'
      : 'raw.set_eeg_reference("average")  # average of the 30 scalp channels';

/** Load an excerpt, add the bipolar EOG (computed before re-referencing), re-reference. */
function excerptBlock(rec: Recording, ref: Ref): string {
  const ex = ERPCORE_RAW_EXCERPTS[rec];
  return `${erpcoreRawLoader([ex.subject])}

mne.set_log_level("error")

# Participant ${ex.subject}, ${ex.tmin}-${ex.tmax} s of the recording, at 256 Hz: the demo's excerpt
raw = erpcore_excerpt(${ex.subject}, ${ex.tmin}, ${ex.tmax})
# Bipolar EOG as the authors computed it: HEOG = HEOG_left - HEOG_right, VEOG = VEOG_lower - Fp2
raw = mne.set_bipolar_reference(
    raw, ["HEOG_left", "VEOG_lower"], ["HEOG_right", "Fp2"], ch_name=["HEOG", "VEOG"], drop_refs=False
)
raw.set_channel_types({"HEOG": "eog", "VEOG": "eog"})
raw.drop_channels(["HEOG_left", "HEOG_right", "VEOG_lower"])
${refLine(ref)}`;
}

/** Scroll through the excerpt with raw.plot(), and print what the demo's readout shows. */
export function rawBrowserCode(p: { recording: Recording; start: number; scale: number; ref: Ref; hp: 'off' | '0.1' | '1' }): string {
  const hp = p.hp === 'off' ? 'None' : p.hp;
  return `${excerptBlock(p.recording, p.ref)}

# Stimulus events (rare: the target letter of the block), from the annotations
events, event_id = mne.events_from_annotations(raw)
code = {v: int(k) for k, v in event_id.items() if k.isdigit()}
stim = np.array([[s, 0, 1 if code[e] // 10 == code[e] % 10 else 2] for s, _, e in events if 11 <= code.get(e, 0) <= 55])

mne.viz.set_browser_backend("matplotlib")
fig = raw.plot(
    start=${p.start}, duration=10, n_channels=32,
    scalings=dict(eeg=${p.scale / 2}e-6, eog=${p.scale / 2}e-6),  # half the distance between traces, as in the demo
    highpass=${hp},  # display only (4th-order Butterworth, forward and backward); the data are not changed
    events=stim, event_color={1: "red", 2: "gray"}, show=False,
)
fig.savefig("raw_browser.png")

# The demo's readout: events in the window and the scalp channel with the largest range
disp = raw.copy()${p.hp === 'off' ? '' : `.filter(${hp}, None, method="iir", iir_params=dict(order=4, ftype="butter"))`}
i0, i1 = raw.time_as_index([${p.start}, ${p.start + 10}])
x = disp.get_data(picks="eeg", start=i0, stop=i1, units="uV")
ptp = x.max(1) - x.min(1)
names = disp.copy().pick("eeg").ch_names
in_win = stim[(stim[:, 0] - raw.first_samp >= i0) & (stim[:, 0] - raw.first_samp < i1)]
print(f"{(in_win[:, 2] == 1).sum()} rare and {(in_win[:, 2] == 2).sum()} frequent stimuli")
print(f"largest scalp channel: {names[ptp.argmax()]}, {ptp.max():.0f} µV peak to peak")
`;
}

/** Welch spectra of all scalp channels and the channels that stand out in each band. */
export function channelSpectraCode(p: { recording: Recording; ref: 'p9p10' | 'average' }): string {
  return `${excerptBlock(p.recording, p.ref)}

# Welch spectra, 4 s Hamming segments (0.25 Hz resolution), every scalp channel
spec = raw.compute_psd(method="welch", n_fft=1024, picks="eeg")
psd, f = spec.get_data(return_freqs=True)
psd = psd * 1e12  # V²/Hz -> µV²/Hz
fig = spec.plot(amplitude=False, show=False)
fig.savefig("channel_spectra.png")

bands = {"slow drift 0.1-1 Hz": (0.1, 1), "EEG 1-30 Hz": (1, 30), "line noise 59-61 Hz": (59, 61), "high frequency 70-120 Hz": (70, 120)}
for label, (lo, hi) in bands.items():
    db = 10 * np.log10(psd[:, (f >= lo) & (f <= hi)].mean(1))
    rel = db - np.median(db)
    top = np.argsort(-rel)[:3]
    flagged = [f"{spec.ch_names[i]} (+{rel[i]:.1f} dB)" for i in top if rel[i] > 10]
    print(f"{label}: highest {', '.join(f'{spec.ch_names[i]} {rel[i]:+.1f} dB' for i in top)}; "
          f"more than 10 dB above the median channel: {', '.join(flagged) or 'none'}")
`;
}

/** Blink and saccade topographies with the correct and with wrong electrode positions. */
export function montageCode(p: { pattern: 'blink' | 'saccade'; montage: 'correct' | 'mirror' | 'flip' | 'shift'; blinks: number[]; saccades: number[] }): string {
  const ex = ERPCORE_RAW_EXCERPTS.typical;
  const wrong = {
    correct: 'pos = dict(ch_pos)  # as loaded: the 10-05 positions of each channel name',
    mirror: 'pos = {ch: xyz * [-1, 1, 1] for ch, xyz in ch_pos.items()}  # left and right swapped',
    flip: 'pos = {ch: xyz * [1, -1, 1] for ch, xyz in ch_pos.items()}  # front and back swapped (about the ear-to-ear axis)',
    shift: 'pos = {ch: ch_pos[scalp[(i + 1) % len(scalp)]] for i, ch in enumerate(scalp)}  # each channel gets the next one\'s position',
  }[p.montage];
  return `${erpcoreRawLoader([ex.subject])}

mne.set_log_level("error")

raw = erpcore_excerpt(${ex.subject}, ${ex.tmin}, ${ex.tmax})  # participant ${ex.subject}, 256 Hz
heog = raw.get_data(["HEOG_left"], units="uV")[0] - raw.get_data(["HEOG_right"], units="uV")[0]
raw.pick("eeg").set_eeg_reference("average")
x = raw.get_data(units="uV")
scalp = raw.ch_names
fs = raw.info["sfreq"]


def mean_in(t, a, b):
    """Mean of each channel from t + a to t + b seconds."""
    return x[:, int(round((t + a) * fs)) : int(round((t + b) * fs))].mean(1)


${
  p.pattern === 'blink'
    ? `# Blink peaks found in the vertical EOG (the times stored with the demo data, s)
blinks = [${p.blinks.join(', ')}]
values = np.mean([x[:, int(round(t * fs))] - mean_in(t, -0.5, -0.3) for t in blinks], axis=0)`
    : `# Horizontal saccades found in the HEOG (times stored with the demo data, s): after minus before
saccades = [${p.saccades.join(', ')}]
values = np.mean([mean_in(t, 0.05, 0.3) - mean_in(t, -0.3, -0.05) for t in saccades], axis=0)
step = np.mean([heog[int(round((t + 0.05) * fs)) : int(round((t + 0.3) * fs))].mean()
                - heog[int(round((t - 0.3) * fs)) : int(round((t - 0.05) * fs))].mean() for t in saccades])
print(f"HEOG (left - right) changes by {step:.0f} µV: the eyes moved {'left' if step > 0 else 'right'}")`
}

ch_pos = raw.get_montage().get_positions()["ch_pos"]
${wrong}
raw.set_montage(mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head"))
fig, ax = plt.subplots()
mne.viz.plot_topomap(values, raw.info, axes=ax, show=False)
fig.savefig("montage_check.png")

# Where is the largest positive value drawn? Name the correct electrode nearest to that position.
i = values.argmax()
drawn = min(scalp, key=lambda c: np.linalg.norm(ch_pos[c] - pos[scalp[i]]))
print(f"largest value: {scalp[i]} ({values[i]:.0f} µV), drawn at the position of {drawn}, "
      f"on the {'left' if pos[scalp[i]][0] < 0 else 'right'} of the head")
`.replace("import pooch\n", "import pooch\nimport matplotlib.pyplot as plt\n");
}

/** Delorme's measure for one participant and one pipeline. */
export function delormeCode(p: { subject: number; cutoff: number | null; ref: 'p9p10' | 'average'; baseline: boolean; window: [number, number] }): string {
  const hp = p.cutoff === null ? '' : `raw.filter(${p.cutoff}, None, method="iir", iir_params=dict(order=4, ftype="butter", output="sos"))  # 4th-order Butterworth, forward and backward\n`;
  return `${erpcoreRawLoader([p.subject])}
from scipy import stats

mne.set_log_level("error")

raw = load_erpcore_raw(${p.subject})  # the whole recording, 1024 Hz
# Stimulus events (rare: the target letter of the block), 26 ms later for the LCD delay
events, event_id = mne.events_from_annotations(raw)
code = {v: int(k) for k, v in event_id.items() if k.isdigit()}
lag = int(round(0.026 * raw.info["sfreq"]))
events = np.array([[s + lag, 0, 1 if code[e] // 10 == code[e] % 10 else 2] for s, _, e in events if 11 <= code.get(e, 0) <= 55])

raw.pick("eeg")
raw, events = raw.resample(256.0, method="polyphase", events=events)
raw.apply_function(lambda x: x - np.median(x))
${hp}raw.set_eeg_reference(${p.ref === 'p9p10' ? '["P9", "P10"]' : '"average"'})
epochs = mne.Epochs(raw, events, dict(rare=1, frequent=2), tmin=-0.3, tmax=0.7, baseline=${p.baseline ? '(-0.2, 0.0)' : 'None'}, preload=True)

# Potential averaged over ${Math.round(p.window[0] * 1000)}-${Math.round(p.window[1] * 1000)} ms, per epoch and channel
t = epochs.times
win = (t >= ${p.window[0]} - 1e-9) & (t < ${p.window[1]} - 1e-9)
a, b = (epochs[c].get_data(units="uV")[:, :, win].mean(-1) for c in ("rare", "frequent"))

# Delorme (2023): % of channels with p < 0.05 (unpaired t-test), 50 epochs per condition drawn
# with replacement, averaged over many draws (2,000 here, 20,000 in the paper)
rng = np.random.default_rng(0)
ia, ib = rng.integers(0, len(a), (2000, 50)), rng.integers(0, len(b), (2000, 50))
xa, xb = a[ia], b[ib]
tval = (xa.mean(1) - xb.mean(1)) / np.sqrt((xa.var(1, ddof=1) + xb.var(1, ddof=1)) / 2 * (2 / 50))
p = 2 * stats.t.sf(np.abs(tval), 98)
print(f"{len(a)} rare, {len(b)} frequent epochs; significant channels: {100 * (p < 0.05).mean():.1f}%")
`;
}

/** Check the events of one whole recording: codes and counts, intervals, stimulus-response pairing. */
export function eventCheckCode(p: { subject: number; problem: 'none' | 'drop' | 'dup'; shift: boolean }): string {
  const problem =
    p.problem === 'drop'
      ? `
# SIMULATED problem (not in the data): 5 stimulus codes lost (stimuli 24, 72, 119, 153 and 188)
lost = np.flatnonzero(stim)[[23, 71, 118, 152, 187]]
sample, code = np.delete(sample, lost), np.delete(code, lost)
`
      : p.problem === 'dup'
        ? `
# SIMULATED problem (not in the data): the same 5 stimulus codes recorded twice, 3 samples apart
dup = np.flatnonzero(stim)[[23, 71, 118, 152, 187]]
sample, code = np.insert(sample, dup + 1, sample[dup] + 3), np.insert(code, dup + 1, code[dup])
`
        : '';
  const shift = p.shift
    ? `
# Stimulus codes 26 ms later for the LCD monitor delay (README_P3.txt), then back in time order
stim = (code >= 11) & (code <= 55)
sample = np.where(stim, sample + int(round(0.026 * sfreq)), sample)
order = np.argsort(sample, kind="stable")
sample, code = sample[order], code[order]
`
    : '';
  return `${erpcoreRawLoader([p.subject])}

mne.set_log_level("error")

raw = load_erpcore_raw(${p.subject})  # the whole recording, 1024 Hz
events, event_id = mne.events_from_annotations(raw)
code_of = {v: int(k) for k, v in event_id.items() if k.isdigit()}
keep = np.isin(events[:, 2], list(code_of))
sample = events[keep, 0]
code = np.array([code_of[e] for e in events[keep, 2]])
sfreq = raw.info["sfreq"]
# P3_Event_Code_Scheme.xlsx: 11-55 = stimulus (tens: target letter, ones: letter shown), 201/202 = response
stim = (code >= 11) & (code <= 55)
${problem}${shift}
stim = (code >= 11) & (code <= 55)
resp = np.isin(code, [201, 202])
t = sample / sfreq

# 1. Codes and counts against the design
print("codes outside the scheme:", sorted(set(code[~stim & ~resp].tolist())))
target, shown = code[stim] // 10, code[stim] % 10
print(f"{stim.sum()} stimuli, {(target == shown).sum()} rare; per block (target A-E):", np.bincount(target, minlength=6)[1:])
print("responses: 201 x", (code == 201).sum(), "| 202 x", (code == 202).sum())

# 2. Intervals between successive stimulus codes
isi = np.diff(t[stim])
within = isi[isi < 2]  # breaks: 2 s or more (README_P3.txt)
outside = (within < 1.4 - 0.005) | (within > 1.6 + 0.005)
print(f"within blocks: {within.min():.3f}-{within.max():.3f} s; {outside.sum()} outside 1.4-1.6 s")
doubled = (isi >= 2 * 1.4 - 0.005) & (isi <= 2 * 1.6 + 0.005)  # one stimulus code missing?
print(f"breaks: {(isi >= 2).sum()}; about twice the interval: {doubled.sum()}")

# 3. Pair each stimulus with the next event, if that event is a response
k = np.flatnonzero(stim)
nxt = np.minimum(k + 1, len(code) - 1)
answered = (k + 1 < len(code)) & resp[nxt]
rt = np.where(answered, t[nxt] - t[k], np.nan)
after_stim = np.r_[False, stim[:-1]]
extra = resp & ~after_stim
print(f"stimuli without a response: {(~answered).sum()}")
print(f"responses not following a stimulus: {extra.sum()} ({(extra & (np.arange(len(code)) < k[0])).sum()} before the first stimulus)")
print(f"median RT {1000 * np.nanmedian(rt):.0f} ms; < 200 ms: {(rt < 0.2).sum()}; > 1000 ms: {(rt > 1.0).sum()}")
usable = answered & (code[nxt] == 201) & (rt >= 0.2) & (rt <= 1.0)
rare = target == shown
print(f"correct response 200-1000 ms after: rare {(usable & rare).sum()} of {rare.sum()}, frequent {(usable & ~rare).sum()} of {(~rare).sum()}")`;
}
