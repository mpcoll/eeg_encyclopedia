/**
 * MNE-Python code panels for preprocessing/artifact-correction and
 * preprocessing/compare-artifact-strategies. Every generated snippet was run with MNE 1.13
 * (meegkit 0.2 for ASR).
 */
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';

const py = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(Number(v.toFixed(4))));

export interface SimPyOptions {
  seed?: number;
  blinkRate?: number;
  stimBlinks?: number;
  saccadeRate?: number;
  muscleRate?: number;
  leak?: number;
}

const SIM_BODY = `# --- simulated recording, as in the demo (19 EEG channels + VEOG/HEOG, 128 Hz, 120 s) ---
sfreq = 128.0
ch_names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
            "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
pos = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
u = np.array([pos[ch] / np.linalg.norm(pos[ch]) for ch in ch_names])
rng = np.random.default_rng(SEED)
n = int(120 * sfreq)


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def ang(a, b):
    return np.arccos(np.clip(a @ b, -1, 1))


# scalp patterns of the artifacts (per µV in their EOG channel)
eyes = unit([0, 0.92, -0.4])
e = np.maximum(0, ang(u, eyes) - 0.44)
pat = {
    "blink": 0.8 * np.exp(-e / 0.7),          # eyelid: steep frontal fall-off
    "vsac": 0.95 * np.exp(-e / 1.3),          # corneo-retinal dipole, vertical: broader
    "hsac": 0.7 * -u[:, 0] * np.exp(-e / 0.8),  # corneo-retinal dipole, horizontal
    "muscleL": np.exp(-ang(u, u[ch_names.index("T7")]) / 0.3),
    "muscleR": np.exp(-ang(u, u[ch_names.index("T8")]) / 0.3),
}

# brain: 12 smooth background sources (one alpha) + sensor noise + ERP (frontal N2, parietal P3)
truth = np.zeros((len(ch_names), n))
for s in range(12):
    d = unit([0, -0.9, 0.35]) if s == 0 else unit(rng.standard_normal(3) * [1, 1, 0] + [0, 0, abs(rng.standard_normal()) + 0.3])
    tc = np.zeros(n)
    w = rng.standard_normal(n)
    if s == 0:  # alpha resonance near 10 Hz
        r, om = 0.985, 2 * np.pi * 10 / sfreq
        for t in range(2, n):
            tc[t] = 2 * r * np.cos(om) * tc[t - 1] - r * r * tc[t - 2] + w[t]
    else:
        for t in range(1, n):
            tc[t] = 0.9 * tc[t - 1] + w[t]
    tc *= (14 if s == 0 else 9) / tc.std()
    truth += np.outer(np.exp(-ang(u, d) / (0.5 + 0.4 * rng.random())), tc)
truth += rng.standard_normal(truth.shape)
ep_times = np.arange(round(-0.2 * sfreq), round(0.8 * sfreq) + 1) / sfreq
n2 = -6 * np.exp(-ang(u, unit([0, 0.9, 0.42])) / 0.6)
p3 = 8 * np.exp(-ang(u, u[ch_names.index("Pz")]) / 0.6)
erp = np.outer(n2, np.exp(-0.5 * ((ep_times - 0.25) / 0.04) ** 2)) + np.outer(p3, np.exp(-0.5 * ((ep_times - 0.4) / 0.08) ** 2))
onsets = []
ev = int(sfreq)
while ev + len(ep_times) < n - sfreq:
    onsets.append(ev)
    truth[:, ev - 26 : ev - 26 + len(ep_times)] += erp
    ev += int((1.2 + 0.6 * rng.random()) * sfreq)
onsets = np.array(onsets)


def poisson_times(rate_per_min):
    """Event samples of a Poisson process (rate per minute)."""
    t, out = 0.0, []
    if rate_per_min <= 0:
        return out
    while True:
        t += rng.exponential(60 / rate_per_min) * sfreq
        if t >= n - sfreq:
            return out
        out.append(int(t))


src = {k: np.zeros(n) for k in pat}
tt = np.arange(int(0.6 * sfreq)) / (0.06 * sfreq)
blink_shape = tt**2 * np.exp(2 - tt) / 4  # peaks at 1 after 120 ms
blink_times = poisson_times(BLINK_RATE) + [o + int((0.3 + 0.3 * rng.random()) * sfreq) for o in onsets if rng.random() < STIM_BLINKS]
for b in blink_times:
    seg = src["blink"][b : b + len(tt)]
    seg += (110 + 50 * rng.random()) * blink_shape[: len(seg)]
for key, rate, a0, a1 in [("vsac", SACCADE_RATE, 30, 20), ("hsac", SACCADE_RATE, 40, 30)]:
    for b in poisson_times(rate):
        dur = int((0.3 + 0.6 * rng.random()) * sfreq)
        src[key][b : b + dur] += rng.choice([-1, 1]) * (a0 + a1 * rng.random())
for key in ["muscleL", "muscleR"]:
    for b in poisson_times(MUSCLE_RATE / 2):
        dur = int((0.5 + 0.7 * rng.random()) * sfreq)
        j = np.arange(dur)
        burst = sum((0.5 + rng.random()) * np.sin(2 * np.pi * (20 + 40 * rng.random()) * j / sfreq + 2 * np.pi * rng.random()) for _ in range(12))
        src[key][b : b + dur] += (25 + 15 * rng.random()) * np.sin(np.pi * j / dur) ** 2 * burst / 3


artifacts = sum(np.outer(pat[k], src[k]) for k in pat)
eeg = truth + artifacts
fp = truth[:2].mean(axis=0)
veog = src["blink"] + src["vsac"] + LEAK * fp + rng.standard_normal(n)
heog = src["hsac"] + LEAK * 0.5 * (truth[ch_names.index("F7")] - truth[ch_names.index("F8")]) + rng.standard_normal(n)
art_mask = np.abs(artifacts).max(axis=0) > 1

info = mne.create_info(ch_names + ["VEOG", "HEOG"], sfreq, ["eeg"] * 19 + ["eog"] * 2)
raw = mne.io.RawArray(np.vstack([eeg, veog, heog]) * 1e-6, info, verbose=False)
raw.set_montage("colin27_1005", verbose=False)
raw.set_eeg_reference([], verbose=False)  # simulated data: treat as already referenced
truth_raw = mne.io.RawArray(np.vstack([truth, veog, heog]) * 1e-6, info, verbose=False)
events = np.column_stack([onsets, np.zeros_like(onsets), np.ones_like(onsets)])
`;

/** NumPy/MNE version of acSim.ts (same model; the random numbers, and so the details, differ). */
export function simPy(o: SimPyOptions = {}): string {
  return `import mne
import numpy as np

SEED = ${o.seed ?? 1}
BLINK_RATE = ${py(o.blinkRate ?? 12)}  # spontaneous blinks per minute
STIM_BLINKS = ${py(o.stimBlinks ?? 0.3)}  # probability of a blink 300-600 ms after a stimulus
SACCADE_RATE = ${py(o.saccadeRate ?? 6)}  # vertical and horizontal saccades per minute (each)
MUSCLE_RATE = ${py(o.muscleRate ?? 3)}  # muscle bursts per minute (T7 and T8 together)
LEAK = ${py(o.leak ?? 0)}  # share of the frontal brain signal that reaches the EOG channels

${SIM_BODY}`;
}

const realHeader = () => {
  const ex = ERPCORE_RAW_EXCERPTS.typical;
  return `${erpcoreRawLoader([ex.subject])}

from scipy.signal import find_peaks

raw = erpcore_excerpt(${ex.subject}, ${ex.tmin}, ${ex.tmax})  # the demo's excerpt: 150 s at 256 Hz
# bipolar EOG as the authors computed it, before re-referencing the scalp channels
raw = mne.set_bipolar_reference(raw, ["VEOG_lower", "HEOG_left"], ["Fp2", "HEOG_right"],
                                ch_name=["VEOG", "HEOG"], drop_refs=False, verbose=False)
raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
raw.drop_channels(["VEOG_lower", "HEOG_left", "HEOG_right"])
raw.set_eeg_reference(["P9", "P10"], verbose=False)
raw.filter(0.1, None, picks=["eeg", "eog"], method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False)

# stimulus events: codes 11-55, rare when both digits are equal; shifted 26 ms for the LCD delay
events, _ = mne.events_from_annotations(raw, event_id=lambda d: int(d) if d.isdigit() else None, verbose=False)
stim = events[(events[:, 2] >= 11) & (events[:, 2] <= 55)].copy()
stim[:, 0] += round(0.026 * raw.info["sfreq"])
stim[:, 2] = np.where(stim[:, 2] % 11 == 0, 1, 2)
event_id = dict(rare=1, frequent=2)

# blinks: peaks of the 0.1-20 Hz VEOG below -100 µV, at least 0.5 s apart
veog = mne.filter.filter_data(raw.get_data(picks="VEOG")[0], raw.info["sfreq"], None, 20, verbose=False) * 1e6
blinks, _ = find_peaks(-veog, height=100, distance=int(0.5 * raw.info["sfreq"]))
`;
};

export type ThresholdTest = 'ptp' | 'abs' | 'step';

export function thresholdCode(o: { test: ThresholdTest; threshold: number; withEog: boolean; blinkOnset: boolean }): string {
  return `${realHeader()}
TEST = "${o.test}"  # "ptp" (peak-to-peak), "abs" (largest absolute value) or "step" (step function)
THRESHOLD = ${py(o.threshold)}  # µV
WITH_EOG = ${o.withEog ? 'True' : 'False'}  # test the bipolar VEOG and HEOG as well as the 30 scalp channels
BLINK_AT_ONSET = ${o.blinkOnset ? 'True' : 'False'}  # also drop trials with a blink within 200 ms of stimulus onset

picks = ["eeg", "eog"] if WITH_EOG else ["eeg"]
if TEST == "ptp":  # MNE's reject= is a peak-to-peak test
    reject = dict(eeg=THRESHOLD * 1e-6, eog=THRESHOLD * 1e-6) if WITH_EOG else dict(eeg=THRESHOLD * 1e-6)
else:
    reject = None
epochs = mne.Epochs(raw, stim, event_id, tmin=-0.2, tmax=0.8, baseline=(None, 0),
                    reject=reject, preload=True, verbose=False)
x = epochs.get_data(picks=picks) * 1e6  # trials x channels x times, µV
bad = np.zeros(len(epochs), bool)
if TEST == "abs":
    bad = np.abs(x).max(axis=(1, 2)) > THRESHOLD
elif TEST == "step":  # ERPLAB-style step function: 200 ms window moved in 50 ms steps
    sf = raw.info["sfreq"]
    win, step = int(round(0.2 * sf)), int(round(0.05 * sf))
    steps = [np.abs(x[..., i + win // 2 : i + win].mean(-1) - x[..., i : i + win // 2].mean(-1))
             for i in range(0, x.shape[-1] - win + 1, step)]
    bad = np.max(steps, axis=(0, 2)) > THRESHOLD
if BLINK_AT_ONSET:
    onsets = epochs.events[:, 0] - raw.first_samp
    near = np.abs(onsets[:, None] - blinks[None, :]) <= 0.2 * raw.info["sfreq"]
    bad |= near.any(axis=1)
epochs.drop(bad, reason="artifact", verbose=False)
print({k: len(epochs[k]) for k in event_id}, "trials kept (of 17 rare, 64 frequent)")

# P3 at Pz: rare minus frequent, mean 300-600 ms, and the SME of the rare mean amplitude
sl = slice(*np.searchsorted(epochs.times, [0.3, 0.6]))
pz = {k: epochs[k].get_data(picks="Pz")[:, 0, sl].mean(axis=1) * 1e6 for k in event_id}
print(f"P3 (rare - frequent) at Pz: {pz['rare'].mean() - pz['frequent'].mean():.1f} µV, "
      f"SME rare: {pz['rare'].std(ddof=1) / np.sqrt(len(pz['rare'])):.2f} µV")
`;
}

export function regressionCode(o: { veog: 'bipolar' | 'lower'; withHeog: boolean }): string {
  return `${realHeader()}
from mne.preprocessing import EOGRegression

VEOG_KIND = "${o.veog}"  # "bipolar" (VEOG_lower - Fp2) or "lower" (VEOG_lower against P9/P10)
WITH_HEOG = ${o.withHeog ? 'True' : 'False'}
if VEOG_KIND == "lower":  # rebuild VEOG as the lower electrode alone, referenced like the scalp
    lower = erpcore_excerpt(${ERPCORE_RAW_EXCERPTS.typical.subject}, ${ERPCORE_RAW_EXCERPTS.typical.tmin}, ${ERPCORE_RAW_EXCERPTS.typical.tmax})
    v = lower.get_data(picks="VEOG_lower")[0] - lower.get_data(picks=["P9", "P10"]).mean(axis=0)
    raw._data[raw.ch_names.index("VEOG")] = mne.filter.filter_data(
        v, raw.info["sfreq"], 0.1, None, method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False)

picks_artifact = ["VEOG", "HEOG"] if WITH_HEOG else ["VEOG"]
model = EOGRegression(picks="eeg", picks_artifact=picks_artifact, proj=False).fit(raw)  # whole excerpt
clean = model.apply(raw)
coef = dict(zip(raw.copy().pick("eeg").ch_names, model.coef_))  # one row per EEG channel
for ch in ["Fp1", "F7", "Fz", "Cz", "Pz", "F8"]:
    print(ch, "propagation factors", np.round(coef[ch], 3), "(", ", ".join(picks_artifact), ")")

# blink-locked average at Fp1 before and after
for name, r in [("before", raw), ("after", clean)]:
    ep = mne.Epochs(r, np.column_stack([blinks + r.first_samp, 0 * blinks, 1 + 0 * blinks]), tmin=-0.5, tmax=0.5,
                    baseline=(-0.5, -0.3), picks="Fp1", preload=True, verbose=False)
    print(f"blink-locked Fp1 peak {name}: {ep.average().data[0].max() * 1e6:.1f} µV")
`;
}

export function grattonCode(o: SimPyOptions): string {
  return `${simPy(o)}
from mne.preprocessing import EOGRegression

epochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), picks=ch_names + ["VEOG"], preload=True, verbose=False)
truth = mne.Epochs(truth_raw, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), picks="eeg", verbose=False).average()
fz = epochs.ch_names.index("Fz")

# (A) one factor per channel, from the raw trials
a = EOGRegression(picks="eeg", picks_artifact="VEOG", proj=False).fit(epochs)
# (B) Gratton et al.: first subtract the average ERP from every trial, EEG and EOG alike
residual = epochs.copy().subtract_evoked()
b = EOGRegression(picks="eeg", picks_artifact="VEOG", proj=False).fit(residual)
print(f"Fz factor  A: {a.coef_[fz, 0]:.3f}   B: {b.coef_[fz, 0]:.3f}   true: blink {pat['blink'][4]:.2f}, saccade {pat['vsac'][4]:.2f}")

# (C) separate factors for blinks and for eye movements, from the ERP-removed trials
x = residual.get_data(picks="eeg") * 1e6
v = residual.get_data(picks="VEOG")[:, 0] * 1e6
x -= x.mean(axis=-1, keepdims=True)
v -= v.mean(axis=-1, keepdims=True)
veog_trials = epochs.get_data(picks="VEOG")[:, 0] * 1e6  # baseline-corrected VEOG
dil = int(0.25 * sfreq)  # blink samples: VEOG above 80 µV, extended by 250 ms on each side
blink = np.array([np.convolve(t > 80, np.ones(2 * dil + 1), "same") > 0 for t in veog_trials])
b_blink = np.einsum("tcs,ts->c", x * blink[:, None], v) / (v[blink] ** 2).sum()
b_sacc = np.einsum("tcs,ts->c", x * ~blink[:, None], v) / (v[~blink] ** 2).sum()
print(f"Fz factors C: blink {b_blink[4]:.3f}, saccade {b_sacc[4]:.3f}")

# correct the trials with C and compare the ERP at Fz with the truth
y = epochs.get_data(picks="eeg") * 1e6
vv = (epochs.get_data(picks="VEOG")[:, 0] * 1e6)
vv -= vv.mean(axis=-1, keepdims=True)
fac = np.where(blink[:, None], b_blink[None, :, None], b_sacc[None, :, None])
y -= fac * vv[:, None]
y -= y[..., epochs.times < 0].mean(axis=-1, keepdims=True)
err = np.sqrt(((y.mean(0)[4] - truth.data[4] * 1e6) ** 2).mean())
print(f"ERP error at Fz after C: {err:.2f} µV")
`;
}

export function asrCode(k: number): string {
  return `${simPy({ leak: 0 })}
from meegkit.asr import ASR

K = ${py(k)}  # cutoff, in standard deviations of the clean calibration data
X = raw.get_data(picks="eeg") * 1e6  # µV
asr = ASR(sfreq=sfreq, cutoff=K)
asr.fit(X)  # meegkit picks the clean calibration windows itself
Y = asr.transform(X)

d = Y - truth
d -= d[:, ~art_mask].mean(axis=1, keepdims=True)  # ignore constant offsets
rms = lambda m: np.sqrt((d[:, m] ** 2).mean(axis=1)).mean()
print(f"artifact left: {rms(art_mask):.2f} µV, brain signal changed: {rms(~art_mask):.2f} µV")
`;
}

export function arenaCode(o: SimPyOptions & { rejectUv: number; icaThresh: number; asrCutoff: number }): string {
  return `${simPy(o)}
from meegkit.asr import ASR
from mne.preprocessing import ICA, EOGRegression

REJECT = ${py(o.rejectUv)}  # µV peak-to-peak
ICA_THRESH = ${py(o.icaThresh)}  # |r| with VEOG or HEOG
ASR_CUTOFF = ${py(o.asrCutoff)}

cleaned = {"none": raw}
# regression on the EOG channels, fitted on the whole recording
cleaned["regress"] = EOGRegression(picks="eeg", picks_artifact="eog", proj=False).fit(raw).apply(raw)
# ICA, components correlated with an EOG channel removed
# real data are usually high-passed at 1 Hz before fitting ICA; the simulation has no slow drifts
ica = ICA(n_components=19, method="fastica", fit_params=dict(tol=1e-3), rng=1, max_iter=2000)
ica.fit(raw, picks="eeg", verbose=False)
comp = ica.get_sources(raw).get_data()
r = np.abs([[np.corrcoef(s, raw.get_data(picks=e)[0])[0, 1] for e in ["VEOG", "HEOG"]] for s in comp])
ica.exclude = list(np.flatnonzero(r.max(axis=1) > ICA_THRESH))
cleaned["ica"] = ica.apply(raw.copy(), verbose=False)
# ASR
asr = ASR(sfreq=sfreq, cutoff=ASR_CUTOFF)
X = raw.get_data(picks="eeg") * 1e6
asr.fit(X)
asr_raw = raw.copy()
asr_raw._data[:19] = asr.transform(X) * 1e-6
cleaned["asr"] = asr_raw

truth_ev = mne.Epochs(truth_raw, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), picks="eeg", verbose=False).average()
for name, r_ in [("none", raw), ("reject", raw), *[(k, v) for k, v in cleaned.items() if k != "none"]]:
    reject = dict(eeg=REJECT * 1e-6) if name == "reject" else None
    ep = mne.Epochs(r_, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), picks="eeg", reject=reject, preload=True, verbose=False)
    ev = ep.average()
    err = {ch: np.sqrt(((ev.data[i] - truth_ev.data[i]) ** 2).mean()) * 1e6
           for ch, i in [(c, ev.ch_names.index(c)) for c in ["Fp1", "Fz", "Pz"]]}
    print(f"{name:8s} kept {len(ep):3d}  ERP error (µV) " + "  ".join(f"{c} {v:.2f}" for c, v in err.items()))
`;
}

export function plochlCode(o: SimPyOptions & { withHeog: boolean; icaThresh: number }): string {
  return `${simPy(o)}
from mne.preprocessing import ICA, EOGRegression

# regression: one factor per channel and EOG channel, for blinks and saccades alike
picks_artifact = ${o.withHeog ? '["VEOG", "HEOG"]' : '"VEOG"'}
model = EOGRegression(picks="eeg", picks_artifact=picks_artifact, proj=False).fit(raw)
fz = ch_names.index("Fz")
print(f"Fz: regression factor {np.atleast_1d(model.coef_[fz])[0]:.3f}, "
      f"true blink factor {pat['blink'][fz]:.2f}, true saccade factor {pat['vsac'][fz]:.2f}")
reg = model.apply(raw).get_data(picks="eeg") * 1e6

# ICA: components correlated with VEOG or HEOG removed
ICA_THRESH = ${py(o.icaThresh)}  # |r|
# real data are usually high-passed at 1 Hz before fitting ICA; the simulation has no slow drifts
ica = ICA(n_components=19, method="fastica", fit_params=dict(tol=1e-3), rng=1, max_iter=2000)
ica.fit(raw, picks="eeg", verbose=False)
comp = ica.get_sources(raw).get_data()
r = np.abs([[np.corrcoef(s, raw.get_data(picks=e)[0])[0, 1] for e in ["VEOG", "HEOG"]] for s in comp])
ica.exclude = list(np.flatnonzero(r.max(axis=1) > ICA_THRESH))
icad = ica.apply(raw.copy(), verbose=False).get_data(picks="eeg") * 1e6

# artifact left at Fz during blinks and during vertical saccades (signed mean of cleaned - truth,
# divided by the mean artifact: +1 = untouched, 0 = perfect, negative = over-corrected)
for name, y in [("regression", reg), ("ICA", icad)]:
    d = y[fz] - truth[fz]
    d -= d[~art_mask].mean()
    for key in ["blink", "vsac"]:
        art = pat[key][fz] * src[key]  # this artifact at Fz
        m = np.abs(art) > 5
        print(f"{name:10s} {key}: share of artifact left {np.sum(d[m] * art[m]) / np.sum(art[m] ** 2):+.2f}")
`;
}

export function realCompareCode(o: { rejectUv: number; asrCutoff: number }): string {
  return `${realHeader()}
from meegkit.asr import ASR
from mne.preprocessing import ICA, EOGRegression

REJECT = ${py(o.rejectUv)}  # µV peak-to-peak, scalp and EOG channels
ASR_CUTOFF = ${py(o.asrCutoff)}

cleaned = {"none": raw, "reject": raw}
cleaned["regress"] = EOGRegression(picks="eeg", picks_artifact=["VEOG", "HEOG"], proj=False).fit(raw).apply(raw)
# ICA fitted on a 1 Hz high-passed copy, applied to the 0.1 Hz data
fit_raw = raw.copy().filter(1.0, None, method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False)
ica = ICA(n_components=0.999, method="fastica", rng=97, max_iter=1000).fit(fit_raw, picks="eeg", verbose=False)
ica.exclude, _ = ica.find_bads_eog(fit_raw, ch_name=["VEOG", "HEOG"], verbose=False)
print("ICA components removed:", ica.exclude)
cleaned["ica"] = ica.apply(raw.copy(), verbose=False)
asr = ASR(sfreq=raw.info["sfreq"], cutoff=ASR_CUTOFF)
X = raw.get_data(picks="eeg") * 1e6
asr.fit(X)
cleaned["asr"] = raw.copy()
cleaned["asr"]._data[mne.pick_types(raw.info, eeg=True)] = asr.transform(X) * 1e-6

for name, r in cleaned.items():
    reject = dict(eeg=REJECT * 1e-6, eog=REJECT * 1e-6) if name == "reject" else None
    ep = mne.Epochs(r, stim, event_id, tmin=-0.2, tmax=0.8, baseline=(None, 0), reject=reject, preload=True, verbose=False)
    sl = slice(*np.searchsorted(ep.times, [0.3, 0.6]))
    pz = {k: ep[k].get_data(picks="Pz")[:, 0, sl].mean(axis=1) * 1e6 for k in event_id}
    x = np.concatenate(list(ep.get_data(picks=["Fp1", "VEOG"])), axis=-1)  # kept trials, end to end
    print(f"{name:8s} rare {len(pz['rare']):2d} frequent {len(pz['frequent']):2d}  "
          f"P3 at Pz {pz['rare'].mean() - pz['frequent'].mean():5.1f} µV  "
          f"SME rare {pz['rare'].std(ddof=1) / np.sqrt(len(pz['rare'])):.2f} µV  "
          f"r(Fp1, VEOG) {np.corrcoef(x)[0, 1]:+.2f}")
`;
}
