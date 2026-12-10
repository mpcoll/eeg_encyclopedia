/** MNE-Python code shown under the preprocessing/ica demos. */
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './erpcoreRaw';

const SIM_SOURCES = `def simulate_sources(kind, sfreq=100.0, n=2000, seed=4):
    """Blinks (sparse Gaussian bumps, ~150 µV) and a waxing-waning 10 Hz alpha rhythm (20 µV),
    or two Gaussian noises with the same variances."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sfreq
    if kind == "gaussian":
        return np.vstack([40 * rng.standard_normal(n), 14 * rng.standard_normal(n)])
    blink = np.zeros(n)
    onset = 0.5 + 1.5 * rng.random()
    while onset < n / sfreq - 0.3:
        blink += 150 * (0.8 + 0.4 * rng.random()) * np.exp(-((t - onset) ** 2) / (2 * 0.06**2))
        onset += 0.6 + rng.exponential(1.9)
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t + 1)
    alpha = 20 * env * np.sin(2 * np.pi * 10 * t + 2 * np.pi * rng.random())
    return np.vstack([blink, alpha])`;

export function unmixCode(p: { kind: 'blink-alpha' | 'gaussian'; blinkBack: number; alphaFront: number }): string {
  return `import numpy as np
import mne

${SIM_SOURCES}


S = simulate_sources("${p.kind}")                      # µV
A = np.array([[1.0, ${p.alphaFront.toFixed(2)}],     # Fp1 = blinks + a * alpha
              [${p.blinkBack.toFixed(2)}, 1.0]])     # O1  = b * blinks + alpha
X = A @ S + 2.0 * np.random.default_rng(9).standard_normal(S.shape)

info = mne.create_info(["Fp1", "O1"], sfreq=100.0, ch_types="eeg")
raw = mne.io.RawArray(X * 1e-6, info, verbose=False)   # MNE works in volts

ica = mne.preprocessing.ICA(n_components=2, method="fastica", rng=1, verbose=False)
ica.fit(raw)   # MNE warns that the data are not high-pass filtered: the simulation has no drifts
sources = ica.get_sources(raw).get_data()

# PCA for comparison: project the centred channels on the eigenvectors of their covariance.
Xc = X - X.mean(axis=1, keepdims=True)
_, vecs = np.linalg.eigh(np.cov(Xc))
pcs = vecs[:, ::-1].T @ Xc


def best_r(true, est):
    """|correlation| of each true source with its best-matching estimate."""
    r = np.abs(np.corrcoef(true, est)[:2, 2:])
    return r.max(axis=1).round(3)


print("PCA vs truth:", best_r(S, pcs))
print("ICA vs truth:", best_r(S, sources))
print("ICA patterns (columns, normalized):")
print(ica.get_components() / np.abs(ica.get_components()).max(axis=0))
`;
}

export function classicCode(p: { nTrials: number; rate: number; timeLocked: boolean; brainAtEog: number; rejectUv: number }): string {
  return `import numpy as np
import mne

rng = np.random.default_rng(1)
sfreq, n_trials = 100.0, ${p.nTrials}
times = np.arange(-20, 80) / sfreq                         # -0.2 ... 0.79 s
ch_names = ["VEOG", "Fp1", "Fz", "Cz", "Pz", "Oz"]
blink_w = np.array([1.0, 0.8, 0.45, 0.2, 0.08, 0.03])     # gain of each source per channel
p3_w = np.array([${p.brainAtEog.toFixed(2)}, 0.2, 0.45, 0.8, 1.0, 0.6])
alpha_w = np.array([0.02, 0.1, 0.3, 0.6, 0.9, 1.0])       # posterior 10 Hz
theta_w = np.array([0.1, 0.5, 1.0, 0.7, 0.3, 0.1])        # frontal 6 Hz
beta_w = np.array([0.0, 0.05, 0.4, 1.0, 0.5, 0.15])       # central 20 Hz
p3 = 10 * np.exp(-((times - 0.45) ** 2) / (2 * 0.11**2))  # µV at Pz


def rhythm(freq, amp):
    """A sinusoid with random phase and an amplitude between 0.5 and 1.5 times amp."""
    return amp * (0.5 + rng.random()) * np.sin(2 * np.pi * freq * times + 2 * np.pi * rng.random())


data = np.empty((n_trials, 6, times.size))
for k in range(n_trials):
    blink = np.zeros_like(times)
    if rng.random() < ${p.rate.toFixed(2)}:                               # this trial has a blink
        t_b = ${p.timeLocked ? '0.3 + 0.2 * rng.random()          # 300-500 ms after the stimulus' : '-0.35 + 1.3 * rng.random()        # anywhere, edges included'}
        blink = (120 + 60 * rng.random()) * np.exp(-((times - t_b) ** 2) / (2 * 0.05**2))
    data[k] = (np.outer(p3_w, p3) + np.outer(blink_w, blink)
               + np.outer(alpha_w, rhythm(10, 6)) + np.outer(theta_w, rhythm(6, 5))
               + np.outer(beta_w, rhythm(20, 3)) + 1.5 * rng.standard_normal((6, times.size)))

info = mne.create_info(ch_names, sfreq, ["eog"] + ["eeg"] * 5)
epochs = mne.EpochsArray(data * 1e-6, info, tmin=times[0], baseline=None, verbose=False)


def p3_at(evoked, ch):
    """Mean amplitude from 300 to 600 ms after a -200 to 0 ms baseline, in µV."""
    ev = evoked.copy().apply_baseline((None, 0), verbose=False)
    return 1e6 * ev.pick([ch]).crop(0.3, 0.6).data.mean()


# 1. No correction
ev_none = epochs.average()

# 2. Rejection: drop trials whose VEOG peak-to-peak amplitude exceeds ${p.rejectUv} µV
ep_rej = epochs.copy().drop_bad(reject=dict(eog=${p.rejectUv}e-6), verbose=False)
ev_rej = ep_rej.average() if len(ep_rej) else None

# 3. EOG regression: one coefficient per EEG channel, b = cov(EEG, VEOG) / var(VEOG) over all
#    samples (mne.preprocessing.EOGRegression does the same on average-referenced data)
eog = epochs.get_data(picks="eog")                         # (trials, 1, times)
eeg = epochs.get_data(picks="eeg")                         # (trials, 5, times)
e = np.concatenate(eog, axis=1)                            # (1, trials * times)
x = np.concatenate(eeg, axis=1)
e_c = e - e.mean()
b = (x - x.mean(axis=1, keepdims=True)) @ e_c.T / (e_c @ e_c.T)
ep_reg = mne.EpochsArray(np.concatenate([eog, eeg - b[np.newaxis] * eog], axis=1), info,
                         tmin=times[0], baseline=None, verbose=False)
ev_reg = ep_reg.average()

# 4. ICA on the EEG channels; remove the component most correlated with VEOG
ica = mne.preprocessing.ICA(n_components=5, method="fastica", rng=1, verbose=False)
ica.fit(epochs, picks="eeg")   # (no drifts in the simulation, so no high-pass filter)
scores = ica.score_sources(epochs, target="VEOG", score_func="pearsonr", verbose=False)
ica.exclude = [int(np.argmax(np.abs(scores)))]
ev_ica = ica.apply(epochs.copy(), verbose=False).average()

ev_true = mne.EvokedArray(np.outer(p3_w, p3) * 1e-6, info, tmin=times[0], verbose=False)
print(f"      true:      Fz {p3_at(ev_true, 'Fz'):6.2f} µV, Pz {p3_at(ev_true, 'Pz'):6.2f} µV")
for name, ev, n in [("none", ev_none, len(epochs)), ("rejection", ev_rej, len(ep_rej)),
                    ("regression", ev_reg, len(epochs)), ("ICA", ev_ica, len(epochs))]:
    if ev is None:
        print(f"{name:>10}: no trials left")
    else:
        print(f"{name:>10}: {n:3d} trials, Fz {p3_at(ev, 'Fz'):6.2f} µV, Pz {p3_at(ev, 'Pz'):6.2f} µV")
print("|r| of each component with VEOG:", np.abs(scores).round(2))
`;
}

/**
 * Real-data explorer: fit ICA on participant 13's whole recording as make_ica_data.py does, label the
 * components with ICLabel, then remove the chosen components from the demo's excerpt (0.1 Hz high-pass)
 * and measure what changed.
 */
export function explorerCode(p: { drop: number[]; winStart: number; winLen: number }): string {
  const { subject, tmin, tmax } = ERPCORE_RAW_EXCERPTS.typical;
  const drop = `[${p.drop.join(', ')}]`;
  return `${erpcoreRawLoader([subject])}
from mne.preprocessing import ICA
from mne_icalabel import label_components  # pip install mne-icalabel onnxruntime

# 1. Fit on the whole recording: average reference, a 1-100 Hz copy (ICLabel's conditions)
raw = load_erpcore_raw(${subject})
raw.apply_function(lambda x: x - np.median(x))  # DC offsets of tens of mV
raw.resample(256)
raw.set_eeg_reference("average")
raw_fit = raw.copy().filter(1.0, 100.0)
ica = ICA(n_components=None, method="picard", fit_params=dict(ortho=False, extended=True),
          max_iter="auto", rng=97)
ica.fit(raw_fit, picks="eeg")
print(ica)  # 29 components: the average reference removed one dimension
ic = label_components(raw_fit, ica, method="iclabel")
for k, (lab, p) in enumerate(zip(ic["labels"], ic["y_pred_proba"])):
    print(f"ICA{k:03d}: {lab} ({p:.2f})")

# 2. Apply to the data you analyse: the demo's excerpt, average reference, 0.1 Hz high-pass
an = erpcore_excerpt(${subject}, ${tmin}, ${tmax})
an.set_eeg_reference("average")
an.filter(0.1, None)
ica.exclude = ${drop}
clean = ica.apply(an.copy())


def rms(inst, ch, t0, t1):
    x = inst.copy().pick([ch]).crop(t0, t1).get_data()[0] * 1e6
    return np.sqrt(np.mean((x - x.mean()) ** 2))


t0, t1 = ${p.winStart}, ${p.winStart + p.winLen}
for ch in ["Fp1", "Fz", "Pz"]:
    print(f"{ch} RMS {t0}-{t1} s: {rms(an, ch, t0, t1):.1f} -> {rms(clean, ch, t0, t1):.1f} µV")

# 3. The P3 to rare stimuli (the monitor showed each stimulus 26 ms after its code)
sfreq = an.info["sfreq"]
ann = an.annotations
code = np.array([int(d) if d.isdigit() else 0 for d in ann.description])
sample = an.first_samp + np.round((ann.onset - an.first_time) * sfreq).astype(int)
rare = (code >= 11) & (code <= 55) & (code % 11 == 0)
events = np.column_stack([sample[rare] + round(0.026 * sfreq), np.zeros(rare.sum(), int),
                          np.ones(rare.sum(), int)])
for name, inst in [("before", an), ("after", clean)]:
    ev = mne.Epochs(inst, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), picks=["Fp1", "Pz"],
                    reject_by_annotation=False, preload=True, verbose="error").average()
    m = ev.copy().crop(0.3, 0.6).data.mean(axis=1) * 1e6
    print(f"rare ERP {name} ({ev.nave} trials), 300-600 ms: Fp1 {m[0]:.1f} µV, Pz {m[1]:.1f} µV")
`;
}
