/**
 * MNE-Python code for the demos on the preprocessing/artifact-gallery page, built from each demo's
 * current controls. Simulated demos are reproduced with NumPy and MNE, so the snippets run on their
 * own; band-power numbers differ slightly from the browser because the random numbers differ.
 * The real-data gallery downloads the participant's raw ERP CORE recording from OSF.
 */
import { erpcoreRawLoader } from './erpcoreRaw';

const MIXER_SIM = `import numpy as np
import mne

rng = np.random.default_rng(11)
sfreq, dur = 256.0, 10.0
n = int(sfreq * dur)
t = np.arange(n) / sfreq
ch_names = ["Fp1", "Fp2", "F7", "F8", "Cz", "T7", "T8", "O1"]


def shaped_noise(gain, rms):
    """Gaussian noise with spectral amplitude gain(f), scaled to the given RMS (µV)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    spec *= gain(np.fft.rfftfreq(n, 1 / sfreq))
    x = np.fft.irfft(spec, n)
    return rms * x / np.sqrt(np.mean(x**2))


def bump(t0, width):
    """Raised-cosine pulse of the given width (s), centred on t0."""
    u = np.abs(t - t0) < width / 2
    return np.where(u, 0.5 + 0.5 * np.cos(2 * np.pi * (t - t0) / width), 0.0)


# Background: 1/f noise in every channel plus a posterior alpha rhythm (µV).
alpha_w = np.array([0.1, 0.1, 0.15, 0.15, 0.5, 0.3, 0.3, 1.0])
alpha = shaped_noise(lambda f: np.exp(-0.5 * ((f - 10) / 0.8) ** 2), 1.0)
background = np.array([
    shaped_noise(lambda f: np.where(f > 0.3, 1 / np.maximum(f, 0.3) ** 0.9, 0), 7.0)
    + 9 * alpha_w[c] * alpha for c in range(len(ch_names))
])

# Artifact time courses (µV) and channel weights (Fp1, Fp2, F7, F8, Cz, T7, T8, O1).
ramp = lambda t0: np.clip((t - t0) / 0.04, 0, 1)
spike = lambda t0, s: s * 18 * ((t - t0) / 0.006) * np.exp(-0.5 * ((t - t0) / 0.006) ** 2)
phase = ((t + 0.3) % 0.88) / 0.88  # cardiac cycle, 68 beats per minute
env = np.where((t >= 7.2) & (t <= 8.4), np.sqrt(np.abs(np.sin(np.pi * (t - 7.2) / 1.2))), 0)
artifacts = {
    "blink": (110 * (bump(1.6, 0.32) + bump(6.3, 0.32)), [1, 1, 0.45, 0.45, 0.15, 0.08, 0.08, -0.05]),
    "saccade": (45 * (ramp(3.4) - ramp(4.6)) + spike(3.4, 1) + spike(4.6, -1), [-0.35, 0.35, -1, 1, 0, -0.3, 0.3, 0]),
    "muscle": (40 * env * shaped_noise(lambda f: np.where(f < 20, (f / 20) ** 3, 1.0), 1.0), [0.15, 0.15, 0.6, 0.6, 0.05, 1, 1, 0.1]),
    "ecg": (9 * (np.exp(-0.5 * ((phase - 0.3) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((phase - 0.33) / 0.015) ** 2)
                 + 0.25 * np.exp(-0.5 * ((phase - 0.6) / 0.05) ** 2)), [0.2, -0.1, 0.4, -0.2, 0.1, 1, -0.5, 0.3]),
    "line": (18 * np.sin(2 * np.pi * LINE_HZ * t + 0.7), [0.15] * 6 + [1, 0.15]),
    "drift": (70 * (np.sin(2 * np.pi * 0.12 * t + 0.5) + 0.6 * np.sin(2 * np.pi * 0.31 * t + 2)) / 1.6, [0.2, 0.1, 1, 0.2, 0, 0.6, 0.1, 0]),
    "pop": (np.where(t >= 9.0, 160 * np.exp(-(t - 9.0) / 0.25), 0), [0, 0, 0, 0, 0, 0, 0, 1]),
}
`;

/** Artifact mixer: simulate, add the chosen artifacts, plot and compare band power at one channel. */
export function agMixerCode(p: { on: string[]; line: number; channel: string }) {
  const on = p.on.length ? p.on.map((s) => `"${s}"`).join(', ') : '';
  return `${MIXER_SIM.replace('LINE_HZ', String(p.line))}
selected = [${on}]
data = background.copy()
for name in selected:
    course, weights = artifacts[name]
    data += np.outer(weights, course)

info = mne.create_info(ch_names, sfreq, "eeg")
raw = mne.io.RawArray(data * 1e-6, info)  # MNE works in volts
raw.plot(duration=10, scalings=dict(eeg=50e-6))

# Welch spectra (2 s Hann segments, 50% overlap) at ${p.channel}, with and without the artifacts.
ch = ch_names.index("${p.channel}")
kw = dict(sfreq=sfreq, n_fft=512, n_per_seg=512, n_overlap=256, window="hann")
psd_dirty, freqs = mne.time_frequency.psd_array_welch(data[ch], **kw)
psd_clean, _ = mne.time_frequency.psd_array_welch(background[ch], **kw)
bands = {"delta": (0.1, 4, False), "theta": (4, 8, False), "alpha": (8, 13, False),
         "beta": (13, 30, True), "gamma": (30, 80, True)}  # COBIDAS edges
for name, (lo, hi, incl) in bands.items():
    sel = (freqs >= lo) & ((freqs <= hi) if incl else (freqs < hi))
    change = 10 * np.log10(psd_dirty[sel].mean() / psd_clean[sel].mean())
    print(f"{name}: {change:+.1f} dB")
`;
}

/** Whitham et al. (2007), simulated: model spectra with and without EMG. */
export function agParalysisCode(p: { site: string; gain: number }) {
  return `import numpy as np

# Model spectra (µV²/Hz), as in the demo: brain activity (1/f background + alpha peak) and a
# broadband EMG component that rises above about 20 Hz. Neuromuscular blockade removes the EMG.
f = np.arange(1, 100.5, 0.5)
brain = 40 / f**1.6 + 6 * np.exp(-0.5 * ((f - 10) / 1.5) ** 2)
emg_shape = (f / 20) ** 4 / (1 + (f / 20) ** 4) / (1 + (f / 200) ** 2)
emg = ${p.gain} * emg_shape  # ${p.site}

unparalysed = brain + emg
paralysed = brain
ratio = unparalysed / paralysed
for f0 in (10, 20, 40, 80):
    print(f"{f0} Hz: {ratio[f == f0][0]:.1f} times more power without paralysis")
`;
}

/** Real-data gallery snippets: participant, window in the recording (s), channels shown, spectrum channel. */
const SNIPPETS: Record<string, { subject: number; t: [number, number]; show: string[]; ch: string }> = {
  blink: { subject: 13, t: [159, 165], show: ['Fp1', 'Fp2', 'F3', 'Fz', 'F4', 'Cz', 'Pz', 'VEOG'], ch: 'Fp1' },
  hsaccade: { subject: 13, t: [2, 8], show: ['F7', 'F8', 'Fp1', 'Fp2', 'HEOG', 'VEOG'], ch: 'HEOG' },
  muscle: { subject: 4, t: [439, 446], show: ['Fp1', 'Fp2', 'F7', 'F8', 'C5', 'C6', 'P7', 'P8', 'O1', 'O2', 'HEOG', 'VEOG'], ch: 'F8' },
  line_noise: { subject: 31, t: [100, 104], show: ['F3', 'Fz', 'F4', 'C3', 'Cz', 'C4'], ch: 'C4' },
  drift: { subject: 13, t: [160, 190], show: ['Fp1', 'Fp2', 'F3', 'Fz', 'F4', 'FCz', 'Cz', 'Pz', 'VEOG'], ch: 'Fz' },
  pop: { subject: 30, t: [223, 228], show: ['P3', 'Pz', 'PO7', 'PO3', 'C3', 'CPz'], ch: 'P3' },
  movement: {
    subject: 30,
    t: [161, 167],
    show: ['Fp1', 'Fp2', 'F7', 'F3', 'FC3', 'C3', 'Fz', 'Cz', 'F8', 'C4', 'C5', 'C6', 'P7', 'P8', 'O1', 'HEOG', 'VEOG'],
    ch: 'Fp1',
  },
  electrode_failure: { subject: 35, t: [205, 235], show: ['PO7', 'PO3', 'O1', 'Oz', 'Pz', 'P3'], ch: 'PO3' },
};

/** Real-data gallery: one labelled snippet, its traces with bipolar EOG, spectrum and scalp maps. */
export function agGalleryCode(p: { id: string; ref: 'p9p10' | 'average'; hp: boolean }) {
  const s = SNIPPETS[p.id] ?? SNIPPETS.blink;
  const show = s.show.map((c) => `"${c}"`).join(', ');
  return `${erpcoreRawLoader([s.subject])}

raw = erpcore_excerpt(${s.subject}, ${s.t[0]}, ${s.t[1]})  # 256 Hz, as recorded
raw.set_eeg_reference(${p.ref === 'p9p10' ? '["P9", "P10"]' : '"average"'})  # EOG channels are left alone

# Bipolar EOG as the ERP CORE authors computed it.
heog = raw.get_data(picks="HEOG_left") - raw.get_data(picks="HEOG_right")
veog = raw.get_data(picks="VEOG_lower") - raw.get_data(picks="Fp2")
eog = mne.io.RawArray(np.r_[heog, veog], mne.create_info(["HEOG", "VEOG"], raw.info["sfreq"], "eog"), verbose="error")
raw.add_channels([eog], force_update_info=True)
${p.hp ? 'raw.filter(0.1, None, verbose="error")  # for display only (the snippet is shorter than the filter)\n' : ''}
show = [${show}]
raw.plot(picks=show, scalings=dict(eeg=100e-6, eog=200e-6), duration=raw.times[-1])

# Spectrum of one channel (2 s Hann windows, 50% overlap)
raw.compute_psd(picks=["${s.ch}"], fmax=100, n_fft=512, n_per_seg=512, n_overlap=256).plot(picks=["${s.ch}"])

# Scalp maps: at the largest deflection of ${s.ch}, and of 30-100 Hz and 57-63 Hz RMS (dB re median channel)
eeg = raw.copy().pick("eeg")
x = raw.get_data(picks="${s.ch}")[0]
m0 = int(0.3 * raw.info["sfreq"])  # ignore the edges, where the display filter rings
i = m0 + np.argmax(${p.id === 'pop' ? 'np.abs(np.diff(x, prepend=x[0]))' : 'np.abs(x)'}[m0:-m0])
print(f"largest deflection of ${s.ch} at {raw.times[i]:.2f} s in the snippet")
mne.viz.plot_topomap(eeg.get_data()[:, i] * 1e6, eeg.info, names=eeg.ch_names)
for lo, hi in ((30, 100), (57, 63)):
    band = eeg.copy().filter(lo, hi, verbose="error").get_data()
    rms = np.sqrt(np.mean(band**2, axis=1))
    mne.viz.plot_topomap(20 * np.log10(rms / np.median(rms)), eeg.info, names=eeg.ch_names, cmap="RdBu_r")
`;
}
