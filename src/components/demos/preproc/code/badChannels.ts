/**
 * MNE-Python code for the demos on the preprocessing/bad-channels page, built from each demo's
 * current controls. Every snippet downloads the raw ERP CORE recording it needs from OSF.
 */
import { ERPCORE_RAW_EXCERPTS, erpcoreRawLoader } from './erpcoreRaw';

const excerpt = (label: keyof typeof ERPCORE_RAW_EXCERPTS) => {
  const e = ERPCORE_RAW_EXCERPTS[label];
  return `erpcore_excerpt(${e.subject}, ${e.tmin}, ${e.tmax})`;
};

const REF_LINE: Record<string, string> = {
  p9p10: 'raw.set_eeg_reference(["P9", "P10"])  # the authors\' reference for the P3',
  average: 'raw.set_eeg_reference("average")',
  none: '# as recorded: BioSemi channels are relative to the CMS/DRL circuit, not re-referenced',
};

/** Detector dashboard: pyprep's NoisyChannels with the demo's thresholds. */
export function bcDetectorCode(p: { subject: number; ref: string; deviation: number; hf: number; corr: number; ransac: boolean }) {
  const label = p.subject === 31 ? 'badchan' : 'typical';
  return `${erpcoreRawLoader([p.subject])}
from pyprep.find_noisy_channels import NoisyChannels  # pip install pyprep

raw = ${excerpt(label)}  # 150 s at 256 Hz, as recorded
raw.pick("eeg")  # the 30 scalp channels
${REF_LINE[p.ref]}

# do_detrend=True removes slow drifts (1 Hz high-pass) before the metrics are computed.
nc = NoisyChannels(raw, do_detrend=True, random_state=42)
nc.find_bad_by_nan_flat()
nc.find_bad_by_deviation(deviation_threshold=${p.deviation.toFixed(1)})
nc.find_bad_by_hfnoise(HF_zscore_threshold=${p.hf.toFixed(1)})
nc.find_bad_by_correlation(correlation_threshold=${p.corr.toFixed(2)}, frac_bad=0.01)
${p.ransac ? 'nc.find_bad_by_ransac()  # random 25% subsets of the other channels, 5 s windows\n' : ''}for criterion, chans in nc.get_bads(as_dict=True).items():
    if chans:
        print(f"{criterion}: {chans}")

# Mark them and interpolate (spherical splines)
raw.info["bads"] = nc.get_bads()
raw.interpolate_bads(reset_bads=True)  # origin="auto": a sphere fitted to the electrodes
`;
}

/** Interpolation accuracy: drop a channel (and its nearest neighbours) and compare. */
export function bcInterpCode(p: { target: string; k: number }) {
  return `${erpcoreRawLoader([ERPCORE_RAW_EXCERPTS.typical.subject])}

raw = ${excerpt('typical')}.pick("eeg")
raw.filter(1.0, 40.0)
names = raw.ch_names
_, origin, _ = mne.bem.fit_sphere_to_headshape(raw.info, units="m")  # what origin="auto" uses
pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(names))]) - origin
pos /= np.linalg.norm(pos, axis=1, keepdims=True)


def interpolation_error(target, k):
    """Interpolate target from all channels except itself and its k nearest neighbours."""
    i = names.index(target)
    removed = [names[j] for j in np.argsort(-(pos @ pos[i]))[1 : k + 1]]
    out = [target] + removed
    keep = [c for c in names if c not in out]
    ref = raw.copy().set_eeg_reference(keep, verbose="error")  # average of the channels kept
    truth = ref.get_data(picks=target)[0]
    ref.info["bads"] = out
    ref.interpolate_bads(reset_bads=False, origin=origin, verbose="error")
    est = ref.get_data(picks=target)[0]
    r = np.corrcoef(est, truth)[0, 1]
    rel = np.sqrt(np.mean((est - truth) ** 2) / np.mean(truth**2))
    return r, rel, removed


r, rel, removed = interpolation_error("${p.target}", ${p.k})
print(f"${p.target} (also removed: {removed}): r = {r:.2f}, relative error = {100 * rel:.0f}%")
errors = {c: interpolation_error(c, ${p.k})[1] for c in names}
worst = max(errors, key=errors.get)
print(f"median over channels: {100 * np.median(list(errors.values())):.0f}%, "
      f"worst: {worst} ({100 * errors[worst]:.0f}%)")
`;
}

/** Bridging: simulate a bridge between two channels and run compute_bridged_electrodes. */
export function bcBridgeCode(p: { pair: [string, string]; mix: number }) {
  return `${erpcoreRawLoader([ERPCORE_RAW_EXCERPTS.typical.subject])}
from mne.preprocessing import compute_bridged_electrodes

raw = ${excerpt('typical')}.pick("eeg")

# Simulate a gel bridge: each of the two electrodes records a mixture of both sites.
a, b, mix = "${p.pair[0]}", "${p.pair[1]}", ${p.mix.toFixed(2)}
ia, ib = raw.ch_names.index(a), raw.ch_names.index(b)
data = raw.get_data()
xa, xb = data[ia].copy(), data[ib].copy()
data[ia] = (1 - mix / 2) * xa + mix / 2 * xb
data[ib] = (1 - mix / 2) * xb + mix / 2 * xa
raw = mne.io.RawArray(data, raw.info, verbose="error")

# Electrical distance = variance of the difference of two channels (0.5-30 Hz, 2 s epochs, µV²).
bridged_idx, ed_matrix = compute_bridged_electrodes(raw)
print("bridged:", [(raw.ch_names[i], raw.ch_names[j]) for i, j in bridged_idx])
print(f"median ED {a}-{b}: {np.nanmedian(ed_matrix[:, min(ia, ib), max(ia, ib)]):.2f} µV²")
mne.viz.plot_bridged_electrodes(raw.info, bridged_idx, ed_matrix, title="Bridged electrodes",
                                topomap_args=dict(vlim=(None, 5)))
`;
}

/** Classic result: plain average vs PREP-style robust average reference. */
export function bcPrepCode(p: { extra: string | null; amp: number; authors: boolean }) {
  const inject = p.extra
    ? `
# Make ${p.extra} bad: 2 s bursts of noise (${p.amp} µV RMS) every 10 s.
rng = np.random.default_rng(5)
t = raw.times
burst = (t % 10 < 2) * rng.standard_normal(t.size) * ${p.amp}e-6
data = raw.get_data()
data[raw.ch_names.index("${p.extra}")] += burst
raw = mne.io.RawArray(data, raw.info, verbose="error")
`
    : '';
  return `${erpcoreRawLoader([ERPCORE_RAW_EXCERPTS.badchan.subject])}
from pyprep.find_noisy_channels import NoisyChannels  # pip install pyprep

raw = ${excerpt('badchan')}.pick("eeg")
raw.filter(1.0, None)  # PREP's detection works on high-passed data
${inject}X = raw.get_data()


def noisy(ref_signal):
    """Channels flagged by deviation, HF noise or correlation after subtracting ref_signal."""
    r = mne.io.RawArray(X - ref_signal, raw.info, verbose="error")
    nc = NoisyChannels(r, do_detrend=False)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation()
    nc.find_bad_by_hfnoise()
    nc.find_bad_by_correlation()
    return set(nc.get_bads())


def mean_with_interpolation(bads):
    tmp = raw.copy()
    tmp.info["bads"] = sorted(bads)
    tmp.interpolate_bads(reset_bads=True, verbose="error")
    return tmp.get_data().mean(axis=0)


${p.authors ? `# The channels the ERP CORE authors interpolated${p.extra ? ', plus the one made bad above' : ''}
bads = {"F3", "C4"${p.extra ? `, "${p.extra}"` : ''}}` : `# PREP-style robust reference, simplified (no RANSAC): start from the median, then iterate.
bads = noisy(np.median(X, axis=0))
for _ in range(3):
    ref = mean_with_interpolation(bads)
    new = bads | noisy(ref)
    if new == bads:
        break
    bads = new`}
robust = mean_with_interpolation(bads)
average = X.mean(axis=0)
print("interpolated for the robust reference:", sorted(bads))
print(f"correlation of the two reference signals: {np.corrcoef(average, robust)[0, 1]:.3f}")

cz = raw.ch_names.index("Cz")
kw = dict(sfreq=raw.info["sfreq"], n_fft=512, n_per_seg=512, n_overlap=256, window="hann", verbose="error")
psd_avg, freqs = mne.time_frequency.psd_array_welch(X[cz] - average, **kw)
psd_rob, _ = mne.time_frequency.psd_array_welch(X[cz] - robust, **kw)
k60 = np.argmin(np.abs(freqs - 60))
print(f"60 Hz power at Cz: {psd_avg[k60] / psd_rob[k60]:.1f} times higher with the average reference")
`;
}
