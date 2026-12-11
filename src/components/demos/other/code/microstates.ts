/**
 * Python code panels for the microstates page (MNE-Python + pycrostates). The preprocessing is
 * that of data/scripts/make_microstates_data.py, which produced the demo data; the algorithms in
 * src/lib/dsp/microstates.ts are tested against pycrostates in
 * data/scripts/make_microstates_fixtures.py.
 */

const PREP_PY = `import numpy as np
import mne
from mne.datasets import eegbci
from pycrostates.cluster import ModKMeans
from pycrostates.preprocessing import extract_gfp_peaks

RUN = {"open": 1, "closed": 2}  # EEGBCI baseline runs


def load(subject, cond):
    (fname,) = eegbci.load_data(subject, [RUN[cond]], update_path=False)
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)
    raw.set_montage("standard_1005")
    raw.set_eeg_reference("average")      # microstate maps need the average reference
    raw.filter(2.0, 20.0)                  # the usual 2-20 Hz band
    raw.resample(128.0)
    raw.crop(0, 60.0, include_tmax=False)
    # crude artifact screen: mark stretches whose GFP exceeds 3 x its median (+/- 100 ms)
    gfp = raw.get_data().std(axis=0)
    over = np.convolve(gfp > 3 * np.median(gfp), np.ones(2 * 13 + 1), "same") > 0
    edges = np.flatnonzero(np.diff(np.r_[0, over.astype(int), 0])).reshape(-1, 2) / 128.0
    raw.set_annotations(mne.Annotations(edges[:, 0], edges[:, 1] - edges[:, 0], "BAD_gfp"))
    return raw
`;

export function msExplorerCode(p: { cond: 'open' | 'closed'; k: number; factor: number; half: number }): string {
  return `${PREP_PY}

raw = load(subject=2, cond="${p.cond}").crop(5.0, 30.0, include_tmax=False)  # the 25 s of the demo

# 1. GFP peaks of the good samples (BAD_ stretches are left out)
peaks = extract_gfp_peaks(raw, min_peak_distance=2)
print(peaks.get_data().shape[1], "GFP peaks")

# 2. Modified k-means: polarity-invariant, best of n_init random starts by GEV
gevs = {}
for k in range(2, 9):
    km = ModKMeans(n_clusters=k, n_init=100, max_iter=300, tol=1e-6, random_state=42)
    km.fit(peaks)
    gevs[k] = km.GEV_
print({k: round(100 * float(g), 1) for k, g in gevs.items()})  # GEV (%) against k

km = ModKMeans(n_clusters=${p.k}, n_init=100, max_iter=300, tol=1e-6, random_state=42)
km.fit(peaks)
km.plot()  # class maps; order and polarity are arbitrary: reorder_clusters / invert_polarity

# 3. Back-fit the maps to every sample, with temporal smoothing
segmentation = km.predict(raw, factor=${p.factor}, half_window_size=${p.half}, reject_edges=True,
                          reject_by_annotation=True)
params = segmentation.compute_parameters(norm_gfp=True)
for i in range(${p.k}):
    print(i, f"{1000 * params[f'{i}_meandurs']:.0f} ms",
          f"{params[f'{i}_occurrences']:.2f}/s", f"{100 * params[f'{i}_timecov']:.1f}%")
T = segmentation.compute_transition_matrix(stat="probability", ignore_repetitions=True)
segmentation.plot(tmin=8, tmax=12)  # GFP coloured by class`;
}

export function msGroupCode(): string {
  return `${PREP_PY}
from pycrostates.io import ChData

# Two-step clustering: individual maps first, then the maps of all participants
individual = []
for subject in range(1, 21):
    for cond in ("open", "closed"):
        raw = load(subject, cond)  # (bad channels of participants 3 and 4 interpolated first)
        km = ModKMeans(n_clusters=4, n_init=100, max_iter=300, tol=1e-6, random_state=42)
        km.fit(extract_gfp_peaks(raw, min_peak_distance=2))
        individual.append(km.cluster_centers_)
maps = np.vstack(individual).T  # channels x (participants x conditions x 4)
group = ModKMeans(n_clusters=4, n_init=100, max_iter=300, tol=1e-6, random_state=42)
group.fit(ChData(maps, raw.info))
group.reorder_clusters(order=[0, 3, 2, 1])  # chosen by eye to follow the A-D convention
group.rename_clusters(new_names=["A", "B", "C", "D"])

# Back-fit the group maps to every recording, then compare conditions per participant
rows = []
for subject in range(1, 21):
    for cond in ("open", "closed"):
        seg = group.predict(load(subject, cond), factor=10, half_window_size=5,
                            reject_edges=True, reject_by_annotation=True)
        rows.append(dict(subject=subject, cond=cond, **seg.compute_parameters(norm_gfp=True)))`;
}
