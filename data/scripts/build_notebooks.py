"""Build the companion notebooks in notebooks/ from the cell sources below.

Run from the repository root:  python data/scripts/build_notebooks.py
Notebooks are committed without outputs; CI executes them to check they run.
"""

from pathlib import Path

import nbformat as nbf

COLAB = "https://colab.research.google.com/github/mpcoll/eeg_encyclopedia/blob/main/"


def morlet_wavelets():
    path = "notebooks/analysis/morlet-wavelets.ipynb"
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [
        md(f"""# Morlet wavelets on real EEG

Companion notebook for the [Morlet wavelets](https://mpcoll.github.io/eeg_encyclopedia/analysis/morlet-wavelets/)
page of the EEG Encyclopedia. [Open in Colab]({COLAB}{path})

We use the [PhysioNet **EEG Motor Movement/Imagery** dataset](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004; Goldberger et al., 2000):
participants opened and closed their left or right fist for ~4 s after a cue. Movement is accompanied by a
decrease in mu and beta power over the contralateral motor cortex (event-related desynchronization), followed
by a beta increase after the movement stops (Pfurtscheller & Lopes da Silva, 1999).

The data (~25 MB for 3 participants) are downloaded by MNE the first time the notebook runs."""),
        code("""import importlib.util, subprocess, sys
if importlib.util.find_spec("mne") is None:  # e.g. on Colab
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mne"])

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci
from mne.time_frequency import fwhm

mne.set_log_level("warning")
print("MNE", mne.__version__)"""),
        md("""## Load and epoch the data

Three participants, the three runs with real (not imagined) fist movements. Average reference, 1–35 Hz
band-pass, and epochs from −2.5 to 7 s around each cue: long enough that wavelet edge effects stay
outside the −1 to 6 s window we will look at."""),
        code("""SUBJECTS = [1, 2, 3]
RUNS = [3, 7, 11]  # open/close left or right fist


def load_subject(subject):
    files = eegbci.load_data(subject, RUNS, update_path=False)
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    eegbci.standardize(raw)
    return raw


epochs_list = []
for subject in SUBJECTS:
    raw = load_subject(subject)
    raw.set_eeg_reference("average")
    raw.filter(1.0, 35.0)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 2, "T2": 3})
    epochs_list.append(
        mne.Epochs(raw, events, event_id={"left": 2, "right": 3}, tmin=-2.5, tmax=7.0,
                   baseline=None, picks=["C3", "C4"], preload=True)
    )
for ep in epochs_list:
    ep.set_annotations(None)  # annotations are not needed after epoching
epochs = mne.concatenate_epochs(epochs_list)
epochs"""),
        md("""## Wavelet parameters

30 log-spaced frequencies from 4 to 35 Hz, with the number of cycles increasing from 3 to 10. Always print the
resolution you get: this is what you should report."""),
        code("""freqs = np.logspace(np.log10(4), np.log10(35), 30)
n_cycles = np.geomspace(3, 10, len(freqs))

for f, n in zip(freqs[[0, 15, -1]], n_cycles[[0, 15, -1]]):
    print(f"{f:5.1f} Hz: {n:4.1f} cycles -> temporal FWHM {fwhm(f, n) * 1e3:4.0f} ms, "
          f"spectral FWHM {2 * np.sqrt(2 * np.log(2)) * f / n:4.1f} Hz")"""),
        md("""## Time-frequency maps for right-hand movements

Total power (wavelets applied to single trials, then averaged), shown as log10 ratio to a −1.5 to −0.5 s
baseline. Expect a stronger mu/beta decrease at C3 (contralateral to the right hand) than at C4."""),
        code("""power, itc = epochs["right"].compute_tfr(
    method="morlet", freqs=freqs, n_cycles=n_cycles, average=True, return_itc=True
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
for ax, ch in zip(axes, ["C3", "C4"]):
    power.plot(picks=ch, baseline=(-1.5, -0.5), mode="logratio", tmin=-1.0, tmax=6.0,
               vlim=(-0.3, 0.3), cmap="RdBu_r", axes=ax, show=False, colorbar=ch == "C4")
    ax.set_title(f"{ch}, right fist")
    for t in (0, 4.1):
        ax.axvline(t, color="k", lw=0.8, ls="--")
plt.show()"""),
        md("""## The number of cycles changes the picture

The same C3 data with 3 cycles, 10 cycles and the 3 → 10 ramp. With 3 cycles the beta changes are sharp in time
but smeared across frequencies; with 10 cycles the frequency bands are crisp but onsets and offsets are blurred."""),
        code("""settings = {"3 cycles": 3.0, "10 cycles": 10.0, "3 → 10 cycles": n_cycles}
fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", sharey=True)
for ax, (label, nc) in zip(axes, settings.items()):
    p = epochs["right"].compute_tfr(method="morlet", freqs=freqs, n_cycles=nc, average=True)
    p.plot(picks="C3", baseline=(-1.5, -0.5), mode="logratio", tmin=-1.0, tmax=6.0,
           vlim=(-0.3, 0.3), cmap="RdBu_r", axes=ax, show=False, colorbar=False)
    ax.set_title(f"C3, {label}")
plt.show()"""),
        md("""## Band power over time

Averaging the baseline-normalized map within a band gives a time course that is easier to compare across
conditions and electrodes."""),
        code("""def band_course(tfr, ch, lo, hi):
    tfr = tfr.copy().apply_baseline((-1.5, -0.5), mode="logratio")
    sel = (tfr.freqs >= lo) & (tfr.freqs <= hi)
    return 10 * tfr.get_data(picks=ch)[0, sel].mean(0)  # log10 ratio -> dB


power_left = epochs["left"].compute_tfr(method="morlet", freqs=freqs, n_cycles=n_cycles, average=True)
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
for tfr, cond, ls in [(power, "right fist", "-"), (power_left, "left fist", "--")]:
    ax.plot(tfr.times, band_course(tfr, "C3", 15, 25), ls=ls, label=f"C3 beta, {cond}")
ax.axhline(0, color="gray", lw=0.8)
for t in (0, 4.1):
    ax.axvline(t, color="k", lw=0.8, ls=":")
ax.set(xlim=(-1, 6), xlabel="Time (s)", ylabel="Beta power (dB)")
ax.legend()
plt.show()"""),
        md("""## References

- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation, 101*(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215
- Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: Basic principles. *Clinical Neurophysiology, 110*(11), 1842–1857. https://doi.org/10.1016/S1388-2457(99)00141-8
- Schalk, G., et al. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering, 51*(6), 1034–1043. https://doi.org/10.1109/TBME.2004.827072
- Cohen, M. X. (2019). A better way to define and describe Morlet wavelets for time-frequency analysis. *NeuroImage, 199*, 81–86. https://doi.org/10.1016/j.neuroimage.2019.05.048"""),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print("Wrote", path)


if __name__ == "__main__":
    morlet_wavelets()
