"""Reference values from the specparam package for testing src/lib/dsp/specparam.ts.

Run from the repository root after make_eegbci_rest_data.py:
    python data/scripts/make_specparam_fixtures.py

Writes src/lib/dsp/__tests__/fixtures/specparam_ref.json: Welch spectra of a few resting-state
recordings (and one simulated spectrum), the settings, and specparam's fitted parameters.

Needs the specparam package, which is not in data/requirements.txt because CI does not run
this script (the fixture is committed). Install it separately: pip install --pre specparam
(fixture made with 2.0.0rc7).
"""

import json
from pathlib import Path

import numpy as np
import specparam
from mne.time_frequency import psd_array_welch
from specparam import SpectralModel

OUT = Path("src/lib/dsp/__tests__/fixtures/specparam_ref.json")
meta = json.loads(Path("public/data/eegbci_rest.json").read_text())
n_s, n_t = len(meta["subjects"]), meta["n_times"]
sfreq = meta["sfreq"]


def recording(cond, subject_index, ch):
    # One file per channel, [condition][subject][time] (data/scripts/make_eegbci_rest_data.py).
    ints = np.fromfile(f"public/data/eegbci_rest_{ch}.bin", dtype="<i2").reshape(len(meta["conditions"]), n_s, n_t)
    c = meta["conditions"].index(cond)
    k = meta["channels"].index(ch)
    return ints[c, subject_index].astype(float) * meta["scale_uv"][cond][subject_index][k]


cases = []
for name, cond, s, ch, frange, settings in [
    ("s1_O1_closed_fixed", "closed", 0, "O1", [2, 40], dict(peak_width_limits=[1, 8], max_n_peaks=6, min_peak_height=0.05, aperiodic_mode="fixed")),
    ("s3_Cz_open_fixed_defaults", "open", 2, "Cz", [1, 45], dict(aperiodic_mode="fixed")),
    ("s2_Pz_closed_knee", "closed", 1, "Pz", [1, 45], dict(peak_width_limits=[1, 8], max_n_peaks=6, aperiodic_mode="knee")),
    ("s7_F3_open_fixed", "open", 6, "F3", [3, 40], dict(peak_width_limits=[1, 8], max_n_peaks=4, min_peak_height=0.1, aperiodic_mode="fixed")),
]:
    psd, f = psd_array_welch(recording(cond, s, ch), sfreq, fmin=frange[0], fmax=frange[1], n_fft=int(2 * sfreq), n_overlap=int(sfreq), verbose="error")
    fm = SpectralModel(verbose=False, **settings)
    fm.fit(f, psd, frange)
    m = fm.results.metrics.results
    cases.append({
        "name": name,
        "freqs": fm.data.freqs.tolist(),
        "power": fm.data.power_spectrum.tolist(),  # log10
        "settings": settings,
        "aperiodic": fm.get_params("aperiodic").tolist(),
        "peaks": np.atleast_2d(fm.get_params("periodic")).tolist(),
        "r_squared": float(m["gof_rsquared"]),
        "error": float(m["error_mae"]),
    })
    print(name, np.round(fm.get_params("aperiodic"), 3), np.round(np.atleast_2d(fm.get_params("periodic")), 2).tolist(), round(m["gof_rsquared"], 4))

OUT.write_text(json.dumps({"specparam_version": specparam.__version__, "cases": cases}))
print(f"Wrote {OUT}")
