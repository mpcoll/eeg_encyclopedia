"""Reference values from SciPy and MNE-Python for src/lib/dsp/resample.ts.

Run from the repository root:
    python data/scripts/make_resampling_fixtures.py

Writes src/lib/dsp/__tests__/fixtures/resample_mne.json.
"""

import json
from pathlib import Path

import mne
import numpy as np
import scipy
from scipy import signal

OUT = Path("src/lib/dsp/__tests__/fixtures/resample_mne.json")
rng = np.random.default_rng(3)
x = np.cumsum(rng.standard_normal(150)) + 5 * np.sin(np.arange(150) / 3.0)

cases = []
for up, down in [(1, 2), (2, 5), (3, 2), (1, 4)]:
    cases.append(
        dict(
            up=up,
            down=down,
            scipy_poly_constant=signal.resample_poly(x, up, down).tolist(),
            mne_poly_raw=mne.filter.resample(x, up, down, method="polyphase", pad="reflect").tolist(),
            mne_poly_edge=mne.filter.resample(x, up, down, method="polyphase", pad="edge").tolist(),
            mne_fft_raw=mne.filter.resample(x, up, down, method="fft", npad="auto", pad="reflect_limited").tolist(),
            mne_fft_edge=mne.filter.resample(x, up, down, method="fft", npad="auto", pad="edge").tolist(),
            mne_fft_npad0=mne.filter.resample(x, up, down, method="fft", npad=0).tolist(),
        )
    )

fixture = {
    "mne_version": mne.__version__,
    "scipy_version": scipy.__version__,
    "x": x.tolist(),
    "firwin_41_0p5_kaiser5": signal.firwin(41, 0.5, window=("kaiser", 5.0)).tolist(),
    "kaiser_9_5": signal.get_window(("kaiser", 5.0), 9, fftbins=False).tolist(),
    "cases": cases,
}
OUT.write_text(json.dumps(fixture))
print("wrote", OUT)
