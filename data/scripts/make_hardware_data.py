"""What the amplifier recorded: DC offsets, drift and spectra of the raw ERP CORE files.

Data for the design-recording/hardware page. The ERP CORE (Kappenman et al., 2021,
doi:10.1016/j.neuroimage.2020.117465) shares the raw continuous recordings of its 40 participants.
As the paper states (section 2.3), they were recorded with a BioSemi ActiveTwo system with active
electrodes, CMS at PO1 and DRL at PO2, "low-pass filtered using a fifth order sinc filter with a
half-power cutoff at 204.8 Hz and then digitized at 1024 Hz with 24 bits of resolution", in
single-ended mode (each electrode against the CMS/DRL circuit, no reference electrode), and the
README states that the system records at DC (no hardware high-pass filter).

For each of the 40 raw P3 recordings, the 30 scalp channels, as recorded (single-ended):
  * offset_mv: the median of each channel over the whole recording (mV);
  * drift_mv:  the range (max - min) of the 1-s means of each channel over the recording (mV);
  * spectra:   Welch amplitude spectral density (2-s Hann windows, 50% overlap, each window's mean
               removed), single-ended and after re-referencing to the average of the 30 scalp
               channels; median over channels per participant, then the median and quartiles over
               participants; plus the 60-Hz line amplitude per participant;
  * one participant's 1-s means of every scalp channel (single-ended), for the drift plot.

Run from the repository root (needs the raw P3 files; fetched from osf.io if missing, ~70 MB each):

    python data/scripts/make_hardware_data.py --out public/data

Output: public/data/hw_erpcore_amp.json
Licence: CC BY-SA 4.0 (License.txt shipped with the ERP CORE), "ERP CORE by Emily S. Kappenman and
Steven J. Luck" (doi:10.18115/D5JW4R).
"""

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).parent))
from make_erpcore_data import PARADIGMS, osf_tree  # noqa: E402
from make_erpcore_raw_data import ATTRIBUTION, EEG, LICENCE, raw_path  # noqa: E402

DRIFT_SUBJECT = 13
NPERSEG = 2048  # 2 s at 1024 Hz -> 0.5 Hz resolution


def r(x, d):
    return [round(float(v), d) for v in np.asarray(x).ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    args = ap.parse_args()
    mne.set_log_level("error")
    tree = osf_tree("P3", PARADIGMS["P3"]["node"])
    offsets, drifts, asd_se, asd_avg, line_se, line_avg, durations = [], [], [], [], [], [], []
    drift_trace = None
    freqs = None
    for s in range(1, 41):
        raw = mne.io.read_raw_eeglab(raw_path(s, tree), preload=True)
        assert raw.info["sfreq"] == 1024
        x = raw.get_data(picks=EEG) * 1e6  # µV, single-ended
        n1 = x.shape[1] // 1024
        sec = x[:, : n1 * 1024].reshape(len(EEG), n1, 1024).mean(axis=2)
        offsets.append(np.median(x, axis=1) / 1000)
        drifts.append((sec.max(axis=1) - sec.min(axis=1)) / 1000)
        durations.append(x.shape[1] / 1024)
        if s == DRIFT_SUBJECT:
            drift_trace = sec / 1000
        avg = x - x.mean(axis=0, keepdims=True)
        f, p_se = welch(x, fs=1024, window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2, detrend="constant")
        _, p_avg = welch(avg, fs=1024, window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2, detrend="constant")
        freqs = f
        asd_se.append(np.median(np.sqrt(p_se), axis=0))
        asd_avg.append(np.median(np.sqrt(p_avg), axis=0))
        k60 = int(np.argmin(np.abs(f - 60)))
        line_se.append(float(np.median(np.sqrt(p_se[:, k60]))))
        line_avg.append(float(np.median(np.sqrt(p_avg[:, k60]))))
        print(f"participant {s}: {x.shape[1] / 1024:.0f} s, |offset| median {np.median(np.abs(offsets[-1])):.1f} mV, "
              f"60 Hz {line_se[-1]:.2f} -> {line_avg[-1]:.3f} µV/√Hz")
    asd_se = np.array(asd_se)
    asd_avg = np.array(asd_avg)
    q = lambda a, p: np.percentile(a, p, axis=0)
    out = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "P3 (active visual oddball), raw continuous recordings",
        "source": "<subject>_P3.set/.fdt of the 40 participants, from OSF (ERP CORE 'P3 All Data and Scripts')",
        "recording": "BioSemi ActiveTwo, active electrodes, CMS at PO1, DRL at PO2, single-ended, DC-coupled, "
                     "fifth-order sinc anti-aliasing filter (half-power 204.8 Hz), 1024 Hz, 24 bits (Kappenman et al., 2021, section 2.3)",
        "processing": "none before these statistics: values as recorded (single-ended), 30 scalp channels; "
                      "spectra: Welch, 2-s Hann windows, 50% overlap, window mean removed; 'average' = re-referenced "
                      "to the mean of the 30 scalp channels; median over channels, then median/quartiles over participants",
        "channels": EEG,
        "subjects": list(range(1, 41)),
        "duration_s": r(durations, 1),
        "offset_mv": [r(o, 2) for o in offsets],
        "drift_mv": [r(d, 3) for d in drifts],
        "line_60hz_asd": {"single_ended": r(line_se, 3), "average": r(line_avg, 4), "unit": "µV/√Hz"},
        "freqs": r(freqs, 2),
        "asd_single_ended": {"median": r(q(asd_se, 50), 4), "q25": r(q(asd_se, 25), 4), "q75": r(q(asd_se, 75), 4)},
        "asd_average": {"median": r(q(asd_avg, 50), 4), "q25": r(q(asd_avg, 25), 4), "q75": r(q(asd_avg, 75), 4)},
        "asd_unit": "µV/√Hz",
        "drift_subject": DRIFT_SUBJECT,
        "drift_trace_mv": [r(c, 3) for c in drift_trace],
        "drift_trace_note": "1-s means of each scalp channel, single-ended, mV",
        "licence": LICENCE,
        "attribution": ATTRIBUTION.replace("Raw P3 recordings, cropped, offset-removed and resampled; not re-referenced.",
                                           "Statistics of the raw P3 recordings."),
    }
    path = Path(args.out) / "hw_erpcore_amp.json"
    path.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
