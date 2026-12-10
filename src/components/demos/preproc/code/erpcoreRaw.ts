/**
 * Python loader for the raw ERP CORE recordings, shared by the Preprocessing demo code panels.
 *
 * erpcoreRawLoader(subjects) returns a runnable MNE snippet that downloads those participants' raw
 * continuous P3 recordings from OSF (about 67 MB each) and defines:
 *   load_erpcore_raw(subject) -> mne.io.Raw   as recorded: 1024 Hz, single-ended (NOT referenced),
 *       no high-pass, FP1/FP2 renamed Fp1/Fp2, EOG channel types and 10-05 positions set
 *   erpcore_excerpt(subject, tmin, tmax, sfreq=256) -> mne.io.Raw   the same processing as the
 *       demo files (crop with 5 s margins, per-channel median removed, resample, crop)
 * Checked against public/data/erpcore_raw_*.json (see make_erpcore_raw_data.py).
 */
import { ERPCORE_RAW_P3_FILES } from './erpcoreRawFiles';

/** Participants and windows (s, in the recording) of the demo excerpts. */
export const ERPCORE_RAW_EXCERPTS = {
  typical: { subject: 13, tmin: 140, tmax: 290 },
  badchan: { subject: 31, tmin: 0, tmax: 150 },
  hirate: { subject: 31, tmin: 95, tmax: 110 },
} as const;

const LOADER_BODY = `

def load_erpcore_raw(subject):
    """Raw continuous P3 recording of one participant, as recorded.

    BioSemi ActiveTwo, 1024 Hz, single-ended: every channel is relative to the CMS/DRL circuit,
    not to a reference electrode, so re-reference before looking at it (e.g.
    raw.set_eeg_reference(["P9", "P10"]) as the authors did, or "average"). No high-pass filter
    was applied during recording, so the channels carry DC offsets of tens of mV.
    """
    set_id, fdt_id = FILES[subject]
    folder = Path(pooch.os_cache("erpcore_raw"))
    for ext, osf_id in ((".fdt", fdt_id), (".set", set_id)):
        pooch.retrieve(f"https://osf.io/download/{osf_id}/", known_hash=None,
                       fname=f"{subject}_P3{ext}", path=folder)
    raw = mne.io.read_raw_eeglab(folder / f"{subject}_P3.set", preload=True, verbose="error")
    raw.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})
    raw.set_channel_types({"HEOG_left": "eog", "HEOG_right": "eog", "VEOG_lower": "eog"})
    raw.set_montage("colin27_1005")  # called "standard_1005" before MNE 1.13
    raw.info["line_freq"] = 60.0  # recorded in the USA
    return raw


def erpcore_excerpt(subject, tmin, tmax, sfreq=256):
    """The demo files' processing: crop (5 s margins), remove each channel's median, resample."""
    raw = load_erpcore_raw(subject)
    t0, t1 = max(0.0, tmin - 5), min(raw.times[-1], tmax + 5)
    raw.crop(t0, t1)
    raw.apply_function(lambda x: x - np.median(x))
    if sfreq != raw.info["sfreq"]:
        raw.resample(sfreq)
    i0 = int(round((tmin - t0) * sfreq))
    n = int(round((tmax - tmin) * sfreq))
    return raw.crop(i0 / sfreq, (i0 + n - 1) / sfreq)
`;

/** Runnable loader for the given participants (ERP CORE numbers, 1-40). */
export function erpcoreRawLoader(subjects: number[]): string {
  const rows = subjects.map((s) => {
    const f = ERPCORE_RAW_P3_FILES[s];
    if (!f) throw new Error(`No raw ERP CORE file for participant ${s}`);
    return `    ${s}: ("${f[0]}", "${f[1]}"),`;
  });
  return `from pathlib import Path

import mne
import numpy as np
import pooch

# ERP CORE (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465; CC BY-SA 4.0, "ERP CORE
# by Emily S. Kappenman and Steven J. Luck"). Raw continuous recordings of the P3 (active visual
# oddball) task from OSF, about 67 MB each.
FILES = {  # participant: (OSF id of <participant>_P3.set, OSF id of <participant>_P3.fdt)
${rows.join('\n')}
}${LOADER_BODY}`;
}
