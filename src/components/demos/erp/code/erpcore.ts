/**
 * Python loader for the ERP CORE, shared by the ERP demo code panels.
 *
 * erpcoreLoader(paradigm, subjects) returns a runnable MNE snippet that downloads the authors'
 * epoched, ICA-corrected files for those participants from OSF and defines:
 *   load_erpcore(paradigm, subject) -> (epochs, bins, flagged)
 *   erpcore_average(paradigm, subject, bin) -> mne.Evoked (non-flagged epochs of one ERPLAB bin,
 *     re-baselined with the authors' measurement baseline, as in the demo files)
 * Checked against public/data/erpcore_*.json in data/scripts (see make_erpcore_data.py).
 */
import { ERPCORE_FILES } from './erpcoreFiles';

export type ErpcorePythonParadigm = 'N170' | 'MMN' | 'N2pc' | 'N400' | 'P3' | 'LRP' | 'ERN';

/** The authors' measurement baselines (ms), also used in the demo files. */
export const ERPCORE_BASELINE_MS: Record<ErpcorePythonParadigm, [number, number]> = {
  N170: [-200, 0],
  MMN: [-200, 0],
  N2pc: [-200, 0],
  N400: [-200, 0],
  P3: [-200, 0],
  LRP: [-800, -600],
  ERN: [-400, -200],
};

const LOADER_BODY = `

def load_erpcore(paradigm, subject):
    """The authors' epochs for one participant (all trials), their ERPLAB bins and artifact flags.

    bins[i] is the set of ERPLAB bins of epoch i (e.g. P3: 1 = rare, 2 = frequent);
    flagged[i] is True if the authors flagged epoch i for artifacts (left out of their average).
    """
    stem, set_id, fdt_id = FILES[paradigm, subject]
    folder = Path(pooch.os_cache("erpcore"))
    for ext, osf_id in ((".fdt", fdt_id), (".set", set_id)):
        pooch.retrieve(f"https://osf.io/download/{osf_id}/", known_hash=None,
                       fname=stem + ext, path=folder)
    set_file = folder / (stem + ".set")
    epochs = mne.read_epochs_eeglab(set_file, verbose="error")  # data already in volts
    epochs.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})
    epochs.set_channel_types({ch: "eog" for ch in epochs.ch_names if "EOG" in ch})
    epochs.set_montage("standard_1005")
    eeg = loadmat(set_file, squeeze_me=True, struct_as_record=False)["EEG"]
    flagged = np.asarray(eeg.reject.rejmanual, dtype=bool)
    names = {code: name for name, code in epochs.event_id.items()}  # e.g. "B1(11)/201"
    bins = [{int(b) for b in re.search(r"B([\\d,]+)\\(", names[code]).group(1).split(",")}
            for code in epochs.events[:, 2]]
    return epochs, bins, flagged


def erpcore_average(paradigm, subject, erplab_bin):
    """Average of the non-flagged epochs of one bin, baselined as in the authors' measurements."""
    epochs, bins, flagged = load_erpcore(paradigm, subject)
    keep = np.array([erplab_bin in b for b in bins]) & ~flagged
    evoked = epochs[np.flatnonzero(keep)].average(picks="eeg")
    return evoked.apply_baseline(BASELINE[paradigm])
`;

function baselineDict(): string {
  return Object.entries(ERPCORE_BASELINE_MS)
    .map(([p, [a, b]]) => `"${p}": (${a / 1000}, ${b / 1000})`)
    .join(', ');
}

/** Runnable loader for the given participants (ERP CORE numbers, 1-40, included ones only). */
export function erpcoreLoader(paradigm: ErpcorePythonParadigm, subjects: number[]): string {
  const rows = subjects.map((s) => {
    const f = ERPCORE_FILES[paradigm]?.[s];
    if (!f) throw new Error(`No ERP CORE file for ${paradigm} participant ${s}`);
    return `    ("${paradigm}", ${s}): ("${f[0]}", "${f[1]}", "${f[2]}"),`;
  });
  return `import re
from pathlib import Path

import mne
import numpy as np
import pooch
from scipy.io import loadmat

# ERP CORE (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465; CC BY-SA 4.0, "ERP CORE
# by Emily S. Kappenman and Steven J. Luck"). The authors' processed epochs from OSF: re-referenced,
# 0.1 Hz high-pass, ICA-corrected, epoched, with artifactual epochs flagged (about 8 MB each).
FILES = {  # (paradigm, participant): (file stem, OSF id of the .set, OSF id of the .fdt)
${rows.join('\n')}
}
BASELINE = {${baselineDict()}}  # authors' measurement baselines (s)${LOADER_BODY}`;
}
