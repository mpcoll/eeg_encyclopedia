/**
 * MNE-Python code shared by the Source localization demos: the fsaverage template forward model
 * that the browser uses (public/data/src_*, made by data/scripts/make_source_model_data.py).
 * Checked with MNE 1.13.
 */
import { DEFAULT_MONTAGES, type MontageName } from '../../../../lib/data/sourceModel';

export function pyList(xs: string[], indent = '    ', perLine = 12): string {
  const rows: string[] = [];
  for (let i = 0; i < xs.length; i += perLine) rows.push(indent + xs.slice(i, i + perLine).map((x) => `"${x}"`).join(', ') + ',');
  return `[\n${rows.join('\n')}\n]`;
}

/** Python list literal of a montage's channel names. */
export function montagePy(montage: MontageName): string {
  return pyList(DEFAULT_MONTAGES[montage]);
}

/**
 * Template forward model: fsaverage ico-4 surface source space, 3-layer BEM, standard 10-10
 * positions, average reference, fixed orientation normal to the cortex. Defines `info`, `src`,
 * `fwd` (fixed, its gain average-referenced in place), `G` (µV per nA·m, average-referenced,
 * n_channels × 5124) and `subjects_dir`. `fwd_free` (with free: true) stays reference-free.
 */
export function fsaverageForwardPy(montage: MontageName, opts: { free?: boolean; spacing?: 'ico4' | 'ico3' } = {}): string {
  const spacing = opts.spacing ?? 'ico4';
  return `import mne
import numpy as np

mne.set_log_level("error")
fs_dir = mne.datasets.fetch_fsaverage()  # FreeSurfer's template brain (~240 MB, once)
subjects_dir = fs_dir.parent
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"  # 3-layer BEM, 0.3/0.006/0.3 S/m

ch_names = ${montagePy(montage)}
info = mne.create_info(ch_names, sfreq=1000.0, ch_types="eeg")
# Standard 10-05 positions on fsaverage ("standard_1005" before MNE 1.13)
info.set_montage(mne.channels.make_standard_montage("colin27_1005"))

src = mne.setup_source_space("fsaverage", spacing="${spacing}", subjects_dir=subjects_dir, add_dist=False)
fwd${opts.free ? '_free' : ''} = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False, mindist=0.0)
${opts.free ? `fwd = mne.convert_forward_solution(fwd_free, surf_ori=True, force_fixed=True)  # normal to the cortex` : `fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)  # normal to the cortex`}
# Average reference, like the data: inverse operators built from fwd (and their depth weights) use this gain
fwd["sol"]["data"] -= fwd["sol"]["data"].mean(axis=0)
G = fwd["sol"]["data"] * 1e-3  # V/(A·m) -> µV per nA·m, average-referenced, shape (n_channels, ${spacing === 'ico4' ? 5124 : 1284})
vertices = np.concatenate([s["vertno"] for s in fwd["src"]])  # FreeSurfer vertex numbers (lh, then rh)
`;
}
