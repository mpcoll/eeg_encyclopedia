/** Display modes for baseline-normalization demos, with the matching MNE-Python code. */
import type { BaselineMode } from '../../../lib/dsp/baseline';

export type DisplayMode = 'raw' | 'ratio' | 'db' | 'percent' | 'zscore';

export interface ModeInfo {
  label: string;
  unit: string;
  /** The applyBaseline mode (none for raw power). */
  mode?: BaselineMode;
  /** Colour limits (undefined: from the data). */
  lim?: [number, number];
  /** Value meaning "no change". */
  neutral: number;
  /** MNE apply_baseline mode and the line that converts its output to the displayed unit. */
  mne?: { mode: string; comment: string; after?: string };
}

export const BASELINE_MODES: Record<DisplayMode, ModeInfo> = {
  raw: { label: 'Raw power', unit: 'Power (dB re. 1 µV²)', neutral: NaN },
  ratio: {
    label: 'Ratio',
    unit: 'Ratio to baseline',
    mode: 'ratio',
    lim: [0, 2],
    neutral: 1,
    mne: { mode: 'ratio', comment: 'P / mean(baseline)' },
  },
  db: {
    label: 'Decibel',
    unit: 'dB re. baseline',
    mode: 'db',
    lim: [-3, 3],
    neutral: 0,
    mne: { mode: 'logratio', comment: 'log10(P / mean(baseline))', after: 'power.data *= 10  # decibels' },
  },
  percent: {
    label: 'Percent change',
    unit: '% change',
    mode: 'percent',
    lim: [-100, 100],
    neutral: 0,
    mne: { mode: 'percent', comment: '(P - mean(baseline)) / mean(baseline)', after: 'power.data *= 100  # percent' },
  },
  zscore: {
    label: 'z-score',
    unit: 'z (baseline SD)',
    mode: 'zscore',
    neutral: 0,
    mne: { mode: 'zscore', comment: '(P - mean(baseline)) / std(baseline), over baseline time points' },
  },
};

const num = (v: number) => (Number.isInteger(v) ? v.toFixed(1) : String(Math.round(v * 100) / 100));

export function baselineCode(mode: DisplayMode, win: [number, number], pick: string): string {
  const head = `import numpy as np
import mne

# epochs: PhysioNet EEG Motor Movement/Imagery Dataset (https://physionet.org/content/eegmmidb/1.0.0/),
# loaded with mne.datasets.eegbci and epoched around the cues (tmin=-2.5, tmax=7.0)
freqs = np.geomspace(4, 35, 28)
n_cycles = np.geomspace(3, 10, len(freqs))
power = epochs["right"].compute_tfr("morlet", freqs=freqs, n_cycles=n_cycles, picks="${pick}", average=True)
`;
  const info = BASELINE_MODES[mode];
  if (!info.mne) return `${head}power_db = 10 * np.log10(power.data * 1e12)  # raw power in dB re. 1 µV² (data are in V²)\n`;
  return `${head}power.apply_baseline(baseline=(${num(win[0])}, ${num(win[1])}), mode="${info.mne.mode}")  # ${info.mne.comment}
${info.mne.after ? info.mne.after + '\n' : ''}power.plot(picks="${pick}")
`;
}
