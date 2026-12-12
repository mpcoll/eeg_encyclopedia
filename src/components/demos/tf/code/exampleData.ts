/**
 * Example data for the time-frequency code panels of simulated demos, so that each panel runs as
 * copied: Python lines that load MNE's copy of the PhysioNet EEGBCI motor runs (participant 1) and
 * define `raw`, `events` and `epochs`. The panel's own code follows unchanged. The snippets assume
 * `import mne` above them. Epochs end 4 s after the cue by default: the movement lasts 4.1 s, and
 * the last trial of each run is followed by zeros from then on, which make single-trial log power
 * -inf and ITC NaN.
 */

export interface EegbciOptions {
  /** Condition names for T1 (left fist, 2) and T2 (right fist, 3); default left and right. */
  names?: [string, string];
  /** A comment line above the epochs, e.g. to say what the names stand for. */
  namesComment?: string;
  tmin?: number;
  tmax?: number;
  /** Only the fist cues in `events` (rest dropped), for code that epochs `raw` with all events. */
  cuesOnly?: boolean;
  /** Define epochs (default); false for code that epochs raw itself. */
  epochs?: boolean;
}

const num = (v: number) => {
  const s = String(v);
  return s.includes('.') ? s : `${s}.0`;
};

/** `from mne.datasets import eegbci` and the lines that define raw, events and (by default) epochs. */
export function eegbciEpochs(o: EegbciOptions = {}): string {
  const [a, b] = o.names ?? ['left', 'right'];
  const events = o.cuesOnly
    ? `events, _ = mne.events_from_annotations(raw, event_id=dict(T1=2, T2=3))  # cues: left (2) or right (3) fist`
    : `events, _ = mne.events_from_annotations(raw)  # T0 = rest (1), T1 = left fist (2), T2 = right fist (3)`;
  const epochs =
    o.epochs === false
      ? ''
      : `${o.namesComment ? `# ${o.namesComment}\n` : ''}epochs = mne.Epochs(raw, events, dict(${a}=2, ${b}=3), tmin=${num(o.tmin ?? -1.5)}, tmax=${num(o.tmax ?? 4.0)}, baseline=None, preload=True)\n`;
  return `from mne.datasets import eegbci

# Example data: one EEGBCI participant opening and closing the left or right fist (PhysioNet, ~8 MB)
raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in eegbci.load_data(1, [3, 7, 11])])
eegbci.standardize(raw)
raw.set_montage("colin27_1005")
${events}
${epochs}`;
}
