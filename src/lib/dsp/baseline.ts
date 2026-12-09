/**
 * Baseline normalization of time-frequency power (rows = frequencies), following
 * mne.baseline.rescale. Differences from MNE's output, for display:
 *   'db'      = 10 · MNE's 'logratio' (MNE returns log10, not dB);
 *   'percent' = 100 · MNE's 'percent' (MNE returns a fraction).
 * 'zscore' and 'zlogratio' divide by the standard deviation over baseline time points
 * (ddof = 0, as np.std in MNE).
 */
export type BaselineMode = 'db' | 'percent' | 'zscore' | 'ratio' | 'logratio' | 'zlogratio' | 'mean';

export function baselineIndices(times: ArrayLike<number>, window: [number, number]): number[] {
  const idx: number[] = [];
  for (let i = 0; i < times.length; i++) if (times[i] >= window[0] && times[i] <= window[1]) idx.push(i);
  if (idx.length === 0) throw new Error('applyBaseline: empty baseline window');
  return idx;
}

function sd0(row: ArrayLike<number>, idx: number[], f: (v: number) => number = (v) => v): number {
  let m = 0;
  for (const i of idx) m += f(row[i]);
  m /= idx.length;
  let s = 0;
  for (const i of idx) s += (f(row[i]) - m) ** 2;
  return Math.sqrt(s / idx.length) || 1;
}

/** Normalize one row with a given reference value (baseline mean) and baseline indices. */
export function normalizeRow(row: ArrayLike<number>, ref: number, idx: number[], mode: BaselineMode): Float64Array {
  const out = new Float64Array(row.length);
  const sd =
    mode === 'zscore' ? sd0(row, idx)
    : mode === 'zlogratio' ? sd0(row, idx, (v) => Math.log10(v / ref))
    : 1;
  for (let t = 0; t < row.length; t++) {
    const v = row[t];
    out[t] =
      mode === 'db' ? 10 * Math.log10(v / ref)
      : mode === 'logratio' ? Math.log10(v / ref)
      : mode === 'percent' ? (100 * (v - ref)) / ref
      : mode === 'zscore' ? (v - ref) / sd
      : mode === 'zlogratio' ? Math.log10(v / ref) / sd
      : mode === 'mean' ? v - ref
      : v / ref;
  }
  return out;
}

export function applyBaseline(
  power: ArrayLike<number>[],
  times: ArrayLike<number>,
  window: [number, number],
  mode: BaselineMode = 'db',
): Float64Array[] {
  const idx = baselineIndices(times, window);
  return power.map((row) => {
    let mean = 0;
    for (const i of idx) mean += row[i];
    return normalizeRow(row, mean / idx.length, idx, mode);
  });
}

/** Average of trials (the ERP). */
export function average(trials: ArrayLike<number>[]): Float64Array {
  const out = new Float64Array(trials[0].length);
  for (const x of trials) for (let i = 0; i < out.length; i++) out[i] += x[i];
  for (let i = 0; i < out.length; i++) out[i] /= trials.length;
  return out;
}
