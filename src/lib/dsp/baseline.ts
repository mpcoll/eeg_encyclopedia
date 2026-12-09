/** Baseline normalization of time-frequency power (rows = frequencies). */
export type BaselineMode = 'db' | 'percent' | 'zscore' | 'ratio';

export function applyBaseline(
  power: ArrayLike<number>[],
  times: ArrayLike<number>,
  window: [number, number],
  mode: BaselineMode = 'db',
): Float64Array[] {
  const idx: number[] = [];
  for (let i = 0; i < times.length; i++) if (times[i] >= window[0] && times[i] <= window[1]) idx.push(i);
  if (idx.length === 0) throw new Error('applyBaseline: empty baseline window');
  return power.map((row) => {
    let mean = 0;
    for (const i of idx) mean += row[i];
    mean /= idx.length;
    let sd = 0;
    if (mode === 'zscore') {
      for (const i of idx) sd += (row[i] - mean) ** 2;
      sd = Math.sqrt(sd / (idx.length - 1)) || 1;
    }
    const out = new Float64Array(row.length);
    for (let t = 0; t < row.length; t++) {
      const v = row[t];
      out[t] =
        mode === 'db' ? 10 * Math.log10(v / mean)
        : mode === 'percent' ? (100 * (v - mean)) / mean
        : mode === 'zscore' ? (v - mean) / sd
        : v / mean;
    }
    return out;
  });
}

/** Average of trials (the ERP). */
export function average(trials: ArrayLike<number>[]): Float64Array {
  const out = new Float64Array(trials[0].length);
  for (const x of trials) for (let i = 0; i < out.length; i++) out[i] += x[i];
  for (let i = 0; i < out.length; i++) out[i] /= trials.length;
  return out;
}
