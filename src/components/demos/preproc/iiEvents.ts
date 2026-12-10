/**
 * Event checks for the ERP CORE P3 recordings (codes in P3_Event_Code_Scheme.xlsx): stimulus codes
 * 11-55 (tens digit: target letter of the block, ones digit: letter shown; rare when equal),
 * responses 201 (correct) and 202 (incorrect). Pure functions, shared by IIEventCheck and its test;
 * the MNE code in code/importInspection.ts (eventCheckCode) computes the same numbers.
 */

/** Stimuli (0-based, in order) removed or doubled by the simulated problems. */
export const II_PROBLEM_STIMULI = [23, 71, 118, 152, 187];
/** Samples between a code and its simulated duplicate (about 3 ms at 1024 Hz). */
export const II_DUP_LAG = 3;
/** LCD monitor delay measured with a photosensor (ERP CORE README_P3.txt). */
export const II_LCD_DELAY_S = 0.026;
/** Interval between successive stimuli within a block, in all 40 recordings, with a 5 ms tolerance. */
export const II_ISI: [number, number] = [1.4, 1.6];
export const II_ISI_TOL = 0.005;
/** Break: 2 s or more between successive stimulus codes (ERP CORE README_P3.txt). */
export const II_BREAK_S = 2;
/** Acceptable response window after stimulus onset (Kappenman et al., 2021). */
export const II_RT_WINDOW: [number, number] = [0.2, 1.0];

export type IIProblem = 'none' | 'drop' | 'dup';

export const isStim = (c: number) => c >= 11 && c <= 55;
export const isResp = (c: number) => c === 201 || c === 202;

/** Apply a simulated problem, then (optionally) the 26 ms shift of the stimulus codes, in time order. */
export function prepareEvents(sample0: number[], code0: number[], sfreq: number, problem: IIProblem, shift: boolean) {
  let sample = [...sample0];
  let code = [...code0];
  const stimIdx = code.flatMap((c, i) => (isStim(c) ? [i] : []));
  const picked = new Set(II_PROBLEM_STIMULI.map((k) => stimIdx[k]));
  if (problem === 'drop') {
    const keep = code.map((_, i) => !picked.has(i));
    sample = sample.filter((_, i) => keep[i]);
    code = code.filter((_, i) => keep[i]);
  } else if (problem === 'dup') {
    const s: number[] = [];
    const c: number[] = [];
    code.forEach((v, i) => {
      s.push(sample[i]);
      c.push(v);
      if (picked.has(i)) {
        s.push(sample[i] + II_DUP_LAG);
        c.push(v);
      }
    });
    sample = s;
    code = c;
  }
  if (shift) {
    const lag = Math.round(II_LCD_DELAY_S * sfreq);
    const shifted = sample.map((s, i) => (isStim(code[i]) ? s + lag : s));
    const order = shifted.map((_, i) => i).sort((a, b) => shifted[a] - shifted[b] || a - b);
    sample = order.map((i) => shifted[i]);
    code = order.map((i) => code[i]);
  }
  return { sample, code };
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length;
  return m === 0 ? NaN : m % 2 ? s[(m - 1) / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
};

export interface IIEventCheck {
  /** counts[target - 1][shown - 1] for the stimulus codes */
  grid: number[][];
  blockTotals: number[];
  nStim: number;
  nRare: number;
  n201: number;
  n202: number;
  /** codes outside the scheme, with their counts */
  other: [number, number][];
  isi: number[];
  withinMin: number;
  withinMax: number;
  nOutside: number;
  nBreaks: number;
  nDoubled: number;
  /** per stimulus: time to the next event if it is a response, else NaN */
  rt: number[];
  rare: boolean[];
  noResp: number;
  extra: number;
  extraBeforeFirst: number;
  fast: number;
  slow: number;
  medianRt: number;
  usableRare: number;
  usableFrequent: number;
}

export function checkEvents(sample: number[], code: number[], sfreq: number): IIEventCheck {
  const t = sample.map((s) => s / sfreq);
  const grid = Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]);
  const otherMap = new Map<number, number>();
  const stimIdx: number[] = [];
  code.forEach((c, i) => {
    if (isStim(c)) {
      stimIdx.push(i);
      const a = Math.floor(c / 10);
      const b = c % 10;
      if (b >= 1 && b <= 5) grid[a - 1][b - 1] += 1;
      else otherMap.set(c, (otherMap.get(c) ?? 0) + 1);
    } else if (!isResp(c)) otherMap.set(c, (otherMap.get(c) ?? 0) + 1);
  });
  const rare = stimIdx.map((i) => Math.floor(code[i] / 10) === code[i] % 10);
  const ts = stimIdx.map((i) => t[i]);
  const isi = ts.slice(1).map((v, k) => v - ts[k]);
  const within = isi.filter((v) => v < II_BREAK_S);
  const lo = II_ISI[0] - II_ISI_TOL;
  const hi = II_ISI[1] + II_ISI_TOL;
  const rt = stimIdx.map((i) => (i + 1 < code.length && isResp(code[i + 1]) ? t[i + 1] - t[i] : NaN));
  const usable = stimIdx.map((i, k) => i + 1 < code.length && code[i + 1] === 201 && rt[k] >= II_RT_WINDOW[0] && rt[k] <= II_RT_WINDOW[1]);
  let extra = 0;
  let extraBeforeFirst = 0;
  code.forEach((c, i) => {
    if (isResp(c) && !(i > 0 && isStim(code[i - 1]))) {
      extra += 1;
      if (stimIdx.length === 0 || i < stimIdx[0]) extraBeforeFirst += 1;
    }
  });
  const answered = rt.filter((v) => Number.isFinite(v));
  return {
    grid,
    blockTotals: grid.map((r) => r.reduce((a, b) => a + b, 0)),
    nStim: stimIdx.length,
    nRare: rare.filter(Boolean).length,
    n201: code.filter((c) => c === 201).length,
    n202: code.filter((c) => c === 202).length,
    other: [...otherMap.entries()].sort((a, b) => a[0] - b[0]),
    isi,
    withinMin: Math.min(...within),
    withinMax: Math.max(...within),
    nOutside: within.filter((v) => v < lo || v > hi).length,
    nBreaks: isi.filter((v) => v >= II_BREAK_S).length,
    nDoubled: isi.filter((v) => v >= 2 * II_ISI[0] - II_ISI_TOL && v <= 2 * II_ISI[1] + II_ISI_TOL).length,
    rt,
    rare,
    noResp: rt.length - answered.length,
    extra,
    extraBeforeFirst,
    fast: answered.filter((v) => v < II_RT_WINDOW[0]).length,
    slow: answered.filter((v) => v > II_RT_WINDOW[1]).length,
    medianRt: median(answered),
    usableRare: usable.filter((u, k) => u && rare[k]).length,
    usableFrequent: usable.filter((u, k) => u && !rare[k]).length,
  };
}
