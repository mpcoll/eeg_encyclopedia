/**
 * Comodulogram computed column by column (one phase frequency at a time), yielding to the browser
 * between columns so that sliders stay responsive. Same computation as comodulogram() in
 * src/lib/dsp/pac.ts.
 */
import { absOf, ampBand, ampBandValid, angleOf, bandAnalytic, pacValue, phaseBand, preparePac, type PacPrep } from '../../../lib/dsp/pac';

export interface ComodJob {
  cancel: () => void;
  done: Promise<Float64Array[] | null>;
}

export function comodAsync(
  x: Float64Array,
  sfreq: number,
  phaseFreqs: number[],
  ampFreqs: number[],
  ampWidth: (fp: number) => number,
  edge: number,
  onColumn?: (j: number, partial: Float64Array[]) => void,
): ComodJob {
  let cancelled = false;
  const n = x.length;
  const out = ampFreqs.map(() => new Float64Array(phaseFreqs.length).fill(NaN));
  const ampCache = new Map<string, { amp: Float64Array; s: number; s2: number }>();
  const done = new Promise<Float64Array[] | null>((resolve) => {
    const step = (j: number) => {
      if (cancelled) return resolve(null);
      if (j >= phaseFreqs.length) return resolve(out);
      const fp = phaseFreqs[j];
      const phase = angleOf(bandAnalytic(x, sfreq, phaseBand(fp)), edge, n - edge);
      const base = preparePac({ phase, amp: new Float64Array(phase.length), ampPhase: new Float64Array(0) });
      const w = ampWidth(fp);
      ampFreqs.forEach((fa, i) => {
        if (!ampBandValid(fp, fa, w)) return; // left as NaN
        const key = `${fa}|${w}`;
        let c = ampCache.get(key);
        if (!c) {
          const amp = absOf(bandAnalytic(x, sfreq, ampBand(fa, w)), edge, n - edge);
          let s = 0;
          let s2 = 0;
          for (let k = 0; k < amp.length; k++) {
            s += amp[k];
            s2 += amp[k] * amp[k];
          }
          c = { amp, s, s2 };
          ampCache.set(key, c);
        }
        const m = c.s / c.amp.length;
        const p: PacPrep = { ...base, amp: c.amp, ampSum: c.s, ampSq: c.s2, ampVar: c.s2 / c.amp.length - m * m };
        out[i][j] = pacValue(p, 'mi');
      });
      onColumn?.(j, out);
      setTimeout(() => step(j + 1), 0);
    };
    setTimeout(() => step(0), 0);
  });
  return { cancel: () => (cancelled = true), done };
}
