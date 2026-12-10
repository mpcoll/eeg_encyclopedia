/** Helpers shared by the MUSIC demos. */
import type { SourceMesh } from '../../../lib/data/sourceModel';

/** Indices (into the ico-3 list) of the k highest scan values that are at least `minSep` m apart. */
export function pickPeaks(mesh: SourceMesh, values: ArrayLike<number>, k: number, minSep = 0.025): number[] {
  const order = Array.from({ length: values.length }, (_, i) => i).sort((a, b) => values[b] - values[a]);
  const P = (j: number) => {
    const v = mesh.ico3[j];
    return [mesh.pos[3 * v], mesh.pos[3 * v + 1], mesh.pos[3 * v + 2]];
  };
  const out: number[] = [];
  for (const j of order) {
    const p = P(j);
    if (out.every((q) => {
      const r = P(q);
      return Math.hypot(p[0] - r[0], p[1] - r[1], p[2] - r[2]) >= minSep;
    }))
      out.push(j);
    if (out.length === k) break;
  }
  return out;
}

/**
 * Two 20 nA·m time courses (7 Hz, 200 Hz sampling) with correlation exactly rho over the window:
 * s1 = sin, s2 = rho·sin + √(1 − rho²)·cos (sin and cos over whole cycles are orthogonal).
 */
export function sourceTimeCourses(rho: number, nTimes: number, sfreq = 200, f = 7, amp = 20): [Float64Array, Float64Array] {
  const s1 = new Float64Array(nTimes);
  const s2 = new Float64Array(nTimes);
  const c = Math.sqrt(Math.max(0, 1 - rho * rho));
  for (let i = 0; i < nTimes; i++) {
    const x = (2 * Math.PI * f * i) / sfreq;
    s1[i] = amp * Math.sin(x);
    s2[i] = amp * (rho * Math.sin(x) + c * Math.cos(x));
  }
  return [s1, s2];
}

/** Three time courses at 7, 11 and 4 Hz (20, 20, 15 nA·m) for the RAP-MUSIC demo. */
export function threeTimeCourses(nTimes: number, sfreq = 200): Float64Array[] {
  const spec: [number, number, number][] = [
    [7, 0, 20],
    [11, 1, 20],
    [4, 2, 15],
  ];
  return spec.map(([f, ph, a]) => Float64Array.from({ length: nTimes }, (_, i) => a * Math.sin((2 * Math.PI * f * i) / sfreq + ph)));
}
