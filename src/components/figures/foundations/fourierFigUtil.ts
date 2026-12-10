/** Build-time helpers for the static Fourier figures (exact maths, emitted as SVG paths). */

/** SVG path through y = f(t) for t in [t0, t1], mapped to x in [x0, x1], y = yMid − scale·f(t). */
export function curve(
  f: (t: number) => number,
  t0: number,
  t1: number,
  x0: number,
  x1: number,
  yMid: number,
  scale: number,
  n = 400,
): string {
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const t = t0 + ((t1 - t0) * i) / n;
    const x = x0 + ((x1 - x0) * i) / n;
    pts.push(`${i ? 'L' : 'M'}${x.toFixed(2)},${(yMid - scale * f(t)).toFixed(2)}`);
  }
  return pts.join('');
}

/** Polyline path through sampled values y[i] spread evenly over [x0, x1]. */
export function samplesPath(y: number[], x0: number, x1: number, yMid: number, scale: number): string {
  const n = y.length;
  return y
    .map((v, i) => `${i ? 'L' : 'M'}${(x0 + ((x1 - x0) * i) / (n - 1)).toFixed(2)},${(yMid - scale * v).toFixed(2)}`)
    .join('');
}

/** Deterministic PRNG (mulberry32), so figures are identical at every build. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal deviates from a uniform generator (Box–Muller). */
export function gauss(u: () => number): number {
  const a = Math.max(u(), 1e-12);
  return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * u());
}

/** Direct DFT of a real signal: returns real and imaginary parts for k = 0..N−1. */
export function dft(x: number[]): { re: number[]; im: number[] } {
  const n = x.length;
  const re = new Array(n).fill(0);
  const im = new Array(n).fill(0);
  for (let k = 0; k < n; k++) {
    let r = 0;
    let s = 0;
    for (let j = 0; j < n; j++) {
      const a = (-2 * Math.PI * k * j) / n;
      r += x[j] * Math.cos(a);
      s += x[j] * Math.sin(a);
    }
    re[k] = r;
    im[k] = s;
  }
  return { re, im };
}

/** Inverse DFT, real part (the input spectra here are Hermitian, so the result is real). */
export function idftReal(re: number[], im: number[]): number[] {
  const n = re.length;
  const x = new Array(n).fill(0);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let k = 0; k < n; k++) {
      const a = (2 * Math.PI * k * j) / n;
      s += re[k] * Math.cos(a) - im[k] * Math.sin(a);
    }
    x[j] = s / n;
  }
  return x;
}

/** One-sided amplitude spectrum (bins 0..N/2) with the usual 2/N scaling (1/N at 0 and N/2). */
export function amplitude(re: number[], im: number[]): number[] {
  const n = re.length;
  const out: number[] = [];
  for (let k = 0; k <= n / 2; k++) {
    const m = Math.hypot(re[k], im[k]) / n;
    out.push(k === 0 || k === n / 2 ? m : 2 * m);
  }
  return out;
}
