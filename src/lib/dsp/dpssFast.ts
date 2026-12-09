/**
 * Discrete prolate spheroidal sequences for long signals: the same tapers as dpss() in dpss.ts
 * (scipy.signal.windows.dpss), but the concentration ratios are computed from an FFT-based
 * autocorrelation, O(N log N) per taper instead of O(N²). With N = 9600 (60 s at 160 Hz) and
 * 60 tapers, this takes a fraction of a second instead of several seconds.
 *
 * The eigen-solver helpers below are copied from dpss.ts (which keeps them private) so that the
 * shared file need not change; if dpss.ts adopts the FFT ratios, this file can simply re-export it.
 */
import type { DPSSResult } from './dpss';
import { fft, nextPow2 } from './fft';

/** Number of eigenvalues of the tridiagonal matrix (d, e) that are smaller than x. */
function sturmCount(d: Float64Array, e2: Float64Array, x: number): number {
  let count = 0;
  let q = d[0] - x;
  if (q < 0) count++;
  for (let i = 1; i < d.length; i++) {
    const prev = q === 0 ? Number.EPSILON * (Math.abs(x) + 1) : q;
    q = d[i] - x - e2[i - 1] / prev;
    if (q < 0) count++;
  }
  return count;
}

/** The k-th smallest eigenvalue (0-based) by bisection. */
function eigenvalue(d: Float64Array, e: Float64Array, e2: Float64Array, k: number): number {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < d.length; i++) {
    const r = (i > 0 ? Math.abs(e[i - 1]) : 0) + (i < e.length ? Math.abs(e[i]) : 0);
    lo = Math.min(lo, d[i] - r);
    hi = Math.max(hi, d[i] + r);
  }
  for (let it = 0; it < 200; it++) {
    const mid = 0.5 * (lo + hi);
    if (mid === lo || mid === hi) break;
    if (sturmCount(d, e2, mid) > k) hi = mid;
    else lo = mid;
  }
  return 0.5 * (lo + hi);
}

/** Solve a tridiagonal system in place with partial pivoting (LAPACK dgtsv). Inputs are copied. */
function solveTridiagonal(sub: Float64Array, diag: Float64Array, sup: Float64Array, rhs: Float64Array): Float64Array {
  const n = diag.length;
  const dl = sub.slice();
  const d = diag.slice();
  const du = sup.slice();
  const b = rhs.slice();
  const tiny = 1e-300;
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(d[i]) >= Math.abs(dl[i])) {
      if (d[i] === 0) d[i] = tiny;
      const fact = dl[i] / d[i];
      d[i + 1] -= fact * du[i];
      b[i + 1] -= fact * b[i];
      dl[i] = 0;
    } else {
      const fact = d[i] / dl[i];
      d[i] = dl[i];
      const temp = d[i + 1];
      d[i + 1] = du[i] - fact * temp;
      if (i < n - 2) {
        dl[i] = du[i + 1];
        du[i + 1] = -fact * dl[i];
      } else {
        dl[i] = 0;
      }
      du[i] = temp;
      const tb = b[i];
      b[i] = b[i + 1];
      b[i + 1] = tb - fact * b[i + 1];
    }
  }
  if (d[n - 1] === 0) d[n - 1] = tiny;
  b[n - 1] /= d[n - 1];
  if (n > 1) b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
  for (let i = n - 3; i >= 0; i--) b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
  return b;
}

function normalize(x: Float64Array): Float64Array {
  let s = 0;
  for (const v of x) s += v * v;
  s = Math.sqrt(s) || 1;
  for (let i = 0; i < x.length; i++) x[i] /= s;
  return x;
}

const cache = new Map<string, DPSSResult>();

/** As dpss(M, NW, K, sym) from dpss.ts, with O(N log N) concentration ratios. */
export function dpssFast(M: number, NW: number, K: number, sym = false): DPSSResult {
  const key = `${M}|${NW}|${K}|${sym}`;
  const hit = cache.get(key);
  if (hit) return hit;
  if (M <= 1) return { tapers: [Float64Array.of(1)], ratios: [1] };

  const N = sym ? M : M + 1;
  const W = NW / N;
  const d = new Float64Array(N);
  const e = new Float64Array(N - 1);
  const c = Math.cos(2 * Math.PI * W);
  for (let n = 0; n < N; n++) d[n] = ((N - 1 - 2 * n) / 2) ** 2 * c;
  for (let n = 1; n < N; n++) e[n - 1] = (n * (N - n)) / 2;
  const e2 = e.map((v) => v * v);

  const tapers: Float64Array[] = [];
  for (let k = 0; k < K; k++) {
    const lambda = eigenvalue(d, e, e2, N - 1 - k);
    // Inverse iteration on (T − λI)x = b.
    const shifted = d.map((v) => v - lambda);
    let x = normalize(Float64Array.from({ length: N }, (_, i) => 1 + 0.01 * Math.sin(i * 1.7 + k)));
    for (let it = 0; it < 4; it++) x = normalize(solveTridiagonal(e, shifted, e, x));
    tapers.push(x);
  }

  // scipy's sign conventions: symmetric tapers sum positive, antisymmetric tapers start positive.
  const thresh = Math.max(1e-7, 1 / N);
  tapers.forEach((w, k) => {
    let flip = false;
    if (k % 2 === 0) {
      let s = 0;
      for (const v of w) s += v;
      flip = s < 0;
    } else {
      for (const v of w) {
        if (v * v > thresh) {
          flip = v < 0;
          break;
        }
      }
    }
    if (flip) for (let i = 0; i < N; i++) w[i] = -w[i];
  });

  // Concentration ratios: λ = Σ_lag r(lag) · kern(lag), with the autocorrelation r from an FFT.
  const m = nextPow2(2 * N);
  const kern = new Float64Array(N);
  for (let lag = 0; lag < N; lag++) kern[lag] = lag === 0 ? 2 * W : (2 * Math.sin(2 * Math.PI * W * lag)) / (Math.PI * lag);
  const re = new Float64Array(m);
  const im = new Float64Array(m);
  const ratios = tapers.map((w) => {
    re.fill(0);
    im.fill(0);
    re.set(w);
    fft(re, im);
    for (let i = 0; i < m; i++) {
      re[i] = re[i] * re[i] + im[i] * im[i];
      im[i] = 0;
    }
    fft(re, im, true);
    let lam = 0;
    for (let lag = 0; lag < N; lag++) lam += (re[lag] / m) * kern[lag];
    return lam;
  });

  const out = { tapers: sym ? tapers : tapers.map((w) => w.slice(0, M)), ratios };
  cache.set(key, out);
  return out;
}
