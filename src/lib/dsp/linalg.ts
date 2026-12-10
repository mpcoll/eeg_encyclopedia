/**
 * Small dense linear algebra for the source-localization demos (matrices up to ~100 × 100, plus
 * tall/wide products with a few thousand columns). Matrices are row-major Float64Array.
 */

/** Symmetric eigendecomposition by cyclic Jacobi rotations. Returns eigenvalues in descending order
 * and the matching eigenvectors as the COLUMNS of `vectors` (n × n, row-major). */
export function eigSym(A: ArrayLike<number>, n: number, tol = 1e-14, maxSweeps = 60): { values: Float64Array; vectors: Float64Array } {
  const a = Float64Array.from(A as ArrayLike<number>);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  // symmetrize
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const m = 0.5 * (a[i * n + j] + a[j * n + i]);
      a[i * n + j] = m;
      a[j * n + i] = m;
    }
  let total = 0;
  for (let i = 0; i < n * n; i++) total += a[i] * a[i];
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
    if (off <= tol * tol * total || off === 0) break;
    for (let p = 0; p < n - 1; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = a[p * n + p];
        const aqq = a[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p];
          const akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k];
          const aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p];
          const vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
  const values = new Float64Array(n);
  const vectors = new Float64Array(n * n);
  order.forEach((src, dst) => {
    values[dst] = a[src * n + src];
    for (let k = 0; k < n; k++) vectors[k * n + dst] = v[k * n + src];
  });
  return { values, vectors };
}

/** C = A (m × k) · B (k × n). */
export function matmul(A: ArrayLike<number>, B: ArrayLike<number>, m: number, k: number, n: number): Float64Array {
  const C = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    const ci = i * n;
    for (let p = 0; p < k; p++) {
      const aip = A[i * k + p];
      if (aip === 0) continue;
      const bp = p * n;
      for (let j = 0; j < n; j++) C[ci + j] += aip * B[bp + j];
    }
  }
  return C;
}

/** C = A (m × k) · Bᵀ, where B is n × k. */
export function matmulT(A: ArrayLike<number>, B: ArrayLike<number>, m: number, k: number, n: number): Float64Array {
  const C = new Float64Array(m * n);
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let p = 0; p < k; p++) s += A[i * k + p] * B[j * k + p];
      C[i * n + j] = s;
    }
  return C;
}

/** Aᵀ for an m × n matrix. */
export function transpose(A: ArrayLike<number>, m: number, n: number): Float64Array {
  const T = new Float64Array(m * n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) T[j * m + i] = A[i * n + j];
  return T;
}

/** y = A (m × n) · x. */
export function matvec(A: ArrayLike<number>, x: ArrayLike<number>, m: number, n: number): Float64Array {
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    const o = i * n;
    for (let j = 0; j < n; j++) s += A[o + j] * x[j];
    y[i] = s;
  }
  return y;
}

/** Cholesky factor L (lower, row-major) of a symmetric positive-definite n × n matrix. */
export function cholesky(A: ArrayLike<number>, n: number): Float64Array {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) {
        if (s <= 0) throw new Error('cholesky: matrix is not positive definite');
        L[i * n + i] = Math.sqrt(s);
      } else L[i * n + j] = s / L[j * n + j];
    }
  return L;
}

/** Inverse of a symmetric positive (semi)definite matrix through its eigendecomposition, keeping the
 * `rank` largest eigenvalues (pseudo-inverse). */
export function pinvSym(A: ArrayLike<number>, n: number, rank = n): Float64Array {
  const { values, vectors } = eigSym(A, n);
  const out = new Float64Array(n * n);
  for (let k = 0; k < rank; k++) {
    const l = values[k];
    if (!(l > 0)) continue;
    for (let i = 0; i < n; i++) {
      const vi = vectors[i * n + k] / l;
      if (vi === 0) continue;
      for (let j = 0; j < n; j++) out[i * n + j] += vi * vectors[j * n + k];
    }
  }
  return out;
}

/** Thin SVD of an m × n matrix (m ≤ ~150; n may be large) via the eigendecomposition of A Aᵀ.
 * Returns U (m × r, columns), s (r) and V (n × r, columns) for the r = min(m, n) components with
 * s descending. Accurate enough for well-scaled matrices (relative error ~ machine eps / s_min²·s_max²). */
export function svdWide(A: ArrayLike<number>, m: number, n: number): { U: Float64Array; s: Float64Array; V: Float64Array; r: number } {
  const AAt = matmulT(A, A, m, n, m);
  const { values, vectors } = eigSym(AAt, m);
  const r = Math.min(m, n);
  const U = new Float64Array(m * r);
  const s = new Float64Array(r);
  const V = new Float64Array(n * r);
  for (let k = 0; k < r; k++) {
    const sk = Math.sqrt(Math.max(values[k], 0));
    s[k] = sk;
    for (let i = 0; i < m; i++) U[i * r + k] = vectors[i * m + k];
    if (sk > 0)
      for (let j = 0; j < n; j++) {
        let acc = 0;
        for (let i = 0; i < m; i++) acc += A[i * n + j] * vectors[i * m + k];
        V[j * r + k] = acc / sk;
      }
  }
  return { U, s, V, r };
}
