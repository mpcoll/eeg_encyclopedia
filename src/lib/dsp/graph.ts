/**
 * Graph metrics for connectivity matrices: thresholding, degree, clustering, path length,
 * efficiency, modularity, null models and the Watts–Strogatz construction.
 *
 * Conventions follow networkx (tested against networkx 3 fixtures, see __tests__/graph.test.ts):
 * undirected graphs without self-loops, stored as dense n × n row-major arrays (Uint8Array for
 * binary adjacency, Float64Array for weights).
 */

export type Adjacency = Uint8Array;

/** Symmetric n × n matrix from the upper triangle (i < j, row order), zero diagonal. */
export function pairsToMatrix(pairs: ArrayLike<number>, n: number): Float64Array {
  const W = new Float64Array(n * n);
  let k = 0;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      W[i * n + j] = W[j * n + i] = pairs[k++];
    }
  if (k !== pairs.length) throw new Error('pairsToMatrix: wrong number of pairs');
  return W;
}

export function nPairs(n: number): number {
  return (n * (n - 1)) / 2;
}

/** Edges sorted by decreasing weight (ties: lower i, then lower j first). */
function sortedEdges(W: ArrayLike<number>, n: number): [number, number][] {
  const e: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) e.push([i, j]);
  e.sort((a, b) => W[b[0] * n + b[1]] - W[a[0] * n + a[1]] || a[0] - b[0] || a[1] - b[1]);
  return e;
}

/** Keep the strongest edges so that the density (edges / possible edges) is as close as possible to `density`. */
export function thresholdDensity(W: ArrayLike<number>, n: number, density: number): Adjacency {
  const k = Math.round(Math.max(0, Math.min(1, density)) * nPairs(n));
  const A = new Uint8Array(n * n);
  for (const [i, j] of sortedEdges(W, n).slice(0, k)) A[i * n + j] = A[j * n + i] = 1;
  return A;
}

/** Keep every edge whose weight is at least `thr`. */
export function thresholdAbsolute(W: ArrayLike<number>, n: number, thr: number): Adjacency {
  const A = new Uint8Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) if (W[i * n + j] >= thr) A[i * n + j] = A[j * n + i] = 1;
  return A;
}

/** Maximum spanning tree (Kruskal): n − 1 edges connecting every node through the strongest links. */
export function maximumSpanningTree(W: ArrayLike<number>, n: number): Adjacency {
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x: number): number => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  const A = new Uint8Array(n * n);
  let added = 0;
  for (const [i, j] of sortedEdges(W, n)) {
    const a = find(i);
    const b = find(j);
    if (a === b) continue;
    parent[a] = b;
    A[i * n + j] = A[j * n + i] = 1;
    if (++added === n - 1) break;
  }
  return A;
}

export function nEdges(A: Adjacency, n: number): number {
  let m = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) m += A[i * n + j];
  return m;
}

export function density(A: Adjacency, n: number): number {
  return nEdges(A, n) / nPairs(n);
}

export function degrees(A: Adjacency, n: number): Int32Array {
  const d = new Int32Array(n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) d[i] += A[i * n + j];
  return d;
}

/** Node strength: the sum of the weights of a node's edges (optionally only where A is set). */
export function strengths(W: ArrayLike<number>, n: number, A?: Adjacency): Float64Array {
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) if (i !== j && (!A || A[i * n + j])) s[i] += W[i * n + j];
  return s;
}

function neighbors(A: Adjacency, n: number): number[][] {
  const nb: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (A[i * n + j]) nb[i].push(j);
  return nb;
}

/** Local clustering coefficient (fraction of a node's neighbour pairs that are connected); 0 for degree < 2, as networkx. */
export function clustering(A: Adjacency, n: number): Float64Array {
  const nb = neighbors(A, n);
  const c = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = nb[i];
    const k = v.length;
    if (k < 2) continue;
    let t = 0;
    for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) t += A[v[a] * n + v[b]];
    c[i] = (2 * t) / (k * (k - 1));
  }
  return c;
}

export function averageClustering(A: Adjacency, n: number): number {
  const c = clustering(A, n);
  let s = 0;
  for (let i = 0; i < n; i++) s += c[i];
  return s / n;
}

/** Transitivity: 3 × triangles / connected triples (networkx transitivity). */
export function transitivity(A: Adjacency, n: number): number {
  const nb = neighbors(A, n);
  let tri = 0;
  let triples = 0;
  for (let i = 0; i < n; i++) {
    const v = nb[i];
    const k = v.length;
    triples += (k * (k - 1)) / 2;
    for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) tri += A[v[a] * n + v[b]];
  }
  return triples > 0 ? tri / triples : 0;
}

/**
 * Weighted clustering (Onnela et al., 2005), as networkx `clustering(G, weight=...)`: the geometric
 * mean of the three edge weights of each triangle, normalized by the largest weight in the graph.
 */
export function weightedClustering(W: ArrayLike<number>, n: number, A?: Adjacency): Float64Array {
  const w = (i: number, j: number) => (!A || A[i * n + j] ? W[i * n + j] : 0);
  let max = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) max = Math.max(max, w(i, j));
  const c = new Float64Array(n);
  if (max <= 0) return c;
  for (let i = 0; i < n; i++) {
    const v: number[] = [];
    for (let j = 0; j < n; j++) if (j !== i && w(i, j) > 0) v.push(j);
    const k = v.length;
    if (k < 2) continue;
    let s = 0;
    for (let a = 0; a < k; a++)
      for (let b = a + 1; b < k; b++) {
        const wab = w(v[a], v[b]);
        if (wab > 0) s += Math.cbrt((w(i, v[a]) / max) * (w(i, v[b]) / max) * (wab / max));
      }
    c[i] = (2 * s) / (k * (k - 1));
  }
  return c;
}

/** All-pairs shortest path lengths in hops (BFS); Infinity when unreachable, 0 on the diagonal. */
export function shortestPaths(A: Adjacency, n: number): Float64Array {
  const nb = neighbors(A, n);
  const D = new Float64Array(n * n).fill(Infinity);
  const q = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    D[s * n + s] = 0;
    let head = 0;
    let tail = 0;
    q[tail++] = s;
    while (head < tail) {
      const u = q[head++];
      const du = D[s * n + u];
      for (const v of nb[u])
        if (D[s * n + v] === Infinity) {
          D[s * n + v] = du + 1;
          q[tail++] = v;
        }
    }
  }
  return D;
}

export interface PathStats {
  /** Mean shortest path over the pairs that are connected (NaN if none). */
  charPath: number;
  /** Global efficiency: mean of 1 / distance over all pairs (unreachable pairs count as 0). */
  efficiency: number;
  /** Fraction of node pairs that are connected by some path. */
  connectedFraction: number;
  /** Size of the largest connected component. */
  giant: number;
}

export function pathStats(A: Adjacency, n: number): PathStats {
  const D = shortestPaths(A, n);
  let sum = 0;
  let cnt = 0;
  let eff = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const d = D[i * n + j];
      if (Number.isFinite(d)) {
        sum += d;
        cnt++;
        eff += 1 / d;
      }
    }
  const pairs = n * (n - 1);
  // Largest component
  const seen = new Uint8Array(n);
  let giant = 0;
  for (let s = 0; s < n; s++) {
    if (seen[s]) continue;
    let size = 0;
    for (let j = 0; j < n; j++)
      if (Number.isFinite(D[s * n + j])) {
        seen[j] = 1;
        size++;
      }
    giant = Math.max(giant, size);
  }
  return { charPath: cnt ? sum / cnt : NaN, efficiency: pairs ? eff / pairs : 0, connectedFraction: pairs ? cnt / pairs : 0, giant };
}

/** Newman's modularity of a partition (community label per node), as networkx `modularity` (resolution 1). */
export function modularity(A: Adjacency, n: number, community: ArrayLike<number>): number {
  const k = degrees(A, n);
  const m = nEdges(A, n);
  if (m === 0) return 0;
  // Q = sum_c [ L_c / m − (d_c / 2m)^2 ]
  const L = new Map<number, number>();
  const D = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const c = community[i];
    D.set(c, (D.get(c) ?? 0) + k[i]);
    for (let j = i + 1; j < n; j++) if (A[i * n + j] && community[j] === c) L.set(c, (L.get(c) ?? 0) + 1);
  }
  let q = 0;
  for (const [c, d] of D) q += (L.get(c) ?? 0) / m - (d / (2 * m)) ** 2;
  return q;
}

/**
 * Community detection by the Louvain method (Blondel et al., 2008), visiting nodes in index order
 * (deterministic). Returns a community label (0, 1, …) for every node.
 */
export function louvain(A: Adjacency, n: number): Int32Array {
  // Weighted multigraph representation for aggregation levels.
  let N = n;
  let Wm = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) Wm[i] = A[i];
  let membership = Int32Array.from({ length: n }, (_, i) => i); // original node -> current super-node
  const total = (() => {
    let s = 0;
    for (let i = 0; i < n * n; i++) s += Wm[i];
    return s / 2;
  })();
  if (total === 0) return new Int32Array(n);
  for (let level = 0; level < 20; level++) {
    const kdeg = new Float64Array(N);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) kdeg[i] += Wm[i * N + j] * (i === j ? 2 : 1);
    const comm = Int32Array.from({ length: N }, (_, i) => i);
    const tot = Float64Array.from(kdeg);
    const m2 = 2 * total;
    let improved = false;
    for (let pass = 0; pass < 100; pass++) {
      let moved = false;
      for (let i = 0; i < N; i++) {
        const ci = comm[i];
        // weights from i to each neighbouring community
        const wTo = new Map<number, number>();
        for (let j = 0; j < N; j++) if (j !== i && Wm[i * N + j] > 0) wTo.set(comm[j], (wTo.get(comm[j]) ?? 0) + Wm[i * N + j]);
        tot[ci] -= kdeg[i];
        let best = ci;
        let bestGain = (wTo.get(ci) ?? 0) - (tot[ci] * kdeg[i]) / m2;
        for (const [c, w] of wTo) {
          const gain = w - (tot[c] * kdeg[i]) / m2;
          if (gain > bestGain + 1e-12) {
            bestGain = gain;
            best = c;
          }
        }
        tot[best] += kdeg[i];
        if (best !== ci) {
          comm[i] = best;
          moved = true;
          improved = true;
        }
      }
      if (!moved) break;
    }
    if (!improved) break;
    // Relabel communities 0..K-1 and aggregate.
    const label = new Map<number, number>();
    for (let i = 0; i < N; i++) if (!label.has(comm[i])) label.set(comm[i], label.size);
    const K = label.size;
    const W2 = new Float64Array(K * K);
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const a = label.get(comm[i])!;
        const b = label.get(comm[j])!;
        // Self-loops (i === j) carry internal weight once; off-diagonal pairs are counted twice over (i, j) and (j, i).
        W2[a * K + b] += i === j ? Wm[i * N + j] : Wm[i * N + j] / (a === b ? 2 : 1);
      }
    membership = Int32Array.from(membership, (s) => label.get(comm[s])!);
    Wm = W2;
    if (K === N) break;
    N = K;
  }
  return membership;
}

/* ---------- random graphs and null models ---------- */

/** Erdős–Rényi G(n, m): m edges placed uniformly at random. */
export function randomGraph(n: number, m: number, rand: () => number): Adjacency {
  const A = new Uint8Array(n * n);
  const total = nPairs(n);
  m = Math.min(m, total);
  let placed = 0;
  while (placed < m) {
    const i = Math.floor(rand() * n);
    const j = Math.floor(rand() * n);
    if (i === j || A[i * n + j]) continue;
    A[i * n + j] = A[j * n + i] = 1;
    placed++;
  }
  return A;
}

/**
 * Degree-preserving randomization (Maslov & Sneppen, 2002): repeated double edge swaps
 * (a–b, c–d → a–d, c–b) that keep every node's degree. `swapsPerEdge` swaps are attempted per edge.
 */
export function rewireDegreePreserving(A0: Adjacency, n: number, rand: () => number, swapsPerEdge = 10): Adjacency {
  const A = Uint8Array.from(A0);
  const edges: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (A[i * n + j]) edges.push([i, j]);
  const m = edges.length;
  if (m < 2) return A;
  const tries = swapsPerEdge * m;
  for (let t = 0; t < tries; t++) {
    const e1 = Math.floor(rand() * m);
    let e2 = Math.floor(rand() * (m - 1));
    if (e2 >= e1) e2++;
    let [a, b] = edges[e1];
    let [c, d] = edges[e2];
    if (rand() < 0.5) [c, d] = [d, c];
    if (rand() < 0.5) [a, b] = [b, a];
    // a–b, c–d -> a–d, c–b
    if (a === d || c === b || a === c || b === d) continue;
    if (A[a * n + d] || A[c * n + b]) continue;
    A[a * n + b] = A[b * n + a] = 0;
    A[c * n + d] = A[d * n + c] = 0;
    A[a * n + d] = A[d * n + a] = 1;
    A[c * n + b] = A[b * n + c] = 1;
    edges[e1] = [a, d];
    edges[e2] = [c, b];
  }
  return A;
}

/** Ring lattice: each node connected to its k/2 nearest neighbours on each side (k even). */
export function ringLattice(n: number, k: number): Adjacency {
  const A = new Uint8Array(n * n);
  for (let i = 0; i < n; i++)
    for (let s = 1; s <= k / 2; s++) {
      const j = (i + s) % n;
      A[i * n + j] = A[j * n + i] = 1;
    }
  return A;
}

/**
 * Watts–Strogatz rewiring (as networkx `watts_strogatz_graph`): start from a ring lattice and, for
 * each lattice edge (i, i + s), with probability p move its far end to a random node, avoiding
 * self-loops and duplicates.
 */
export function wattsStrogatz(n: number, k: number, p: number, rand: () => number): Adjacency {
  const A = ringLattice(n, k);
  for (let s = 1; s <= k / 2; s++)
    for (let i = 0; i < n; i++) {
      if (rand() >= p) continue;
      const j = (i + s) % n;
      let deg = 0;
      for (let x = 0; x < n; x++) deg += A[i * n + x];
      if (deg >= n - 1) continue;
      let w: number;
      do w = Math.floor(rand() * n);
      while (w === i || A[i * n + w]);
      A[i * n + j] = A[j * n + i] = 0;
      A[i * n + w] = A[w * n + i] = 1;
    }
  return A;
}

export interface SmallWorld {
  C: number;
  L: number;
  Crand: number;
  Lrand: number;
  /** Normalized clustering γ = C / C_rand. */
  gamma: number;
  /** Normalized path length λ = L / L_rand. */
  lambda: number;
  /** Small-world index σ = γ / λ (Humphries et al., 2008). */
  sigma: number;
}

/** Clustering and path length against `nRand` degree-preserving random networks. */
export function smallWorld(A: Adjacency, n: number, rand: () => number, nRand = 10, swapsPerEdge = 10): SmallWorld {
  const C = averageClustering(A, n);
  const L = pathStats(A, n).charPath;
  let Cr = 0;
  let Lr = 0;
  for (let r = 0; r < nRand; r++) {
    const R = rewireDegreePreserving(A, n, rand, swapsPerEdge);
    Cr += averageClustering(R, n) / nRand;
    Lr += pathStats(R, n).charPath / nRand;
  }
  const gamma = C / Cr;
  const lambda = L / Lr;
  return { C, L, Crand: Cr, Lrand: Lr, gamma, lambda, sigma: gamma / lambda };
}
