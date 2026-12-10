"""Test fixtures for src/lib/dsp/graph.ts, computed with networkx.

    python data/scripts/make_graph_fixtures.py   # needs numpy and networkx

Writes src/lib/dsp/__tests__/fixtures/graph_networkx.json.
"""

import json
from pathlib import Path

import networkx as nx
import numpy as np
from networkx.algorithms import community as nxc

OUT = Path(__file__).resolve().parents[2] / "src/lib/dsp/__tests__/fixtures/graph_networkx.json"


def to_graph(A, W=None):
    n = A.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j]:
                if W is None:
                    G.add_edge(i, j)
                else:
                    G.add_edge(i, j, weight=float(W[i, j]))
    return G


def case(seed, n, dens):
    rng = np.random.default_rng(seed)
    # Weights with spatial structure: nodes on a circle, weight decays with distance, plus noise.
    ang = rng.uniform(0, 2 * np.pi, n)
    d = np.abs(np.angle(np.exp(1j * (ang[:, None] - ang[None, :]))))
    W = np.exp(-d / 0.6) * 0.8 + 0.2 * rng.uniform(size=(n, n))
    W = np.triu(W, 1)
    W = W + W.T
    iu = np.triu_indices(n, 1)
    pairs = W[iu]
    # Density threshold: strongest k edges (ties broken by index order as in graph.ts; none here).
    k = int(round(dens * len(pairs)))
    order = sorted(range(len(pairs)), key=lambda e: (-pairs[e], e))
    A = np.zeros((n, n), dtype=int)
    for e in order[:k]:
        i, j = iu[0][e], iu[1][e]
        A[i, j] = A[j, i] = 1
    G = to_graph(A)
    Gw = to_graph(A, W)
    full = to_graph(np.ones((n, n), dtype=int) - np.eye(n, dtype=int), W)
    mst = nx.maximum_spanning_tree(full, weight="weight")
    comps = list(nx.connected_components(G))
    giant = max(len(c) for c in comps)
    # Mean shortest path over connected pairs
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    tot, cnt = 0, 0
    for i in range(n):
        for j in range(n):
            if i != j and j in lengths[i]:
                tot += lengths[i][j]
                cnt += 1
    part_comms = nxc.louvain_communities(G, seed=1)
    labels = np.zeros(n, dtype=int)
    for c, nodes in enumerate(part_comms):
        for v in nodes:
            labels[v] = c
    hemi = (np.cos(ang) > 0).astype(int)  # an arbitrary two-way partition
    return {
        "n": n,
        "density": dens,
        "pairs": [float(x) for x in pairs],
        "edges": [[int(i), int(j)] for i, j in G.edges()],
        "mst": sorted([sorted([int(i), int(j)]) for i, j in mst.edges()]),
        "degrees": [int(G.degree(i)) for i in range(n)],
        "clustering": [float(nx.clustering(G, i)) for i in range(n)],
        "avg_clustering": float(nx.average_clustering(G)),
        "transitivity": float(nx.transitivity(G)),
        "weighted_clustering": [float(nx.clustering(Gw, i, weight="weight")) for i in range(n)],
        "char_path": tot / cnt,
        "global_efficiency": float(nx.global_efficiency(G)),
        "connected_fraction": cnt / (n * (n - 1)),
        "giant": giant,
        "partition": [int(x) for x in hemi],
        "modularity_partition": float(nxc.modularity(G, [set(np.flatnonzero(hemi == 0)), set(np.flatnonzero(hemi == 1))])),
        "louvain_q_networkx": float(nxc.modularity(G, part_comms)),
    }


def cross_measures():
    """Coherence and wPLI of a deterministic complex test signal (for gmSim.crossMeasures)."""
    c = np.arange(6)[:, None]
    t = np.arange(50)[None, :]
    X = np.cos(0.37 * c * t + 0.1 * c) + 1j * np.sin(0.11 * c * c * t + 0.3)
    S = X @ X.conj().T
    coh = np.abs(S) / np.sqrt(np.outer(S.diagonal().real, S.diagonal().real))
    im = np.einsum("it,jt->ijt", X, X.conj()).imag
    with np.errstate(invalid="ignore"):
        wpli = np.abs(im.sum(-1)) / np.abs(im).sum(-1)
    np.fill_diagonal(wpli, 0)
    return {"coh": coh.ravel().tolist(), "wpli": np.nan_to_num(wpli).ravel().tolist()}


def main():
    cases = [case(1, 20, 0.2), case(2, 30, 0.1), case(3, 64, 0.15), case(4, 40, 0.05)]
    OUT.write_text(json.dumps({"networkx": nx.__version__, "cases": cases, "cross": cross_measures()}))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
