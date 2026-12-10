/** Python code shown under the graph-metrics demos (mne-connectivity + networkx). */

const LOAD = `import numpy as np
import mne
import networkx as nx
from mne.datasets import eegbci
from mne_connectivity import spectral_connectivity_epochs

def alpha_matrix(subject, run, method):
    """Alpha-band (8-12.5 Hz) connectivity between the 64 electrodes of one baseline run."""
    (fname,) = eegbci.load_data(subject, [run])
    raw = mne.io.read_raw_edf(fname, preload=True)
    eegbci.standardize(raw)
    raw.set_montage("standard_1005")
    raw.set_eeg_reference("average", projection=False)
    raw.filter(0.5, None, picks="eeg")
    raw.crop(0, 60 - 1 / raw.info["sfreq"])
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True)
    con = spectral_connectivity_epochs(epochs, method=method, mode="multitaper",
                                       fmin=8.0, fmax=12.5, faverage=True)
    W = con.get_data(output="dense")[:, :, 0]
    return W + W.T  # symmetric, zero diagonal

def threshold_density(W, density):
    """Binary graph with the strongest edges, at the given density."""
    n = len(W)
    iu = np.triu_indices(n, 1)
    k = int(round(density * len(iu[0])))
    order = np.lexsort((np.arange(len(iu[0])), -W[iu]))[:k]  # strongest first, ties by index
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(iu[0][order], iu[1][order]))
    return G

def mean_path(G):
    """Mean shortest path over the pairs that are connected (the graph may be disconnected)."""
    d = [l for s, dd in nx.all_pairs_shortest_path_length(G) for t, l in dd.items() if s != t]
    return np.mean(d)
`;

export function thresholdCode(o: { cond: 'open' | 'closed'; measure: 'coh' | 'wpli'; mode: 'density' | 'absolute' | 'mst'; density: number; thr: number }): string {
  const run = o.cond === 'open' ? 1 : 2;
  const build =
    o.mode === 'density'
      ? `G = threshold_density(W, ${o.density})`
      : o.mode === 'absolute'
        ? `G = nx.from_numpy_array((W >= ${o.thr}).astype(int))`
        : `G = nx.maximum_spanning_tree(nx.from_numpy_array(W))  # n - 1 strongest edges, no loops`;
  return `${LOAD}
# Group-average matrix, ${o.cond === 'open' ? 'eyes open (run 1)' : 'eyes closed (run 2)'}, 20 participants
W = np.mean([alpha_matrix(s, ${run}, "${o.measure}") for s in range(1, 21)], axis=0)
${build}

print(f"{G.number_of_edges()} edges, density {nx.density(G):.3f}")
print(f"clustering C = {nx.average_clustering(G):.3f}")
print(f"mean path length L = {mean_path(G):.3f} (connected pairs), "
      f"global efficiency = {nx.global_efficiency(G):.3f}")

# Normalized by degree-preserving random graphs (random: varies from run to run)
rand = [nx.double_edge_swap(G.copy(), nswap=10 * G.number_of_edges(), max_tries=10**6, seed=i)
        for i in range(10)]
gamma = nx.average_clustering(G) / np.mean([nx.average_clustering(R) for R in rand])
lam = mean_path(G) / np.mean([mean_path(R) for R in rand])
print(f"gamma = {gamma:.2f}, lambda = {lam:.2f}, sigma = {gamma / lam:.2f}")

# Communities (Louvain; random visiting order, so labels can differ from the browser's)
comms = nx.community.louvain_communities(G, seed=1)
print(f"{len(comms)} communities, modularity Q = {nx.community.modularity(G, comms):.3f}")
`;
}

export function densityCode(o: { measure: 'coh' | 'wpli'; mode: 'density' | 'absolute'; value: number }): string {
  const build = o.mode === 'density' ? `threshold_density(W, ${o.value})` : `nx.from_numpy_array((W >= ${o.value}).astype(int))`;
  return `${LOAD}
from scipy import stats

res = {}
for cond, run in {"open": 1, "closed": 2}.items():
    rows = []
    for s in range(1, 21):
        W = alpha_matrix(s, run, "${o.measure}")
        G = ${build}
        rows.append([nx.density(G), nx.average_clustering(G), nx.global_efficiency(G)])
    res[cond] = np.array(rows)

for k, name in enumerate(["density", "clustering", "efficiency"]):
    t, p = stats.ttest_rel(res["closed"][:, k], res["open"][:, k])
    print(f"{name:10s} open {res['open'][:, k].mean():.3f}  closed {res['closed'][:, k].mean():.3f}  "
          f"t(19) = {t:.2f}, p = {p:.3g}")
`;
}

export function volumeCode(o: { nSources: number; snr: number; density: number }): string {
  return `import numpy as np
import mne
import networkx as nx
from mne.datasets import eegbci

# Template forward model: fsaverage, 3-layer BEM, the 64 EEGBCI electrodes, fixed orientations
fs_dir = mne.datasets.fetch_fsaverage()
subjects_dir = fs_dir.parent
# The 64 EEGBCI electrodes, in the order of the recordings
raw = mne.io.read_raw_edf(eegbci.load_data(1, [1])[0])
eegbci.standardize(raw)
info = mne.create_info(raw.ch_names, 160.0, "eeg")
info.set_montage("standard_1005")
src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=subjects_dir, add_dist=False)
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
fwd = mne.make_forward_solution(info, "fsaverage", src, bem, eeg=True, meg=False)
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
G = fwd["sol"]["data"]
G = G - G.mean(axis=0)  # average reference

# ${o.nSources} independent sources, no coupling at all: random Fourier coefficients in 300
# epoch x frequency samples (30 epochs x 10 alpha bins), plus white sensor noise
rng = np.random.default_rng(0)
idx = rng.choice(G.shape[1], ${o.nSources}, replace=False)
s = (rng.standard_normal((${o.nSources}, 300)) + 1j * rng.standard_normal((${o.nSources}, 300))) * 10e-9
X = G[:, idx] @ s
noise = rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)
X = X + noise * np.sqrt(np.mean(np.abs(X) ** 2) / 2) / ${o.snr}
X = X - X.mean(axis=0)

S = X @ X.conj().T                                   # cross-spectra summed over samples
coh = np.abs(S) / np.sqrt(np.outer(S.diagonal().real, S.diagonal().real))
im = np.einsum("it,jt->ijt", X, X.conj()).imag
wpli = np.abs(im.sum(-1)) / np.maximum(np.abs(im).sum(-1), 1e-300)  # diagonal: 0

def graph_at(Wm, density):
    n = len(Wm); iu = np.triu_indices(n, 1); k = int(round(density * len(iu[0])))
    order = np.argsort(-Wm[iu], kind="stable")[:k]
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(zip(iu[0][order], iu[1][order]))
    return g

for name, Wm in [("coherence", coh), ("wPLI", wpli)]:
    g = graph_at(Wm, ${o.density})
    R = nx.double_edge_swap(g.copy(), nswap=10 * g.number_of_edges(), max_tries=10**6, seed=1)
    print(f"{name}: C = {nx.average_clustering(g):.2f} (random {nx.average_clustering(R):.2f}), "
          f"efficiency = {nx.global_efficiency(g):.2f} (random {nx.global_efficiency(R):.2f})")
`;
}

export function classicCode(): string {
  return `import numpy as np
import networkx as nx

n, k = 1000, 10                       # Watts & Strogatz (1998): 1,000 nodes, 10 neighbours each
lattice = nx.watts_strogatz_graph(n, k, 0)
C0 = nx.average_clustering(lattice)
L0 = nx.average_shortest_path_length(lattice)

for p in np.logspace(-4, 0, 14):
    C, L = [], []
    for seed in range(5):             # average over random realizations
        g = nx.watts_strogatz_graph(n, k, p, seed=seed)
        C.append(nx.average_clustering(g))
        # rewiring can (rarely) disconnect the graph: use the largest component
        g = g.subgraph(max(nx.connected_components(g), key=len))
        L.append(nx.average_shortest_path_length(g))
    print(f"p = {p:.4f}: C(p)/C(0) = {np.mean(C) / C0:.3f}, L(p)/L(0) = {np.mean(L) / L0:.3f}")
`;
}
