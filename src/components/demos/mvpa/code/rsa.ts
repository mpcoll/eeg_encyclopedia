/**
 * Python code for the demos on the analysis/rsa page: MNE-Python to prepare the ERP CORE N170
 * epochs as the demo files do (data/scripts/make_rsa_data.py), rsatoolbox for the RDMs, model
 * comparisons and noise ceilings. Checked against the browser numbers (see the page's report).
 */
import type { Distance, RdmCompare } from '../../../../lib/dsp/rsa';
import { erpcoreLoader } from '../../erp/code/erpcore';

/** The 37 included ERP CORE N170 participants. */
export const RSA_SUBJECTS = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40];

const PREPARE = `
from sklearn.covariance import LedoitWolf

SCALP = ["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
         "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2"]


def image_codes(epochs):
    """Event code of each epoch: 1-40 faces, 41-80 cars, 101-140 scrambled faces, 141-180 scrambled cars."""
    names = {code: name for name, code in epochs.event_id.items()}  # e.g. "B3(117)/201"
    return np.array([int(re.search(r"\\((\\d+)\\)", names[e]).group(1)) for e in epochs.events[:, 2]])


def prepare(subject):
    """Artifact-free epochs at 128 Hz (µV), category, showing (1st/2nd) and image code of each."""
    epochs, bins, flagged = load_erpcore("N170", subject)
    codes = image_codes(epochs)
    seen, showing = {}, []
    for c in codes:  # counted over all epochs, in recording order
        seen[c] = seen.get(c, 0) + 1
        showing.append(seen[c])
    showing = np.array(showing)
    ep = epochs.copy().pick(SCALP)[~flagged]
    ep.apply_baseline((-0.2, 0.0))
    ep.filter(None, 40.0)
    ep.decimate(2, offset=0)  # keep the 0 ms sample: 128 Hz
    ep.crop(-0.1016, 0.3985)  # 65 samples, -101.6 to 398.4 ms
    codes, showing = codes[~flagged], showing[~flagged]
    cats = np.select([codes <= 40, codes <= 80, codes <= 140], [0, 1, 2], 3)
    return ep.get_data() * 1e6, cats, showing, codes, ep.times


def fold_patterns(x, cats, showing):
    """Category averages per fold (fold = 1st or 2nd showing), and the Ledoit-Wolf noise
    covariance of the residuals (each trial minus its category-and-fold average)."""
    folds = np.zeros((2, 4) + x.shape[1:])  # fold x category x channel x time
    resid = []
    for f in range(2):
        for c in range(4):
            sel = (showing == f + 1) & (cats == c)
            folds[f, c] = x[sel].mean(0)
            resid.append(x[sel] - folds[f, c])
    resid = np.concatenate(resid)
    noise = resid.transpose(0, 2, 1).reshape(-1, x.shape[1])  # all samples pooled
    cov = LedoitWolf(assume_centered=True).fit(noise).covariance_
    return folds, cov
`;

const RDMS_OVER_TIME = `
from rsatoolbox.data import Dataset
from rsatoolbox.rdm import calc_rdm


def rdms_over_time(folds, cov, method):
    """One 4 x 4 RDM per time point (condensed: F-C, F-SF, F-SC, C-SF, C-SC, SF-SC).
    Correlation, Euclidean and Mahalanobis average the two folds; crossnobis crosses them."""
    desc = {"cat": np.tile(np.arange(4), 2), "fold": np.repeat([0, 1], 4)}
    kw = dict(method=method, descriptor="cat")
    if method in ("mahalanobis", "crossnobis"):
        kw["noise"] = np.linalg.inv(cov)  # whitening by the noise covariance
    if method == "crossnobis":
        kw["cv_descriptor"] = "fold"
    out = []
    for t in range(folds.shape[-1]):
        ds = Dataset(folds[..., t].reshape(8, -1), obs_descriptors=desc)
        out.append(calc_rdm(ds, **kw).get_vectors()[0])
    return np.array(out)  # times x 6
`;

const TO_TOOLBOX: Record<Distance, string> = {
  correlation: 'correlation',
  euclidean: 'euclidean',
  mahalanobis: 'mahalanobis',
  crossnobis: 'crossnobis',
};

/** RSABuild: one participant's RDMs over time, and the numbers in the readout. */
export function rsaBuildCode(distance: Distance): string {
  return `${erpcoreLoader('N170', [2])}${PREPARE}${RDMS_OVER_TIME}
# pip install rsatoolbox scikit-learn
x, cats, showing, codes, times = prepare(2)
folds, cov = fold_patterns(x, cats, showing)
rdm = rdms_over_time(folds, cov, "${TO_TOOLBOX[distance]}")  # times x 6

t = np.argmin(np.abs(times - 0.148))
print(f"RDM at {times[t] * 1e3:.0f} ms:", np.round(rdm[t], 3))
mean6 = rdm.mean(1)
base = mean6[(times >= -0.1) & (times <= 0)].mean()
print(f"baseline {base:.3f}, peak {mean6.max():.3f} at {times[mean6.argmax()] * 1e3:.0f} ms")
# Set the demo's participant slider to #2 to compare; for the group, average rdm over participants.
`;
}

const METHOD_TO_TOOLBOX: Record<RdmCompare, string> = { pearson: 'corr', spearman: 'spearman', 'tau-a': 'tau-a' };

/** RSAModels: all participants, three models, noise ceiling. */
export function rsaModelsCode(distance: Distance, method: RdmCompare): string {
  return `${erpcoreLoader('N170', RSA_SUBJECTS)}${PREPARE}${RDMS_OVER_TIME}
from rsatoolbox.inference import boot_noise_ceiling
from rsatoolbox.rdm import RDMs, compare

SUBJECTS = [${RSA_SUBJECTS.join(', ')}]
data = []  # participant x time x 6
for s in SUBJECTS:  # downloads and processes 37 participants (a few minutes)
    x, cats, showing, codes, times = prepare(s)
    folds, cov = fold_patterns(x, cats, showing)
    data.append(rdms_over_time(folds, cov, "${TO_TOOLBOX[distance]}"))
data = np.array(data)

models = {  # pairs: F-C, F-SF, F-SC, C-SF, C-SC, SF-SC (1 = predicted to differ)
    "Face vs rest": [1, 1, 1, 0, 0, 0],
    "Intact vs scrambled": [0, 1, 1, 1, 1, 0],
    "Face-like vs car-like": [1, 0, 1, 1, 0, 1],
}
fits = {name: np.zeros(data.shape[:2]) for name in models}
ceiling = np.zeros((len(times), 2))
for t in range(len(times)):
    rdms_t = RDMs(data[:, t])
    for name, m in models.items():
        fits[name][:, t] = compare(RDMs(np.array([m], float)), rdms_t, method="${METHOD_TO_TOOLBOX[method]}")[0]
    ceiling[t] = boot_noise_ceiling(rdms_t, method="${METHOD_TO_TOOLBOX[method]}")

for name, f in fits.items():
    mean, sem = f.mean(0), f.std(0, ddof=1) / np.sqrt(len(f))
    k = mean.argmax()
    base = mean[(times >= -0.1) & (times <= 0)].mean()
    print(f"{name}: peak {mean[k]:.3f} at {times[k] * 1e3:.0f} ms (t({len(f) - 1}) = {mean[k] / sem[k]:.2f}), "
          f"baseline {base:.2f}; ceiling there {ceiling[k, 0]:.3f}-{ceiling[k, 1]:.3f}")
`;
}

/** RSAImages: image-level crossnobis RDMs for every participant, summaries and model fits. */
export function rsaImagesCode(): string {
  return `${erpcoreLoader('N170', RSA_SUBJECTS)}${PREPARE}
from scipy.stats import kendalltau, rankdata


def whitener(cov):
    w, v = np.linalg.eigh(cov)
    return v @ np.diag(1 / np.sqrt(w)) @ v.T


def tau_a(x, y):
    """Kendall's tau-a (no correction for ties), from scipy's tau-b and the tie counts."""
    n0 = len(x) * (len(x) - 1) / 2
    ties = lambda v: sum(k * (k - 1) / 2 for k in np.unique(v, return_counts=True)[1])
    return kendalltau(x, y).statistic * np.sqrt((n0 - ties(x)) * (n0 - ties(y))) / n0


IMAGES = list(range(1, 81)) + list(range(101, 181))  # 40 F, 40 C, 40 SF, 40 SC
cat = np.repeat(np.arange(4), 40)
iu = np.triu_indices(160, 1)
same = (cat[:, None] == cat[None, :])[iu]
models = {
    "face vs rest": (cat == 0)[:, None] != (cat == 0)[None, :],
    "intact vs scrambled": (cat < 2)[:, None] != (cat < 2)[None, :],
    "face-like vs car-like": (cat % 2 == 0)[:, None] != (cat % 2 == 0)[None, :],
    "category (4)": cat[:, None] != cat[None, :],
}
models = {k: v[iu].astype(float) for k, v in models.items()}

SUBJECTS = [${RSA_SUBJECTS.join(', ')}]
vecs, exemplar, category, fits = [], [], [], []
for s in SUBJECTS:
    x, cats, showing, codes, times = prepare(s)
    folds, cov = fold_patterns(x, cats, showing)
    W = whitener(cov)
    # one trial per image and showing; images with both showings artifact-free only
    A = np.full((2, 160) + x.shape[1:], np.nan)
    for i, c in enumerate(IMAGES):
        for f in range(2):
            sel = np.flatnonzero((codes == c) & (showing == f + 1))
            if len(sel) == 1:
                A[f, i] = x[sel[0]]
    keep = ~np.isnan(A[:, :, 0, 0]).any(0)
    K = np.flatnonzero(keep)
    v = np.full((len(times), len(iu[0])), np.nan)
    for t in range(len(times)):
        a1, a2 = A[0, K, :, t] @ W.T, A[1, K, :, t] @ W.T  # whitened patterns
        d = np.einsum("ijc,ijc->ij", a1[:, None] - a1[None], a2[:, None] - a2[None]) / x.shape[1]
        full = np.full((160, 160), np.nan)
        full[np.ix_(K, K)] = (d + d.T) / 2  # crossnobis
        v[t] = full[iu]
    vecs.append(v)
    exemplar.append(np.nanmean(v[:, same], 1))
    category.append(np.nanmean(v[:, ~same], 1) - np.nanmean(v[:, same], 1))
    ok = ~np.isnan(v[0])
    fits.append([[tau_a(v[t, ok], m[ok]) for m in models.values()] for t in range(len(times))])
    print(f"participant {s}: {keep.sum()} images", flush=True)

vecs, fits = np.array(vecs), np.array(fits)  # participant x time x pairs (x model)
cat_mean = np.mean(category, 0)
print(f"category information peaks at {times[cat_mean.argmax()] * 1e3:.0f} ms ({cat_mean.max():.3f}); "
      f"exemplar information at most {np.mean(exemplar, 0).max():.2f}")


def pooled_ranks(v):
    r = np.full_like(v, np.nan)
    for i, row in enumerate(v):
        r[i, ~np.isnan(row)] = rankdata(row[~np.isnan(row)])
    return np.nanmean(r, 0)


def noise_ceiling(v):  # rsatoolbox's boot_noise_ceiling rule, tau-a, on the pairs each RDM has
    allp, lo, up = pooled_ranks(v), [], []
    for i, row in enumerate(v):
        others = pooled_ranks(np.delete(v, i, 0))
        ok = ~np.isnan(row) & ~np.isnan(others)
        lo.append(tau_a(others[ok], row[ok]))
        ok = ~np.isnan(row)
        up.append(tau_a(allp[ok], row[ok]))
    return np.mean(lo), np.mean(up)


for j, name in enumerate(models):
    mean = fits[:, :, j].mean(0)
    k = mean.argmax()
    lo, up = noise_ceiling(vecs[:, k])
    print(f"{name}: peak tau-a {mean[k]:.3f} at {times[k] * 1e3:.0f} ms; ceiling there {lo:.3f}-{up:.3f}")
`;
}
