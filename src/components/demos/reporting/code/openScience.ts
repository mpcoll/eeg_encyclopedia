/**
 * MNE-Python code for the plan-flexibility demo on reporting/open-science, built from the demo's
 * controls. Mirrors src/lib/dsp/planFlex.ts and the multiverse code of the statistics/multiverse page;
 * checked against the demo by data/scripts/make_open_science_fixtures.py (same random numbers).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';

export function planFlexCode(p: { open: string[]; nSim: number; seed: number; subjects: number[] }): string {
  return `${erpcoreLoader('N170', p.subjects)}

import itertools
from scipy import stats

SUBJECTS = [${p.subjects.join(', ')}]
SITES = {"PO8": ["PO8"], "P8": ["P8"], "PO8P8": ["PO8", "P8"], "O2": ["O2"]}
CHOICES = dict(
    ref=["average", "Cz"],
    lowpass=[None, 30.0, 20.0],          # Butterworth order 4, forward and backward
    baseline=[(-0.2, 0.0), (-0.1, 0.0)],
    site=list(SITES),
    window=[(0.110, 0.150), (0.120, 0.170), (0.100, 0.200), (0.140, 0.180)],
    measure=["mean", "peak", "adaptive"],
)
PLAN = dict(ref="average", lowpass=None, baseline=(-0.2, 0.0), site="PO8", window=(0.110, 0.150), measure="mean")
OPEN = {${p.open.map((k) => `"${k}"`).join(', ')}}  # choices the plan leaves open
N_SIM, SEED = ${p.nSim}, ${p.seed}

evokeds = {s: [erpcore_average("N170", s, b).set_eeg_reference("average", verbose="error")
               for b in (1, 2)] for s in SUBJECTS}  # bin 1 = faces, bin 2 = cars


def nearest(times, t):
    return int(np.argmin(np.abs(times - t)))


def difference_wave(faces, cars, ref, site, lowpass, baseline):
    def site_mean(ev):
        ev = ev.copy()
        if ref == "Cz":
            ev.set_eeg_reference(["Cz"], verbose="error")
        if lowpass is not None:
            ev.filter(None, lowpass, method="iir", phase="zero", verbose="error",
                      iir_params=dict(order=4, ftype="butter", output="sos"))
        return ev.get_data(picks=SITES[site]).mean(axis=0) * 1e6  # µV
    x, t = site_mean(faces) - site_mean(cars), faces.times
    i0, i1 = nearest(t, baseline[0]), nearest(t, baseline[1])
    return x - x[i0 : i1 + 1].mean(), t


def measure(x, t, window, kind):
    i0, i1 = nearest(t, window[0]), nearest(t, window[1])
    ip = i0 + int(np.argmin(x[i0 : i1 + 1]))  # the N170 is negative
    if kind == "mean":
        return x[i0 : i1 + 1].mean()
    return x[ip] if kind == "peak" else x[ip - 3 : ip + 4].mean()


# Scores of the paths the plan allows (the plan's own path first)
paths, scores = [], []
for ref, lowpass, baseline, site in itertools.product(*(CHOICES[k] for k in ["ref", "lowpass", "baseline", "site"])):
    spec = dict(ref=ref, lowpass=lowpass, baseline=baseline, site=site)
    if any(spec[k] != PLAN[k] and k not in OPEN for k in spec):
        continue
    waves = [difference_wave(*evokeds[s], ref, site, lowpass, baseline) for s in SUBJECTS]
    for window, kind in itertools.product(CHOICES["window"], CHOICES["measure"]):
        spec = dict(spec, window=window, measure=kind)
        if any(spec[k] != PLAN[k] and k not in OPEN for k in spec):
            continue
        paths.append(spec)
        scores.append([measure(x, t, window, kind) for x, t in waves])
order = sorted(range(len(paths)), key=lambda i: paths[i] != PLAN)
C = np.array(scores)[order]
C -= C.mean(axis=1, keepdims=True)  # centre every path: the null hypothesis is true for all of them


def mulberry32(seed):  # the demo's random numbers (src/lib/dsp/random.ts)
    a = seed & 0xFFFFFFFF
    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = (((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF)
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rand


r, n = mulberry32(SEED), C.shape[1]
F = np.array([[-1 if r() < 0.5 else 1 for _ in range(n)] for _ in range(N_SIM)])  # sign flips
m = F @ C.T / n                                   # null studies x paths
t = m / np.sqrt(((C**2).sum(axis=1) - n * m**2) / (n - 1) / n)
sig = np.abs(t) > stats.t.ppf(0.975, n - 1)
print(f"{len(C)} paths allowed; false-positive rate {sig.any(axis=1).mean():.1%} "
      f"(the plan's own path alone: {sig[:, 0].mean():.1%}; independent paths would give "
      f"{1 - 0.95 ** len(C):.1%})")`;
}
