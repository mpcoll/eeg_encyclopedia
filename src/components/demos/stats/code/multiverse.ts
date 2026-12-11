/**
 * MNE-Python code for the multiverse page, built from the demo's controls. Mirrors
 * src/lib/dsp/multiverse.ts (checked against it in data/scripts/make_stats_z_fixtures.py).
 */
import { erpcoreLoader } from '../../erp/code/erpcore';
import type { MvEffect } from '../../../../lib/dsp/multiverse';

export function multiverseCode(p: { effect: MvEffect; subjects: number[] }): string {
  return `${erpcoreLoader('N170', p.subjects)}

import itertools
import pandas as pd
from scipy import stats

SUBJECTS = [${p.subjects.join(', ')}]
EFFECT = "${p.effect}"  # "category": faces - cars at the right site; "lateral": right - left site, faces
SITES = {"PO8": (["PO8"], ["PO7"]), "P8": (["P8"], ["P7"]),
         "PO8P8": (["PO8", "P8"], ["PO7", "P7"]), "O2": (["O2"], ["O1"])}
CHOICES = dict(
    ref=["average", "Cz"],
    lowpass=[None, 30.0, 20.0],          # Butterworth order 4, forward and backward
    baseline=[(-0.2, 0.0), (-0.1, 0.0)],
    site=list(SITES),
    window=[(0.110, 0.150), (0.120, 0.170), (0.100, 0.200), (0.140, 0.180)],
    measure=["mean", "peak", "adaptive"],
)

# Average reference of the 33 EEG sites (as in the authors' files); the Cz reference is applied below
evokeds = {s: [erpcore_average("N170", s, b).set_eeg_reference("average", verbose="error")
               for b in (1, 2)] for s in SUBJECTS}  # bin 1 = faces, bin 2 = cars


def nearest(times, t):
    return int(np.argmin(np.abs(times - t)))


def difference_wave(faces, cars, ref, site, lowpass, baseline):
    right, left = SITES[site]
    def site_mean(ev, names):
        ev = ev.copy()
        if ref == "Cz":
            ev.set_eeg_reference(["Cz"], verbose="error")
        if lowpass is not None:
            ev.filter(None, lowpass, method="iir", phase="zero", verbose="error",
                      iir_params=dict(order=4, ftype="butter", output="sos"))
        return ev.get_data(picks=names).mean(axis=0) * 1e6  # µV
    x = site_mean(faces, right) - (site_mean(cars, right) if EFFECT == "category" else site_mean(faces, left))
    t = faces.times
    i0, i1 = nearest(t, baseline[0]), nearest(t, baseline[1])
    return x - x[i0 : i1 + 1].mean(), t


def measure(x, t, window, kind):
    i0, i1 = nearest(t, window[0]), nearest(t, window[1])
    ip = i0 + int(np.argmin(x[i0 : i1 + 1]))  # the N170 is negative
    if kind == "mean":
        return x[i0 : i1 + 1].mean()
    if kind == "peak":
        return x[ip]
    return x[ip - 3 : ip + 4].mean()  # adaptive mean: 7 samples around the peak


rows = []
for ref, lowpass, baseline, site in itertools.product(*(CHOICES[k] for k in ["ref", "lowpass", "baseline", "site"])):
    waves = [difference_wave(*evokeds[s], ref, site, lowpass, baseline) for s in SUBJECTS]
    for window, kind in itertools.product(CHOICES["window"], CHOICES["measure"]):
        scores = np.array([measure(x, t, window, kind) for x, t in waves])
        res = stats.ttest_1samp(scores, 0.0)
        rows.append(dict(ref=ref, lowpass=lowpass, baseline=baseline, site=site, window=window,
                         measure=kind, mean=scores.mean(), dz=scores.mean() / scores.std(ddof=1),
                         t=res.statistic, p=res.pvalue))
spec = pd.DataFrame(rows).sort_values("dz").reset_index(drop=True)
print(f"{len(spec)} specifications; p < .05: {(spec.p < .05).sum()} "
      f"({((spec.p < .05) & (spec.dz < 0)).sum()} negative, {((spec.p < .05) & (spec.dz > 0)).sum()} positive)")
print("median d_z by option:")
for k in CHOICES:
    print(" ", k, spec.groupby(spec[k].astype(str)).dz.median().round(2).to_dict())

# Specification curve: d_z sorted, with the choices underneath
import matplotlib.pyplot as plt
fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), height_ratios=[1, 1.4])
ax.scatter(spec.index, spec.dz, s=4, c=np.where(spec.p < 0.05, "C0", "0.6"))
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("d_z")
labels = []
for k in CHOICES:
    for opt in map(str, CHOICES[k]):
        labels.append(f"{k}: {opt}")
        y = len(labels) - 1
        ax2.scatter(spec.index[spec[k].astype(str) == opt], np.full((spec[k].astype(str) == opt).sum(), y), s=1, c="k", marker="|")
ax2.set_yticks(range(len(labels)), labels, fontsize=7)
ax2.invert_yaxis()
ax2.set_xlabel("specification (sorted by d_z)")
plt.tight_layout()
plt.show()`;
}
