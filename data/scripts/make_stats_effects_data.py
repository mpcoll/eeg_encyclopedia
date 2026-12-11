"""Per-participant ERP CORE effects for the Bayesian and effect-size pages (statistics section).

Writes public/data/stats_effects.json: for each effect, the per-participant values of the two
conditions (µV) whose difference is tested.

  * The authors' mean-amplitude effects of the seven ERP CORE paradigms (Kappenman et al., 2021),
    from 'mean_amp_parents' in public/data/erpcore_<paradigm>.json (their ERP_Measurements files).
  * Mean amplitudes in windows where the same contrast shows little or no effect, computed from the
    per-participant averages public/data/erpcore_<paradigm>.bin with ERPLAB's nearest-sample,
    inclusive window convention (as meanInWindow in src/lib/data/erpcore.ts).

ERP CORE is CC BY-SA 4.0 (Kappenman, Farrens, Zhang, Stewart & Luck, 2021).
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public/data"
OUT = DATA / "stats_effects.json"

AUTHORS = [
    ("n170", "N170", "faces − cars", "PO8", (110, 150)),
    ("mmn", "MMN", "deviants − standards", "FCz", (125, 225)),
    ("n2pc", "N2pc", "contralateral − ipsilateral", "PO7/PO8", (200, 275)),
    ("n400", "N400", "unrelated − related", "CPz", (300, 500)),
    ("p3", "P3", "rare − frequent", "Pz", (300, 600)),
    ("lrp", "LRP", "contralateral − ipsilateral", "C3/C4", (-100, 0)),
    ("ern", "ERN", "incorrect − correct", "FCz", (0, 100)),
]

# (paradigm, channel, window ms): windows without the canonical effect
WINDOWS = [
    ("n400", "CPz", (0, 100)),
    ("n400", "CPz", (100, 200)),
    ("p3", "Pz", (100, 200)),
    ("n170", "PO8", (300, 500)),
]


def averages(paradigm):
    m = json.loads((DATA / f"erpcore_{paradigm}.json").read_text())
    d = np.fromfile(DATA / f"erpcore_{paradigm}.bin", dtype="<i2").astype(float) * m["scale_uv"]
    d = d.reshape(len(m["conditions"]), len(m["subjects"]), len(m["channels"]), m["n_times"])
    t = m["tmin"] + np.arange(m["n_times"]) / m["sfreq"]
    return m, d, t


def main():
    effects = []
    for p, label, contrast, site, win in AUTHORS:
        m = json.loads((DATA / f"erpcore_{p}.json").read_text())
        par = np.array(m["authors_scores"]["mean_amp_parents"], dtype=float)
        effects.append({
            "id": p, "label": label, "contrast": contrast, "site": site, "window": list(win),
            "source": "authors", "x1": np.round(par[:, 0], 4).tolist(), "x2": np.round(par[:, 1], 4).tolist(),
        })
    for p, ch, win in WINDOWS:
        m, d, t = averages(p)
        c = m["channels"].index(ch)
        i0 = int(np.argmin(np.abs(t * 1000 - win[0])))
        i1 = int(np.argmin(np.abs(t * 1000 - win[1])))
        x = d[:, :, c, i0:i1 + 1].mean(axis=2)  # conditions × subjects
        base = next(a for a in AUTHORS if a[0] == p)
        effects.append({
            "id": f"{p}_{win[0]}_{win[1]}", "label": f"{base[1]} contrast, {win[0]}–{win[1]} ms",
            "contrast": base[2], "site": ch, "window": list(win), "source": "averages",
            "x1": np.round(x[0], 4).tolist(), "x2": np.round(x[1], 4).tolist(),
        })
    out = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "licence": "CC BY-SA 4.0",
        "attribution": "Kappenman, Farrens, Zhang, Stewart & Luck (2021), ERP CORE, NeuroImage 225:117465",
        "description": "Per-participant mean amplitudes (µV) of the two conditions of each contrast; 'authors' effects "
                       "are the authors' published scores, the others are computed from the per-participant averages.",
        "effects": effects,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    for e in effects:
        x = np.array(e["x1"]) - np.array(e["x2"])
        print(e["id"], len(x), round(x.mean(), 3), round(x.mean() / x.std(ddof=1) * np.sqrt(len(x)), 3))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
