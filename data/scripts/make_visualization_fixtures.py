"""Fixtures for src/components/demos/reporting/__tests__/vz.test.ts (the visualization page).

matplotlib's jet colour map at a few indices, CIELAB values and Machado et al. (2009) colour-vision
deficiency simulations (colorspacious, severity 100) for a few colours, and t-based between- and
within-participant (Cousineau-Morey) 95% intervals on random data.

Usage: python data/scripts/make_visualization_fixtures.py [out.json]
Requires numpy, scipy, matplotlib and colorspacious. Paste the printed JSON into the test file.
"""
import sys
import json, numpy as np, matplotlib
from colorspacious import cspace_convert
from scipy import stats
out = {}
jet = matplotlib.colormaps['jet'].resampled(256)(np.arange(256))[:, :3]
out['jet'] = {str(i): [round(float(v) * 255, 3) for v in jet[i]] for i in [0, 30, 64, 100, 128, 160, 200, 230, 255]}
cols = [[255, 0, 0], [0, 128, 255], [37, 200, 99], [253, 231, 37], [68, 1, 84], [128, 128, 128]]
out['lab'] = [[round(float(x), 4) for x in cspace_convert(np.array(c, float), 'sRGB255', 'CIELab')] for c in cols]
cvd = {}
for name, cs in [('deuteranopia', 'deuteranomaly'), ('protanopia', 'protanomaly'), ('tritanopia', 'tritanomaly')]:
    sp = {'name': 'sRGB1+CVD', 'cvd_type': cs, 'severity': 100}
    cvd[name] = [[round(float(np.clip(x, 0, 1)) * 255, 3) for x in cspace_convert(np.array(c) / 255, sp, 'sRGB1')] for c in cols]
out['cvd'] = cvd
out['cols'] = cols
rng = np.random.default_rng(3)
a = rng.normal(0, 2, (12, 5)) + rng.normal(0, 3, (12, 1))
b = a + rng.normal(-1, 1, (12, 5))
def tci(x):
    n = len(x); m = x.mean(0); h = stats.t.ppf(0.975, n - 1) * x.std(0, ddof=1) / np.sqrt(n); return m, h
m, h = tci(a)
out['between'] = {'a': a.round(6).tolist(), 'b': b.round(6).tolist(), 'mean': m.tolist(), 'half': h.tolist()}
J = 2
sm = (a + b) / 2; gm = sm.mean(0)
na = a - sm + gm; nb = b - sm + gm
_, ha = tci(na); _, hb = tci(nb)
out['within'] = {'half_a': (ha * np.sqrt(J / (J - 1))).tolist(), 'half_b': (hb * np.sqrt(J / (J - 1))).tolist()}
md, hd = tci(a - b)
out['diff'] = {'mean': md.tolist(), 'half': hd.tolist()}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'visualization_fixtures.json', 'w'))
print(json.dumps(out))
