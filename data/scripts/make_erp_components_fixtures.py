"""Fixture for src/lib/dsp/__tests__/ecTopo.test.ts: MNE's spherical-spline interpolation matrix
(the kernel used for bad-channel interpolation) from the 30 ERP CORE electrodes to a few points.

Run: python data/scripts/make_erp_components_fixtures.py
"""
import json
import pathlib
import re

import numpy as np
from mne.channels.interpolation import _make_interpolation_matrix

root = pathlib.Path(__file__).resolve().parents[2]
src = (root / "src/components/demos/foundations/montage64.ts").read_text()
pos = {m[0]: [float(m[1]), float(m[2]), float(m[3])]
       for m in re.findall(r"name: '(\w+)', u: \[([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\]", src)}
ERPCORE = ["Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
           "Fp2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2"]
pos_from = np.array([pos[c] for c in ERPCORE])
targets = ["AF3", "C1", "TP7", "POz", "Iz", "FT8", "CP6", "T7"]
pos_to = np.array([pos[c] for c in targets])
W = _make_interpolation_matrix(pos_from, pos_to)
out = {"from": ERPCORE, "to": targets, "pos_from": pos_from.tolist(), "pos_to": pos_to.tolist(), "W": W.tolist()}
dst = root / "src/lib/dsp/__tests__/fixtures/ec_spline_mne.json"
dst.write_text(json.dumps(out))
print("wrote", dst, W.shape)
