"""Run a script with MNE's 3-D (PyVista) plotting replaced by stand-ins, for machines without a display.

    python data/scripts/run_headless.py script.py

Used by run_code.py. The stand-ins return a mock figure, so the code after a 3-D plot still runs;
2-D plots (matplotlib, saved nowhere under the Agg backend) run as usual.
"""

import runpy
import sys
from unittest import mock

import mne


def _figure(*args, **kwargs):
    return mock.MagicMock(name="3-D figure")


mne.viz.plot_alignment = _figure
mne.viz.Brain = _figure
for cls in (mne.SourceEstimate, mne.VectorSourceEstimate, mne.MixedSourceEstimate, mne.SourceSpaces):
    cls.plot = _figure

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
