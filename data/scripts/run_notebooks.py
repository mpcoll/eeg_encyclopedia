"""Execute every notebook in notebooks/ to check that it runs (used in CI).

Run from the repository root:  python data/scripts/run_notebooks.py [--out executed/]
Executed copies (with outputs) are written to --out; the committed notebooks stay output-free.
"""

import argparse
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("executed_notebooks"))
args = parser.parse_args()

failed = []
for path in sorted(Path("notebooks").rglob("*.ipynb")):
    print(f"Running {path} ...", flush=True)
    nb = nbformat.read(path, as_version=4)
    try:
        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
        print("  ok")
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED: {exc}")
        failed.append(str(path))
    out = args.out / path
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)

if failed:
    sys.exit(f"Failed notebooks: {failed}")
