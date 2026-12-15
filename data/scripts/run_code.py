"""Run the Python a reader can copy from the site, as collected by scripts/extract-code.mjs (used in CI).

    node scripts/extract-code.mjs --out code-check
    python data/scripts/run_code.py code-check [--baseline data/code_outputs.json] [--update-baseline]

A demo code panel that defines everything it uses is a complete script: it is run in a fresh working
directory with its own Python (3-D plots replaced by stand-ins, see run_headless.py), and fails on an error or after --timeout seconds. The numbers it prints are
compared with --baseline, so that a change of MNE or of the data that moves a printed result is caught as
well as one that breaks the code (relative tolerance --rtol). --update-baseline rewrites the baseline from
this run; a panel whose numbers differ between two runs (random data without a seed) is stored as null and
not compared.

The Python code blocks written in a page are joined in page order and treated the same way. Panels
and pages that use a name they never define (an `epochs` or `raw` made earlier) are fragments, checked
without running them: they must compile, their imports must work, every dotted name under an imported
module must exist, and keyword arguments must be accepted by the function or method they are passed to.
Methods are looked up on the class the usual variable names stand for (raw, epochs, evoked, ica, info,
montage). A script that runs but stops for want of something only the reader has (their own recording,
named by a relative path, or FreeSurfer) is checked the same way.

Writes a JSON report (--report) and, under GitHub Actions, a summary table. Exits 1 on any failure.
"""

import argparse
import ast
import importlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")


def numbers(text):
    return [float(x) for x in NUMBER.findall(text)]


HEADLESS = Path(__file__).with_name("run_headless.py")  # 3-D plots replaced by stand-ins
MISSING = re.compile(r"(FileNotFoundError|No such file or directory)\b.*?['\"]([^'\"]+)['\"]")


def run_panel(path, timeout):
    """Run one script in an empty directory; return (status, seconds, stdout, stderr).

    Status is "needs: <what>" when the script stops for want of something only the reader has: a file
    it names in its working directory (their own recording, sub-01_task-oddball_raw.fif) or FreeSurfer.
    """
    # One BLAS thread per script: --jobs scripts run at once, and multithreaded BLAS in each of them
    # oversubscribes the CPUs badly (a small matrix inverse can take seconds instead of milliseconds).
    threads = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    env = {**os.environ, **threads, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0", "PYTHONWARNINGS": "ignore"}
    t0 = time.time()
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(HEADLESS), str(path.resolve())], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
            )
            status = "ok" if p.returncode == 0 else "error"
            out, err = p.stdout, p.stderr
            last = (err.strip().splitlines() or [""])[-1]
            m = MISSING.search(last)
            if status == "error" and m and (m.group(2).startswith(cwd) or not m.group(2).startswith("/")):
                status = f"needs: the reader's {m.group(2).split('/')[-1]}"
            elif status == "error" and "FREESURFER_HOME" in last:
                status = "needs: FreeSurfer"
        except subprocess.TimeoutExpired as e:
            status, out, err = "timeout", (e.stdout or b"").decode(errors="replace"), f"timed out after {timeout} s"
    return status, time.time() - t0, out, err


# A download that failed on the server's side (OSF answers 500 or times out now and then), not the code.
NETWORK = re.compile(
    r"requests\.exceptions\.(ReadTimeout|ConnectTimeout|ConnectionError|HTTPError)|urllib\.error\.|"
    r"RemoteDisconnected|IncompleteRead|ChunkedEncodingError|Max retries exceeded|\b5\d\d Server Error"
)


def set_dataset_paths():
    """Store every MNE dataset path in the MNE config, as answering "y" to MNE's first-run question would.

    On a machine where a dataset's path was never stored (a fresh CI runner), loading it asks on stdin
    whether to store it, and a script run without a terminal stops with "Could not use input()".
    """
    try:
        import mne
        from mne.utils import config
    except ImportError:
        return
    keys = {"MNE_DATASETS_EEGBCI_PATH", "MNE_DATASETS_SAMPLE_PATH", "MNE_DATASETS_ERP_CORE_PATH"}
    keys |= set(getattr(config, "_known_config_types", ()))  # private: all of MNE's keys, where it exists
    root = os.environ.get("MNE_DATA") or mne.get_config("MNE_DATA") or str(Path.home() / "mne_data")
    for key in sorted(keys):
        if key.startswith("MNE_DATASETS_") and key.endswith("_PATH") and mne.get_config(key, use_env=False) is None:
            mne.set_config(key, os.path.abspath(root), set_env=False)


# ---------------------------------------------------------------- static check of page fragments

def _classes():
    import mne
    from mne.preprocessing import ICA

    return {
        "raw": mne.io.BaseRaw,
        "epochs": mne.BaseEpochs,
        "evoked": mne.Evoked,
        "ica": ICA,
        "info": mne.Info,
        "montage": mne.channels.DigMontage,
    }


def _dotted(node):
    """'a.b.c' for an attribute chain on a plain name, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _accepts(fn, kwargs):
    """The keyword arguments `fn` does not accept (none if it takes **kwargs or has no signature)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return []
    params = sig.parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return []
    names = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return [k for k in kwargs if k not in names]


def _stores(node):
    """Names a node binds anywhere inside it (assignment and loop targets, imports, defs, arguments...)."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
    return out


def _loads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def free_names(source):
    """Names the code reads before (or without) defining them: what a fragment expects to exist already.

    Top-level statements are taken in order, so `epochs = epochs[:60]` needs an `epochs`. Within a compound
    statement (a loop, an if) any name it binds counts as bound; function bodies are checked against
    everything the module defines, since they run when called.
    """
    import builtins

    tree = ast.parse(source)
    bound, free, bodies = set(dir(builtins)) | {"__file__", "__name__"}, set(), []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bodies.append(stmt)
            free |= set().union(*[_loads(d) for d in stmt.decorator_list]) - bound
            bound.add(stmt.name)
            continue
        if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and stmt.value is not None:
            # The value is evaluated before the target is bound (comprehension variables are its own).
            free |= _loads(stmt.value) - bound - _stores(stmt.value)
            if isinstance(stmt, ast.AugAssign):
                free |= _loads(stmt.target) - bound
            bound |= _stores(stmt)
            continue
        inner = _stores(stmt)
        free |= _loads(stmt) - bound - inner
        bound |= inner
    for fn in bodies:
        free |= _loads(fn) - bound - _stores(fn)
    return sorted(free)


def check_fragment(source):
    """Problems found in a code fragment, as strings (empty when it passes)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error, line {e.lineno}: {e.msg}"]
    problems, scope = [], {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                try:
                    mod = importlib.import_module(a.name)
                except Exception as e:  # noqa: BLE001
                    problems.append(f"line {node.lineno}: import {a.name}: {e}")
                    continue
                if a.asname:
                    scope[a.asname] = mod
                else:
                    scope[a.name.split(".")[0]] = importlib.import_module(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            try:
                mod = importlib.import_module(node.module)
            except Exception as e:  # noqa: BLE001
                problems.append(f"line {node.lineno}: from {node.module}: {e}")
                continue
            for a in node.names:
                if a.name == "*":
                    continue
                if hasattr(mod, a.name):
                    scope[a.asname or a.name] = getattr(mod, a.name)
                else:
                    try:
                        scope[a.asname or a.name] = importlib.import_module(f"{node.module}.{a.name}")
                    except ImportError:
                        problems.append(f"line {node.lineno}: {node.module} has no {a.name}")
    classes = _classes()

    def resolve(dotted):
        """The object a dotted name stands for, None if unknown, or raise AttributeError if it does not exist."""
        head, *rest = dotted.split(".")
        if head in scope:
            obj = scope[head]
        elif head in classes and rest:
            obj = classes[head]
        else:
            return None
        for i, attr in enumerate(rest):
            if not hasattr(obj, attr):
                # A submodule that is not imported by its parent package.
                if inspect.ismodule(obj):
                    try:
                        obj = importlib.import_module(f"{obj.__name__}.{attr}")
                        continue
                    except ImportError:
                        pass
                if inspect.ismodule(obj):
                    raise AttributeError(f"{'.'.join([head, *rest[: i + 1]])} does not exist")
                return None  # an attribute of an instance: not checked
            obj = getattr(obj, attr)
        return obj

    seen = set()
    for node in ast.walk(tree):
        target = node.func if isinstance(node, ast.Call) else node if isinstance(node, ast.Attribute) else None
        dotted = _dotted(target) if target is not None else None
        if not dotted or "." not in dotted:
            continue
        try:
            obj = resolve(dotted)
        except AttributeError as e:
            if str(e) not in seen:
                problems.append(f"line {node.lineno}: {e}")
                seen.add(str(e))
            continue
        if isinstance(node, ast.Call) and obj is not None and callable(obj):
            bad = _accepts(obj, [k.arg for k in node.keywords if k.arg])
            if bad:
                problems.append(f"line {node.lineno}: {dotted}() takes no argument {', '.join(bad)}")
    return problems


# ---------------------------------------------------------------- main

def close(a, b, rtol):
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--baseline", type=Path, default=Path("data/code_outputs.json"))
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--only", nargs="*", help="run only these files")
    args = ap.parse_args()

    manifest = json.loads((args.dir / "manifest.json").read_text())
    if args.only:
        manifest = [m for m in manifest if m["file"] in args.only]
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.exists() else {}
    results = []

    # Page code and panels that use names they never define are fragments: checked, not run.
    fragments, panels = [], []
    for m in manifest:
        source = (args.dir / m["file"]).read_text()
        try:
            free = free_names(source)
        except SyntaxError:
            free = ["(syntax error)"]
        if free:
            fragments.append({**m, "free": free})
        else:
            panels.append(m)

    for m in fragments:
        problems = check_fragment((args.dir / m["file"]).read_text())
        results.append({**m, "run": False, "status": "ok" if not problems else "error", "problems": problems})
        print(f"{'ok   ' if not problems else 'FAIL '} {m['file']}  (checked, not run: uses {', '.join(m['free'][:4]) or 'nothing'})", flush=True)
        for p in problems:
            print(f"        {p}")

    def job(m):
        status, secs, out, err = run_panel(args.dir / m["file"], args.timeout)
        if status.startswith("needs: "):
            # Checked like a fragment. The run got as far as this, so the code before it works too.
            problems = check_fragment((args.dir / m["file"]).read_text())
            print(f"{'ok   ' if not problems else 'FAIL '} {m['file']}  (checked, not run to the end: {status})", flush=True)
            for p in problems:
                print(f"        {p}")
            return {**m, "run": False, "needs": status[7:], "status": "ok" if not problems else "error", "problems": problems}
        if status == "ok" and args.update_baseline:
            again = run_panel(args.dir / m["file"], args.timeout)
            stable = again[0] == "ok" and close(numbers(out), numbers(again[2]), 1e-9)
        else:
            stable = None
        r = {**m, "run": True, "status": status, "seconds": round(secs, 1), "stdout": out[-4000:], "stderr": err[-4000:], "stable": stable}
        line = f"{'ok   ' if status == 'ok' else 'FAIL '} {m['file']}  ({secs:.0f} s)"
        if status != "ok":
            line += "\n        " + "\n        ".join((err.strip().splitlines() or [status])[-6:])
        print(line, flush=True)
        return r

    set_dataset_paths()
    with ThreadPoolExecutor(args.jobs) as ex:
        panel_results = list(ex.map(job, panels))

    # Scripts that failed on a download get one more try, one at a time: several scripts fetching the
    # same dataset at once load the server, and once one has it the others read it from disk.
    for i, r in enumerate(panel_results):
        if r["run"] and r["status"] == "error" and NETWORK.search(r["stderr"]):
            print(f"retry {r['file']}  (download failed)", flush=True)
            panel_results[i] = job(r)

    for r in panel_results:
        if r["status"] != "ok" or not r["run"]:
            continue
        got, key = numbers(r["stdout"]), r.get("key", r["file"])
        if args.update_baseline:
            baseline[key] = got if r["stable"] else None
        elif key in baseline and baseline[key] is not None and not close(got, baseline[key], args.rtol):
            r["status"] = "changed"
            r["problems"] = [f"printed numbers changed: was {baseline[key][:12]}, now {got[:12]}"]
            print(f"CHANGED {key}: was {baseline[key][:12]} now {got[:12]}")
    results += panel_results

    if args.update_baseline:
        keep = {r.get("key", r["file"]) for r in results}
        baseline = {k: v for k, v in sorted(baseline.items()) if k in keep or args.only}
        lines = [f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v)}" for k, v in baseline.items()]
        args.baseline.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
        print(f"Baseline written to {args.baseline}")

    failed = [r for r in results if r["status"] != "ok"]
    def count(kind, run):
        return sum(r["kind"] == kind and r["run"] == run for r in results)

    summary = (
        f"Run: {count('panel', True)} demo panels, {count('variant', True)} variants under other settings "
        f"and {count('page', True)} pages of code blocks. "
        f"Checked without running: {count('panel', False)} panels, {count('variant', False)} variants "
        f"and {count('page', False)} pages. "
        f"Failed: {len(failed)}"
    )
    print(summary)
    if args.report:
        args.report.write_text(json.dumps(results, indent=1))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        def first_error(r):
            lines = r.get("problems") or r.get("stderr", "").strip().splitlines()[-1:] or [r["status"]]
            return lines[0][:150].replace("|", "/")

        rows = [f"| {r['page']} | {r.get('demo', '(page code)')} | {r['status']} | {first_error(r)} |" for r in failed]
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"### Site code\n\n{summary}\n\n")
            if rows:
                f.write("| Page | Demo | Status | Error |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
