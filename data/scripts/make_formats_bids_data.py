"""Data for the 'Data formats and EEG-BIDS' page.

1. public/data/fb_edf_segment.{json,bin}: 3 s of a real raw ERP CORE recording (participant 13, active
   visual oddball P3; BioSemi ActiveTwo, single-ended, no hardware high-pass, 1024 Hz), all 33 channels,
   exactly as stored in the authors' file, *including* the DC offsets of each channel (up to tens of
   mV). The values (float32 µV in the authors' file, steps of BioSemi's 31.25 nV) are stored unchanged
   as float32.
   The page simulates writing these data to EDF (16-bit) and BDF (24-bit) as MNE-Python's
   mne.export.export_raw does (physical range per channel type, per channel, or fixed).

2. src/lib/dsp/__tests__/fixtures/edf_export_mne.json: what MNE-Python actually writes and reads back
   for that segment (EDF and BDF, several physical ranges), to test the browser's encoder.

3. public/data/fb_bids_example.json: a real EEG-BIDS dataset written from the same recording with
   MNE-BIDS, twice: once with MNE-BIDS defaults only, once with the metadata a user must add by hand,
   plus the output of the BIDS validator for each. The page shows the file tree and the text files.

Data: ERP CORE by Emily S. Kappenman and Steven J. Luck (doi:10.18115/D5JW4R; Kappenman et al., 2021,
NeuroImage 225:117465), CC BY-SA 4.0. Participant 13's age, sex and handedness come from the ERP CORE
file Participant_Demographics.xlsx.

Run from the repository root (needs the raw P3 file of participant 13 in ~/mne_data/ERP_CORE/P3/raw,
as fetched by data/scripts/make_erpcore_raw_data.py; mne-bids, pybv and edfio; optionally the
BIDS validator via deno):
    python data/scripts/make_formats_bids_data.py [--deno /path/to/deno --validator /path/to/bids-validator.js]
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mne
import mne_bids
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = Path.home() / "mne_data" / "ERP_CORE" / "P3" / "raw" / "13_P3.set"
T0, DUR = 160.0, 3.0
LSB = 0.03125  # µV, BioSemi ActiveTwo
EOG = ["HEOG_left", "HEOG_right", "VEOG_lower"]
ATTRIBUTION = (
    "ERP CORE by Emily S. Kappenman and Steven J. Luck, doi:10.18115/D5JW4R (Kappenman et al., 2021, "
    "NeuroImage 225:117465). Raw P3 recording of participant 13, unchanged values."
)


def read_raw():
    raw = mne.io.read_raw_eeglab(RAW, preload=True, verbose="error")
    raw.set_channel_types({c: "eog" for c in EOG})
    return raw


def edf_segment(raw):
    sfreq = raw.info["sfreq"]
    i0 = int(round(T0 * sfreq))
    n = int(round(DUR * sfreq))
    x = raw.get_data(start=i0, stop=i0 + n) * 1e6
    x = x.astype(np.float32).astype(np.float64)  # the file stores float32 µV; undo MNE's V scaling error
    steps = np.diff(np.unique(x[0]))
    assert np.allclose(steps.min(), LSB, atol=2e-3), steps.min()
    out = ROOT / "public" / "data" / "fb_edf_segment"
    x.astype("<f4").tofile(out.with_suffix(".bin"))
    types = ["eog" if c in EOG else "eeg" for c in raw.ch_names]
    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": "P3 (active visual oddball)",
        "subject": 13,
        "source_file": RAW.name,
        "window_in_recording_s": [T0, T0 + DUR],
        "recording": "BioSemi ActiveTwo, single-ended (each electrode relative to the CMS/DRL circuit), "
        "no hardware high-pass, 24-bit, 31.25 nV per step, 1024 Hz",
        "channels": raw.ch_names,
        "channel_types": types,
        "sfreq": sfreq,
        "n_times": n,
        "lsb_uv": LSB,
        "layout": "float32 little-endian µV, [channel][time] (the values of the authors' file, which stores float32 µV)",
        "units": "µV",
        "licence": "CC BY-SA 4.0 (License.txt shipped with the ERP CORE data)",
        "attribution": ATTRIBUTION,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"segment: {n} samples x {len(types)} channels, {out.with_suffix('.bin').stat().st_size / 1024:.0f} kB; "
          f"range {x.min():.1f} to {x.max():.1f} µV")
    return x, types, sfreq


def edf_fixture(x, types, sfreq, names):
    """Export the segment with MNE and read it back."""
    info = mne.create_info(names, sfreq, types)
    raw = mne.io.RawArray(x * 1e-6, info, verbose="error")
    cases = [("EDF", "auto"), ("EDF", "channelwise"), ("EDF", (-3200.0, 3200.0)), ("EDF", (-25000.0, 25000.0)), ("BDF", "auto")]
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        for fmt, pr in cases:
            fname = Path(tmp) / f"seg.{fmt.lower()}"
            mne.export.export_raw(fname, raw, fmt=fmt.lower(), physical_range=pr, overwrite=True, verbose="error")
            back = (mne.io.read_raw_bdf if fmt == "BDF" else mne.io.read_raw_edf)(fname, preload=True, verbose="error")
            y = back.get_data(picks=names) * 1e6
            err = y - x
            res.append({
                "format": fmt,
                "physical_range": pr if isinstance(pr, str) else list(pr),
                "max_abs_error_uv": np.abs(err).max(axis=1).tolist(),
                "rms_error_uv": np.sqrt((err ** 2).mean(axis=1)).tolist(),
                "first": {c: y[i, :40].tolist() for i, c in enumerate(names) if c in ("FP1", "Cz", "P9", "HEOG_left")},
            })
    out = ROOT / "src" / "lib" / "dsp" / "__tests__" / "fixtures" / "edf_export_mne.json"
    out.write_text(json.dumps({"mne": mne.__version__, "cases": res}))
    print("fixture", out, out.stat().st_size // 1024, "kB")


LETTERS = "ABCDE"
EVENT_LEVELS = {
    **{f"{t}{s}": f"Stimulus: letter {LETTERS[s - 1]} in a block whose target is {LETTERS[t - 1]} ("
       + ("rare target" if t == s else "frequent non-target") + ")" for t in range(1, 6) for s in range(1, 6)},
    "201": "Response: correct button press.",
    "202": "Response: incorrect button press.",
}


def write_bids(raw, root, complete):
    raw = raw.copy()
    if complete:
        raw.set_montage(None)  # the EEGLAB file's channel locations are template positions, not measured
    else:
        raw.set_montage("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005", match_case=False)
    raw.info["line_freq"] = 60
    codes = sorted({int(d) for d in raw.annotations.description})
    event_id = {}
    for c in codes:
        if c >= 200:
            event_id["response/" + ("correct" if c == 201 else "incorrect")] = c
        else:
            event_id[f"stimulus/{'rare' if c // 10 == c % 10 else 'frequent'}/{c}"] = c
    raw.annotations.rename({str(v): k for k, v in event_id.items()})
    if complete:
        raw.info["subject_info"] = {"his_id": "013", "sex": 1, "hand": 1}
    bp = mne_bids.BIDSPath(subject="013", task="P3", datatype="eeg", root=root)
    mne_bids.write_raw_bids(raw, bp, event_id=event_id, format="BrainVision", allow_preload=True, overwrite=True, verbose="error")
    if complete:
        mne_bids.make_dataset_description(
            path=root,
            name="ERP CORE active visual oddball (P3), participant 13 (example)",
            authors=["Emily S. Kappenman", "Jaclyn L. Farrens", "Wendy Zhang", "Andrew X. Stewart", "Steven J. Luck"],
            data_license="CC-BY-SA-4.0",
            how_to_acknowledge="Cite Kappenman et al. (2021), NeuroImage 225:117465.",
            references_and_links=["https://doi.org/10.1016/j.neuroimage.2020.117465", "https://doi.org/10.18115/D5JW4R"],
            doi="doi:10.18115/D5JW4R",
            overwrite=True,
            verbose="error",
        )
        sidecar = bp.copy().update(suffix="eeg", extension=".json")
        mne_bids.update_sidecar_json(sidecar, {
            "TaskDescription": "Active visual oddball: letters A-E, one of them is the target in each block; "
            "press one button for the target and another for the other letters.",
            "Manufacturer": "BioSemi",
            "ManufacturersModelName": "ActiveTwo",
            "EEGReference": "CMS/DRL: recorded single-ended, each electrode relative to the CMS electrode (at PO1), with "
            "the DRL electrode (at PO2) closing the loop; no reference electrode. Re-reference offline.",
            "EEGGround": "DRL electrode at PO2 (the CMS/DRL pair takes the place of a ground electrode)",
            "HardwareFilters": {"Anti-aliasing filter": {"type": "fifth-order sinc", "half-power cutoff (Hz)": 204.8}},
            "SoftwareFilters": "n/a",
            "CapManufacturer": "n/a",
        }, verbose="error")
        ev = bp.copy().update(suffix="events", extension=".json")
        meta = json.loads(ev.fpath.read_text())
        meta["value"]["Levels"] = EVENT_LEVELS
        meta["onset"]["Description"] += (" Stimulus onsets are the trigger times: the LCD monitor showed the stimulus "
                                         "26 ms later, so add 0.026 s for stimulus-locked analyses.")
        ev.fpath.write_text(json.dumps(meta, indent=4))
        # channels.tsv: MNE-BIDS writes the Nyquist frequency as high_cutoff; the hardware low-pass is 204.8 Hz
        ch = bp.copy().update(suffix="channels", extension=".tsv").fpath
        lines = ch.read_text().strip().split("\n")
        col = lines[0].split("\t").index("high_cutoff")
        fixed = [lines[0]] + ["\t".join(v if j != col else "204.8" for j, v in enumerate(r.split("\t"))) for r in lines[1:]]
        ch.write_text("\n".join(fixed) + "\n")
        # participants.tsv: fill from the ERP CORE demographics (age 22, male, right-handed)
        p = root / "participants.tsv"
        rows = [r.split("\t") for r in p.read_text().strip().split("\n")]
        hdr = rows[0]
        vals = dict(zip(hdr, rows[1]))
        vals.update({"age": "22", "sex": "M", "handedness": "R"})
        p.write_text("\t".join(hdr) + "\n" + "\t".join(vals[h] for h in hdr) + "\n")
        (root / "README").write_text(
            "ERP CORE: active visual oddball (P3), participant 13\n"
            "=====================================================\n\n"
            "One recording from the ERP CORE (Kappenman et al., 2021), converted to EEG-BIDS with MNE-BIDS as an example.\n"
            "Recorded with a BioSemi ActiveTwo system (30 scalp electrodes, 3 EOG electrodes), single-ended, 1024 Hz.\n"
            "Electrode positions were not digitized (no electrodes.tsv): the cap followed the 10-10 system.\n\n"
            "License: CC BY-SA 4.0. Original data and documentation: https://doi.org/10.18115/D5JW4R\n"
        )
    return root


def validate(root, deno, validator):
    if not (deno and validator):
        return None
    out = subprocess.run([deno, "run", "--allow-read", "--allow-env", "--allow-net", "--allow-write", "--allow-run=git",
                          validator, str(root), "--json"], capture_output=True, text=True)
    try:
        rep = json.loads(out.stdout)
    except json.JSONDecodeError:
        print(out.stdout[-2000:], out.stderr[-2000:])
        raise
    issues = rep.get("issues", {}).get("issues", [])
    summary = {}
    for it in issues:
        key = (it.get("severity"), it.get("code"))
        s = summary.setdefault(key, {"severity": it.get("severity"), "code": it.get("code"), "count": 0, "fields": [], "files": [], "example": ""})
        s["count"] += 1
        sub = it.get("subCode")
        if sub and sub not in s["fields"]:
            s["fields"].append(sub)
        loc = it.get("location")
        if loc and loc not in s["files"] and len(s["files"]) < 4:
            s["files"].append(loc)
        if not s["example"] and it.get("issueMessage") and not sub:
            s["example"] = it["issueMessage"].strip()[:200]
    order = {"error": 0, "warning": 1}
    try:
        from importlib.metadata import version
        vv = version("bids_validator_deno")
    except Exception:
        vv = "?"
    return {"validator": f"bids-validator {vv} (schema {rep.get('summary', {}).get('schemaVersion')})", "issues": sorted(summary.values(), key=lambda s: (order.get(s["severity"], 2), s["code"] or ""))}


def snapshot(root, max_rows=14):
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        entry = {"path": rel, "bytes": p.stat().st_size}
        if p.suffix in (".eeg",):
            entry["binary"] = True
        else:
            text = p.read_text(encoding="utf-8")
            lines = text.rstrip("\n").split("\n")
            if p.suffix in (".tsv", ".vmrk") and len(lines) > max_rows:
                entry["text"] = "\n".join(lines[:max_rows])
                entry["more_lines"] = len(lines) - max_rows
            else:
                entry["text"] = text.rstrip("\n")
        files.append(entry)
    return files


def bids_example(raw, deno, validator):
    versions = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, complete in (("defaults", False), ("completed", True)):
            root = Path(tmp) / key / "erpcore_p3_bids"
            write_bids(raw, root, complete)
            versions[key] = {"files": snapshot(root), "validation": validate(root, deno, validator)}
    out = ROOT / "public" / "data" / "fb_bids_example.json"
    out.write_text(json.dumps({
        "about": "EEG-BIDS dataset written with MNE-BIDS from one raw ERP CORE recording, with defaults only and "
        "with the metadata added by hand; text files shown in full, long TSV/VMRK files truncated.",
        "mne_bids": mne_bids.__version__,
        "mne": mne.__version__,
        "licence": "CC BY-SA 4.0 (ERP CORE)",
        "attribution": ATTRIBUTION,
        "versions": versions,
    }, indent=1))
    print("bids example", out.stat().st_size // 1024, "kB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deno")
    ap.add_argument("--validator")
    args = ap.parse_args()
    raw = read_raw()
    x, types, sfreq = edf_segment(raw)
    edf_fixture(x, types, sfreq, raw.ch_names)
    bids_example(raw, args.deno, args.validator)


if __name__ == "__main__":
    main()
