"""Real-data demo files for the ERP pages, from the ERP CORE.

The ERP CORE (Kappenman et al., 2021, doi:10.1016/j.neuroimage.2020.117465) provides data from
40 neurotypical adults for seven ERP components (N170, MMN, N2pc, N400, P3, LRP, ERN), together
with the authors' own processed data: re-referenced, high-pass filtered (0.1 Hz), ICA-corrected,
epoched, with artifactual epochs flagged, and averaged per participant with ERPLAB. This script
uses those processed files unchanged, so every average and every measurement matches the paper.

Run from the repository root (needs access to osf.io; ~330 MB of averages and scripts plus
~700 MB of P3/N170 epoch files the first time, cached in ~/mne_data/ERP_CORE):

    python data/scripts/make_erpcore_data.py --out public/data

Outputs:
    public/data/erpcore_<paradigm>.json/.bin   per-participant averages (all 28 scalp channels,
        two conditions), int16, layout [condition][subject][channel][time], plus trial counts,
        electrode positions, the authors' measurement parameters and their per-participant scores
    public/data/erpcore_p3_trials.json/.bin    single trials at Pz (rare and frequent), 128 Hz
    public/data/erpcore_n170_trials.json/.bin  single trials at PO8 (faces and cars), 256 Hz
    src/components/demos/erp/code/erpcoreFiles.ts  OSF ids of the epoch files, for the code panels

Licence: the OSF project is listed as CC BY 4.0; the License.txt shipped with the data says
CC BY-SA 4.0. The derived files are therefore distributed under CC BY-SA 4.0, credited as
"ERP CORE by Emily S. Kappenman and Steven J. Luck".
"""

import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

CACHE = Path.home() / "mne_data" / "ERP_CORE"
API = "https://api.osf.io/v2"

# OSF component of each paradigm, the two bins exported (1-based ERPLAB bin numbers), and the
# measurement parameters copied from the authors' Script12_Measure_ERPs.m (checked below against
# the script itself).
PARADIGMS = {
    "N170": dict(node="pfde9", bins=[1, 2], conds=["faces", "cars"], lock="stimulus",
                 window=[110, 150], onset_window=[10, 150], baseline=[-200, 0], chan="PO8",
                 diff="faces - cars", area="negative", ref="average of all 33 EEG sites"),
    "MMN": dict(node="5q4xs", bins=[1, 2], conds=["deviants", "standards"], lock="stimulus",
                window=[125, 225], onset_window=[25, 225], baseline=[-200, 0], chan="FCz",
                diff="deviants - standards", area="negative", ref="average of P9 and P10"),
    "N2pc": dict(node="yefrq", bins=[1, 2], conds=["target_left", "target_right"], lock="stimulus",
                 window=[200, 275], onset_window=[100, 275], baseline=[-200, 0], chan="PO7/PO8",
                 diff="contralateral - ipsilateral", area="negative", ref="average of P9 and P10"),
    "N400": dict(node="29xpq", bins=[1, 2], conds=["unrelated", "related"], lock="stimulus",
                 window=[300, 500], onset_window=[200, 500], baseline=[-200, 0], chan="CPz",
                 diff="unrelated - related", area="negative", ref="average of P9 and P10"),
    "P3": dict(node="etdkz", bins=[1, 2], conds=["rare", "frequent"], lock="stimulus",
               window=[300, 600], onset_window=[200, 600], baseline=[-200, 0], chan="Pz",
               diff="rare - frequent", area="positive", ref="average of P9 and P10"),
    "LRP": dict(node="28e6c", bins=[1, 2], conds=["left_response", "right_response"], lock="response",
                window=[-100, 0], onset_window=[-200, 0], baseline=[-800, -600], chan="C3/C4",
                diff="contralateral - ipsilateral", area="negative", ref="average of P9 and P10"),
    "ERN": dict(node="q6gwp", bins=[1, 2], conds=["incorrect", "correct"], lock="response",
                window=[0, 100], onset_window=[-100, 100], baseline=[-400, -200], chan="FCz",
                diff="incorrect - correct", area="negative", ref="average of P9 and P10"),
}
VISUAL = {"N170", "N2pc", "N400", "P3", "LRP", "ERN"}  # event codes shifted by the 26 ms monitor delay
# Left/right hemisphere pairs used by the authors for contra/ipsi waves (N2pc_Diff_Wave.txt, LRP_Diff_Wave.txt)
LH = ["FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1"]
RH = ["FP2", "F4", "F8", "FC4", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2"]
SCALP = ["FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
         "FP2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2"]
MNE_NAME = {"FP1": "Fp1", "FP2": "Fp2"}
MEASURES = {  # authors' output file -> key; mean amplitude and 50% area latency on unfiltered
    "Mean_Amplitude_Diff_Waves": "mean_amp_diff",  # waves, peaks and onset on 20 Hz low-passed ones
    "Peak_Amplitude_Diff_Waves": "peak_amp_diff",
    "Peak_Latency_Diff_Waves": "peak_lat_diff",
    "50%_Area_Latency_Diff_Waves": "area50_lat_diff",
    "Onset_Latency_Diff_Waves": "onset_lat_diff",
}


def osf_list(url):
    out, url = [], url + ("&" if "?" in url else "?") + "page[size]=100"
    while url:
        d = json.load(urllib.request.urlopen(url))
        out += d["data"]
        url = d["links"].get("next")
    return {
        (c["attributes"]["name"] + ("/" if c["attributes"]["kind"] == "folder" else "")):
        (c["relationships"]["files"]["links"]["related"]["href"] if c["attributes"]["kind"] == "folder"
         else c["links"]["download"])
        for c in out
    }


def osf_tree(paradigm, node):
    """Files of the paradigm's 'All Data and Scripts' folder (cached as JSON)."""
    path = CACHE / paradigm / "osf_tree.json"
    if path.exists():
        return json.loads(path.read_text())
    root = osf_list(f"{API}/nodes/{node}/files/osfstorage/")
    top = osf_list(root[next(k for k in root if k.startswith(paradigm + " All Data"))])
    tree = {"root": {k: v for k, v in top.items() if not k.endswith("/")}}
    proc = osf_list(top["EEG_ERP_Processing/"])
    tree["proc"] = {k: v for k, v in proc.items() if not k.endswith("/")}
    tree["meas"] = osf_list(proc["ERP_Measurements/"])
    subs = [k for k in top if k[:-1].isdigit()]
    with ThreadPoolExecutor(8) as ex:
        for k, files in zip(subs, ex.map(lambda k: osf_list(top[k]), subs)):
            tree[k[:-1]] = {n: u for n, u in files.items() if not n.endswith("/")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tree))
    return tree


def fetch(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(path) + ".part")
        Path(str(path) + ".part").rename(path)
    return path


def read_text(path):
    return Path(path).read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")


def osf_id(url):
    return url.rstrip("/").split("/")[-1]


def unit_vectors(names):
    """Electrode directions (+x right, +y front, +z up) from MNE's standard_1005 montage, projected
    from the sphere fitted to the 64-channel layout used by montage64.ts (same centre)."""
    std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    fit_names = mne.channels.make_standard_montage("biosemi64").ch_names + ["TP9", "TP10"]
    pts = np.array([std[n] for n in fit_names])
    A = np.c_[2 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    centre = sol[:3]
    u = np.array([std[MNE_NAME.get(n, n)] for n in names]) - centre
    return (u / np.linalg.norm(u, axis=1, keepdims=True)).round(5).tolist()


def check_script(paradigm, p, script):
    """Assert that the parameters above match the authors' measurement script."""
    def grab(name):
        return [float(x) for x in re.search(rf"^{name}\s*=\s*\[([^\]]*)\]", script, re.M).group(1).split()]
    assert grab("timewindow") == p["window"], (paradigm, grab("timewindow"))
    assert grab("timewindow_onsetlat") == p["onset_window"], paradigm
    assert grab("baselinecorr") == p["baseline"], paradigm
    chan = SCALP[int(grab("chan")[0]) - 1]
    assert chan == p["chan"].split("/")[0], (paradigm, chan)
    subs = re.search(r"^SUB\s*=\s*\{([^}]*)\}", script, re.M).group(1)
    return [int(s) for s in re.findall(r"'(\d+)'", subs)]


def read_measures(meas_dir, paradigm, subjects):
    out = {}
    for stem, key in MEASURES.items():
        f = meas_dir / f"{stem}_{paradigm}.txt"
        vals = {}
        for line in read_text(f).split("\n")[1:]:
            parts = line.split()
            if len(parts) >= 2:
                vals[int(parts[-1].split("_")[0])] = float(parts[0])
        out[key] = [vals[s] for s in subjects]
    f = meas_dir / f"Mean_Amplitude_Parent_Waves_{paradigm}.txt"
    vals = {}
    for line in read_text(f).split("\n")[1:]:
        parts = line.split()
        if len(parts) >= 3:
            vals[int(parts[-1].split("_")[0])] = [float(parts[0]), float(parts[1])]
    out["mean_amp_parents"] = [vals[s] for s in subjects]
    return out


def window_idx(times_ms, win):
    return int(np.argmin(np.abs(times_ms - win[0]))), int(np.argmin(np.abs(times_ms - win[1])))


def rebaseline(x, times_ms, win):
    i0, i1 = window_idx(times_ms, win)
    return x - x[..., i0:i1 + 1].mean(-1, keepdims=True)


def ms_window_mean(x, times_ms, win):
    """ERPLAB-style mean amplitude: samples nearest to the window edges, inclusive."""
    i0 = int(np.argmin(np.abs(times_ms - win[0])))
    i1 = int(np.argmin(np.abs(times_ms - win[1])))
    return x[..., i0:i1 + 1].mean(-1)


def _nan_to_none(obj):
    """JSON has no NaN: write missing scores as null."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    return obj


def write_bin(out, name, arr, meta):
    scale = float(np.abs(arr).max()) / 32000.0
    ints = np.round(arr / scale).astype("<i2")
    (out / f"{name}.bin").write_bytes(ints.tobytes())
    meta["scale_uv"] = scale
    (out / f"{name}.json").write_text(json.dumps(_nan_to_none(meta), indent=1, allow_nan=False) + "\n")
    print(f"  {name}.bin {ints.nbytes / 1e6:.2f} MB")


def contra_ipsi(data, chans, pair_left):
    """Contra and ipsi waves at a left-hemisphere channel and its right partner.
    data: [cond(target/response left, right)][subject][channel][time]."""
    li, ri = chans.index(pair_left), chans.index(RH[LH.index(pair_left)])
    left, right = data[0], data[1]
    contra = (left[:, ri] + right[:, li]) / 2
    ipsi = (left[:, li] + right[:, ri]) / 2
    return contra, ipsi


def averages(out, paradigm, p, tree, files_table):
    d = CACHE / paradigm
    for name in (f"{paradigm}_Subject_Summary.xlsx", f"README_{paradigm}.txt", "License.txt"):
        fetch(tree["root"][name], d / name)
    for name in (f"Script12_Measure_ERPs.m",) + tuple(f"{s}_{paradigm}.txt" for s in MEASURES) + (
            f"Mean_Amplitude_Parent_Waves_{paradigm}.txt",):
        fetch(tree["meas"][name], d / "meas" / name)
    subjects = check_script(paradigm, p, read_text(d / "meas" / "Script12_Measure_ERPs.m"))
    excluded = exclusions(d / f"{paradigm}_Subject_Summary.xlsx")
    assert sorted(set(range(1, 41)) - set(subjects)) == sorted(excluded), (paradigm, excluded)

    data, acc, rej, rebuilt = [], [], [], []
    for s in subjects:
        name = f"{s}_{paradigm}_erp_ar.erp"
        if name in tree[str(s)]:
            E = loadmat(fetch(tree[str(s)][name], d / "sub" / name), squeeze_me=True,
                        struct_as_record=False)["ERP"]
            labels = [c.labels for c in E.chanlocs]
            idx = [labels.index(c) for c in SCALP]
            assert E.srate == 256 and E.pnts == 256 and not E.isfilt
            times_ms = np.asarray(E.times, float)
            bin_labels = [b.strip() for b in E.bindescr[[b - 1 for b in p["bins"]]]]
            data.append(np.stack([E.bindata[idx, :, b - 1] for b in p["bins"]]))  # [cond][chan][time]
            acc.append([int(np.atleast_1d(E.ntrials.accepted)[b - 1]) for b in p["bins"]])
            rej.append([int(np.atleast_1d(E.ntrials.rejected)[b - 1]) for b in p["bins"]])
        else:  # the .erp file is missing on OSF (N170, participant 3): average the epochs as ERPLAB does
            epochs, flagged, bins, _ = epochs_for(paradigm, s, tree)
            x = epochs.get_data(picks=SCALP) * 1e6
            sel = [np.array([b in bb for bb in bins]) for b in p["bins"]]
            data.append(np.stack([x[m & ~flagged].mean(0) for m in sel]))
            acc.append([int((m & ~flagged).sum()) for m in sel])
            rej.append([int((m & flagged).sum()) for m in sel])
            rebuilt.append(s)
        # OSF ids of the authors' epoch files, for the code panels
        stem = [n for n in tree[str(s)] if n.endswith("_epoch_interp_ar.set")][0][:-4]
        files_table.setdefault(paradigm, {})[s] = [stem, osf_id(tree[str(s)][stem + ".set"]),
                                                   osf_id(tree[str(s)][stem + ".fdt"])]
    data = np.stack(data, 1)  # [cond][subject][chan][time]
    # Re-apply the authors' measurement baseline (ERPLAB 'meanbl': nearest samples, inclusive), so
    # that a plain window mean of the exported waves reproduces their scores.
    data = rebaseline(data, times_ms, p["baseline"])
    measures = read_measures(d / "meas", paradigm, subjects)

    # Check: our mean amplitudes reproduce the authors' scores
    if paradigm in ("N2pc", "LRP"):
        contra, ipsi = contra_ipsi(data, SCALP, p["chan"].split("/")[0])
        parents = np.stack([contra, ipsi])
    else:
        c = SCALP.index(p["chan"])
        parents = data[:, :, c]
    ours_par = ms_window_mean(parents, times_ms, p["window"]).T
    ours_diff = ours_par[:, 0] - ours_par[:, 1]
    err_diff = np.abs(ours_diff - np.array(measures["mean_amp_diff"])).max()
    err_par = np.abs(ours_par - np.array(measures["mean_amp_parents"])).max()
    print(f"{paradigm}: N={len(subjects)}, max |ours - authors'| mean amp diff {err_diff:.4f} µV, "
          f"parents {err_par:.4f} µV")
    assert err_diff < 0.002 and err_par < 0.002

    meta = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "paradigm": paradigm,
        "source": "ERPLAB averages <subject>_" + paradigm + "_erp_ar.erp from the OSF component "
                  f"https://osf.io/{p['node']}/ ('{paradigm} All Data and Scripts'), unchanged",
        "processing": (
            ("event codes shifted 26 ms later for the LCD monitor delay; " if paradigm in VISUAL else "")
            + "downsampled 1024 -> 256 Hz; re-referenced to the " + p["ref"]
            + "; high-pass 0.1 Hz (non-causal Butterworth, 12 dB/oct, half-amplitude cut-off); "
            "ocular artifacts corrected with ICA; bad non-measurement channels interpolated; "
            f"epoched {round(times_ms[0])} to {round(times_ms[-1])} ms around the {p['lock']}, baseline "
            f"{p['baseline'][0]} to {p['baseline'][1]} ms (re-applied here on the average with ERPLAB's "
            "measurement convention: mean of the samples nearest to the edges, inclusive); epochs with "
            "artifacts excluded from the "
            "average; no low-pass filter (the authors low-pass at 20 Hz, non-causal Butterworth "
            "48 dB/oct, only for peak and onset measures and plots)"),
        "lock": p["lock"],
        "reference": p["ref"],
        "subjects": subjects,
        "excluded": excluded,
        "exclusion_codes": {"AR": "over 25% of trials rejected for artifacts",
                            "TC": "fewer than 50% of trials remaining in a condition",
                            "ACC": "low behavioural accuracy"},
        "channels": SCALP,
        "channels_mne": [MNE_NAME.get(c, c) for c in SCALP],
        "u": unit_vectors(SCALP),
        "u_note": "electrode directions, +x right, +y front, +z up (MNE standard_1005)",
        "conditions": p["conds"],
        "bins": p["bins"],
        "bin_labels": bin_labels,
        "n_trials_accepted": acc,
        "n_trials_rejected": rej,
        "sfreq": 256.0,
        "tmin": float(times_ms[0]) / 1000,
        "n_times": int(times_ms.size),
        "units": "µV",
        "measurement": {
            "channel": p["chan"],
            "difference": p["diff"],
            "window_ms": p["window"],
            "onset_window_ms": p["onset_window"],
            "baseline_ms": p["baseline"],
            "area_latency_polarity": p["area"],
            "source": "Script12_Measure_ERPs.m in the paradigm's ERP_Measurements folder",
        },
        "authors_scores": {**measures, "note": (
            "Per-participant scores from the authors' ERP_Measurements files, in the order of "
            "'subjects': mean amplitude and 50% area latency on unfiltered difference waves, peak "
            "amplitude, peak latency and onset (50% peak) latency on 20 Hz low-passed ones; "
            "mean_amp_parents = [condition 1, condition 2] (contra, ipsi for N2pc and LRP).")},
        "layout": "int16 little-endian, [condition][subject][channel][time]; multiply by scale_uv",
        "licence": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
        "attribution": "ERP CORE by Emily S. Kappenman and Steven J. Luck "
                       "(https://doi.org/10.18115/D5JW4R); Kappenman et al. (2021), NeuroImage 225, "
                       "117465, doi:10.1016/j.neuroimage.2020.117465",
    }
    if rebuilt:
        meta["source"] += (f"; participant(s) {rebuilt}: no .erp file on OSF, so averaged here from the "
                           "authors' epoch file (non-flagged epochs of each bin, as ERPLAB does)")
    if paradigm in ("N2pc", "LRP"):
        meta["contra_ipsi_pairs"] = [[l, r] for l, r in zip(LH, RH)]
        meta["contra_ipsi_note"] = ("contra = mean of (condition 1 at the right channel, condition 2 at "
                                    "the left channel); ipsi = the other two (authors' diff-wave file)")
    write_bin(out, f"erpcore_{paradigm.lower()}", data.astype(np.float64), meta)
    return subjects, times_ms, data


def exclusions(xlsx):
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, data_only=True).active
    return {int(r[0]): str(r[1]) for r in ws.iter_rows(min_row=2, values_only=True)
            if isinstance(r[0], (int, float)) and r[1]}


def epochs_for(paradigm, subject, tree):
    """The authors' epoched, ICA-corrected file, read with MNE, plus artifact flags, bins and RTs."""
    d = CACHE / paradigm / "epochs"
    stem = [n for n in tree[str(subject)] if n.endswith("_epoch_interp_ar.set")][0][:-4]
    fetch(tree[str(subject)][stem + ".fdt"], d / (stem + ".fdt"))
    set_file = fetch(tree[str(subject)][stem + ".set"], d / (stem + ".set"))
    epochs = mne.read_epochs_eeglab(set_file, verbose="error")
    EEG = loadmat(set_file, squeeze_me=True, struct_as_record=False)["EEG"]
    flagged = np.asarray(EEG.reject.rejmanual, bool)
    bins, rts = [], []
    for e in EEG.epoch:
        lat = np.atleast_1d(e.eventlatency).astype(float)
        bini = np.atleast_1d(e.eventbini)
        i0 = int(np.argmin(np.abs(lat)))
        b = np.atleast_1d(bini[i0]).astype(int)
        bins.append(set(b[b > 0].tolist()))
        later = [l for l in lat if l > 0]
        rts.append(float(later[0]) if later else float("nan"))
    # Same bins from the MNE event names ('B1(11)/201' -> bin 1), as in the code-panel loader
    inv = {v: k for k, v in epochs.event_id.items()}
    for b, ev in zip(bins, epochs.events[:, 2]):
        name_bins = {int(x) for x in re.search(r"B([\d,]+)\(", inv[ev]).group(1).split(",")}
        assert name_bins == b
    return epochs, flagged, bins, np.array(rts)


def single_trials(out, paradigm, subjects, tree, chan, sfreq, crop_ms, avg_data, times_ms, cond_bins, conds):
    trials, meta_subj = [], []
    for si, s in enumerate(subjects):
        epochs, flagged, bins, rts = epochs_for(paradigm, s, tree)
        x = epochs.get_data(picks=[chan])[:, 0] * 1e6  # µV
        x = rebaseline(x, epochs.times * 1000, PARADIGMS[paradigm]["baseline"])
        # Check against the authors' average (non-flagged epochs of each bin)
        for ci, b in enumerate(cond_bins):
            sel = np.array([b in bb for bb in bins]) & ~flagged
            err = np.abs(x[sel].mean(0) - avg_data[ci, si, SCALP.index(chan)]).max()
            assert err < 1e-3, (paradigm, s, b, err)
        if sfreq != 256.0:
            x = mne.filter.resample(x, down=256.0 / sfreq, npad="auto", verbose="error")
        t = np.arange(x.shape[1]) / sfreq + epochs.tmin
        keep_t = (t >= crop_ms[0] / 1000 - 1e-9) & (t <= crop_ms[1] / 1000 + 1e-9)
        entry = {"subject": s}
        for ci, b in enumerate(cond_bins):
            sel = np.array([b in bb for bb in bins])
            trials.append(x[sel][:, keep_t])
            entry[conds[ci]] = {"n": int(sel.sum()), "flagged": flagged[sel].astype(int).tolist(),
                                "rt_ms": [None if np.isnan(r) else round(r, 1) for r in rts[sel]]}
        meta_subj.append(entry)
        tmin = float(t[keep_t][0])
        n_times = int(keep_t.sum())
    arr = np.concatenate(trials, 0)
    return arr, meta_subj, tmin, n_times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/data")
    ap.add_argument("--code-out", default="src/components/demos/erp/code/erpcoreFiles.ts")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files_table, kept = {}, {}
    for paradigm, p in PARADIGMS.items():
        tree = osf_tree(paradigm, p["node"])
        kept[paradigm] = (tree, *averages(out, paradigm, p, tree, files_table))

    common = {
        "dataset": "ERP CORE (Kappenman et al., 2021)",
        "licence": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
        "attribution": "ERP CORE by Emily S. Kappenman and Steven J. Luck "
                       "(https://doi.org/10.18115/D5JW4R); Kappenman et al. (2021), NeuroImage 225, "
                       "117465, doi:10.1016/j.neuroimage.2020.117465",
        "layout": "int16 little-endian; trials of subject 1 condition 1, subject 1 condition 2, "
                  "subject 2 condition 1, ...; each trial n_times samples; multiply by scale_uv",
    }
    for paradigm, chan, sfreq, crop, conds in (("P3", "Pz", 128.0, (-200, 800), ["rare", "frequent"]),
                                              ("N170", "PO8", 256.0, (-100, 300), ["faces", "cars"])):
        tree, subjects, times_ms, avg = kept[paradigm]
        arr, subj_meta, tmin, n_times = single_trials(out, paradigm, subjects, tree, chan, sfreq, crop,
                                                      avg, times_ms, PARADIGMS[paradigm]["bins"], conds)
        meta = {**common, "paradigm": paradigm, "channel": chan, "conditions": conds,
                "sfreq": sfreq, "tmin": tmin, "n_times": n_times, "units": "µV",
                "source": "authors' epoched, ICA-corrected files <subject>_" + paradigm
                          + "_..._epoch_interp_ar.set (all epochs in the two bins, including those "
                          "the authors flagged for artifacts: see 'flagged')",
                "processing": ("as the averages (see erpcore_" + paradigm.lower() + ".json); "
                               + ("resampled 256 -> 128 Hz (MNE, FFT-based, with anti-aliasing); "
                                  if sfreq != 256 else "")
                               + f"cropped to {crop[0]}..{crop[1]} ms; baseline as in the averages "
                               f"({PARADIGMS[paradigm]['baseline'][0]} to 0 ms, re-applied to each trial before resampling "
                               "and cropping, so the mean of the non-flagged trials equals the average)"),
                "rt_note": "response time (ms) of the first response event after the stimulus within "
                           "the epoch; null when it fell after the end of the epoch",
                "subjects": subj_meta}
        write_bin(out, f"erpcore_{paradigm.lower()}_trials", arr, meta)

    lines = ["/** Generated by data/scripts/make_erpcore_data.py: do not edit. */",
             "/** ERP CORE epoch files on OSF: [file stem, .set id, .fdt id] per included participant. */",
             "export const ERPCORE_FILES: Record<string, Record<number, [string, string, string]>> = {"]
    for paradigm, table in files_table.items():
        lines.append(f"  {paradigm}: {{")
        for s, (stem, a, b) in table.items():
            lines.append(f"    {s}: ['{stem}', '{a}', '{b}'],")
        lines.append("  },")
    lines.append("};")
    Path(args.code_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.code_out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
