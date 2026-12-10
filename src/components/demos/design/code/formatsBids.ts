/** MNE-Python / MNE-BIDS code panels for the Data formats and EEG-BIDS page. */
import { erpcoreRawLoader } from '../../preproc/code/erpcoreRaw';
import type { EdfFormat } from '../../../../lib/dsp/edfQuant';

export type RangeMode = 'auto' | 'channelwise' | 'fixed';

/** Export 3 s of the raw ERP CORE recording to EDF/BDF with MNE and read it back. */
export function exportCode(p: { removeDc: boolean; fmt: EdfFormat; range: RangeMode; fixed: number; channel: string }): string {
  const ch = p.channel === 'FP1' ? 'Fp1' : p.channel === 'FP2' ? 'Fp2' : p.channel;
  const pr = p.range === 'fixed' ? `(-${p.fixed}.0, ${p.fixed}.0)` : `"${p.range}"`;
  return `${erpcoreRawLoader([13])}
import edfio  # MNE's EDF/BDF writer

raw = load_erpcore_raw(13)  # as recorded: single-ended, no high-pass, so with DC offsets
i0 = int(round(160.0 * raw.info["sfreq"]))
x = (raw.get_data(start=i0, stop=i0 + 3072) * 1e6).astype(np.float32).astype(float)  # 160-163 s, uV as in the file
${p.removeDc ? 'x -= x.mean(axis=1, keepdims=True)  # remove each channel\'s offset first\n' : ''}seg = mne.io.RawArray(x * 1e-6, mne.create_info(raw.ch_names, raw.info["sfreq"], raw.get_channel_types()))

mne.export.export_raw("seg.${p.fmt.toLowerCase()}", seg, fmt="${p.fmt.toLowerCase()}", physical_range=${pr}, overwrite=True)
back = mne.io.read_raw_${p.fmt.toLowerCase()}("seg.${p.fmt.toLowerCase()}", preload=True)
y = back.get_data(picks=raw.ch_names) * 1e6
err = y - x

i = raw.ch_names.index("${ch}")
sig = edfio.read_${p.fmt === 'EDF' ? 'edf' : 'bdf'}("seg.${p.fmt.toLowerCase()}").signals[i]
step = (sig.physical_max - sig.physical_min) / (sig.digital_max - sig.digital_min)
print(f"${ch}: physical range {sig.physical_min} to {sig.physical_max} uV, step {step:.4g} uV")
print(f"${ch}: RMS error {np.sqrt(np.mean(err[i] ** 2)):.4g} uV, max error {np.abs(err[i]).max():.4g} uV")
print(f"worst channel: max error {np.abs(err).max():.4g} uV")
`;
}

/** Write the example dataset with MNE-BIDS: defaults only, or completed by hand. */
export function bidsCode(ver: 'defaults' | 'completed'): string {
  const complete = ver === 'completed';
  return `${erpcoreRawLoader([13])}
import json
import mne_bids  # pip install mne-bids (checked with 0.21)

raw = load_erpcore_raw(13)  # the whole recording; sets template 10-05 positions and line_freq = 60
${complete ? 'raw.set_montage(None)  # the positions are a template, not measured: do not write them\nraw.info["subject_info"] = {"his_id": "013", "sex": 1, "hand": 1}  # male, right-handed\n' : ''}
# Event names: the stimulus codes 11-55 (tens digit = target letter of the block, ones digit = letter
# shown; rare when they are equal) and the responses 201 (correct) and 202 (incorrect)
event_id = {}
for code in sorted({int(d) for d in raw.annotations.description}):
    if code >= 200:
        event_id["response/" + ("correct" if code == 201 else "incorrect")] = code
    else:
        event_id[f"stimulus/{'rare' if code // 10 == code % 10 else 'frequent'}/{code}"] = code
raw.annotations.rename({str(v): k for k, v in event_id.items()})

root = Path("bids_${ver}")
bids_path = mne_bids.BIDSPath(subject="013", task="P3", datatype="eeg", root=root)
mne_bids.write_raw_bids(raw, bids_path, event_id=event_id, format="BrainVision",
                        allow_preload=True, overwrite=True)
${
  complete
    ? `
mne_bids.make_dataset_description(
    path=root, name="ERP CORE active visual oddball (P3), participant 13 (example)",
    authors=["Emily S. Kappenman", "Jaclyn L. Farrens", "Wendy Zhang", "Andrew X. Stewart", "Steven J. Luck"],
    data_license="CC-BY-SA-4.0", how_to_acknowledge="Cite Kappenman et al. (2021), NeuroImage 225:117465.",
    references_and_links=["https://doi.org/10.1016/j.neuroimage.2020.117465", "https://doi.org/10.18115/D5JW4R"],
    doi="doi:10.18115/D5JW4R", overwrite=True)
mne_bids.update_sidecar_json(bids_path.copy().update(suffix="eeg", extension=".json"), {
    "TaskDescription": "Active visual oddball: letters A-E, one of them is the target in each block; "
                       "press one button for the target and another for the other letters.",
    "Manufacturer": "BioSemi", "ManufacturersModelName": "ActiveTwo",
    "EEGReference": "CMS/DRL: recorded single-ended, each electrode relative to the CMS electrode (at PO1), with "
                    "the DRL electrode (at PO2) closing the loop; no reference electrode. Re-reference offline.",
    "EEGGround": "DRL electrode at PO2 (the CMS/DRL pair takes the place of a ground electrode)",
    "HardwareFilters": {"Anti-aliasing filter": {"type": "fifth-order sinc", "half-power cutoff (Hz)": 204.8}},
    "CapManufacturer": "n/a",
})
# events.json: describe every value
ev = bids_path.copy().update(suffix="events", extension=".json").fpath
meta = json.loads(ev.read_text())
L = "ABCDE"
meta["value"]["Levels"] = {f"{t}{s}": f"Stimulus: letter {L[s - 1]} in a block whose target is {L[t - 1]} "
                           + ("(rare target)" if t == s else "(frequent non-target)") for t in range(1, 6) for s in range(1, 6)}
meta["value"]["Levels"].update({"201": "Response: correct button press.", "202": "Response: incorrect button press."})
meta["onset"]["Description"] += " The monitor showed the stimulus 26 ms after the trigger."
ev.write_text(json.dumps(meta, indent=4))
# channels.tsv: the hardware low-pass, not the Nyquist frequency
ch = bids_path.copy().update(suffix="channels", extension=".tsv").fpath
rows = [r.split("\\t") for r in ch.read_text().strip().split("\\n")]
col = rows[0].index("high_cutoff")
for r in rows[1:]:
    r[col] = "204.8"
ch.write_text("\\n".join("\\t".join(r) for r in rows) + "\\n")
# participants.tsv: age from the ERP CORE demographics file
pt = root / "participants.tsv"
pt.write_text(pt.read_text().replace("sub-013\\tn/a", "sub-013\\t22"))
(root / "README").write_text("ERP CORE: active visual oddball (P3), participant 13 ... (what, who, licence, "
                             "what was not measured)\\n")
`
    : ''
}
mne_bids.print_dir_tree(root)
raw_back = mne_bids.read_raw_bids(bids_path)  # events come back as annotations
print(raw_back.annotations.count())
# Validate (needs Deno, installed by: pip install bids-validator-deno):
#   bids-validator-deno ${'bids_' + ver}
`;
}
