# Deep learning & foundation models section: phase 1 research notes

Status: research notes for writing the section, **not site content**. Started 2026-12-17.

Decisions from the site owner: a new top-level section, including a page on supervised deep learning,
research uses only (no clinical tasks).

Files here:

| File | What it holds |
|---|---|
| `models.md` | Fact table for 10 EEG foundation models (BENDR, BIOT, LaBraM, EEGPT, CBraMod, REVE, LUNA, CodeBrain, CSBrain, EEG-DINO), each fact with its source. |
| `literature.md` | Supervised deep learning references, evaluation pitfalls, independent benchmarks and critiques of foundation models, each with its source and whether the full text was read. |
| `model-cards/` | The Hugging Face cards of the braindecode copies of five models (pretraining datasets, input conventions). |
| `feasibility.py` | The feasibility test below. |

Both Markdown files were compiled by research agents and spot-checked (see "Verification" below). Every
number must still be checked against its source when it goes into a page.

## 1. What the evidence says (the section's message)

1. **On research tasks, gains over small supervised networks are small or absent.** Lee et al. (ICML 2025):
   "only marginal improvements (0.5%)" over EEGNet-type models (the arXiv v1 abstract says 0.9-1.2%: cite the
   published 0.5%), with millions vs thousands of parameters. EEG-FM-Compass and NeuralBench agree.
2. **Pretraining adds little for ERPs and motor imagery once simple features are available.** Maye-Lasserre
   et al. (arXiv 2026, full text checked): against randomly initialized copies of the same encoders, the
   pretraining gain is +0.029 κ for motor imagery and −0.002 κ for ERPs, and the mean gain falls from 0.070 to
   0.002 κ when spectral, covariance and coherency features are added. A supervised EEGNetv4 reaches 0.41
   (MI) and 0.26 (ERP) vs 0.10 and 0.02 for frozen pretrained encoders. Jeon et al. (arXiv 2026): no model
   beats a five-band log-power baseline on emotion or motor imagery.
3. **Frozen features are usually not enough; full fine-tuning wins** (EEG-FM-Compass: 9 of 12 models;
   AdaBrain-Bench, OmniEEG-Bench, EEG-FM-Bench agree).
4. **Test sets often overlap the pretraining data.** TUAB/TUEV are subsets of the TUH EEG corpus that most
   models pretrain on. For research data the same holds: **LaBraM and EEGPT were both pretrained on PhysioNet
   EEGMMIDB, which is MNE's EEGBCI dataset**, and EEGPT also on the High-Gamma Dataset, SEED and the Tsinghua
   SSVEP benchmark; LaBraM on BCI Competition IV-1, SEED/SEED-IV, Inria ERN and Brain Invaders P300 (model
   cards and papers).
5. **None of the ten model papers compares against a non-deep baseline** (CSP+LDA, Riemannian, band power).
   MOABB (Chevallier et al. 2024) found Riemannian pipelines best on MI, P300 and SSVEP, with deep nets
   needing > ~150 trials per class. The most positive benchmark (EEG-Arena) is a preprint.
6. **Leakage inflates results hugely**: Brookshire et al. (2024) 99.8% → 53.0% when splitting by subject
   instead of by segment; only 17 of 63 papers clearly avoided the leak.

Most of section C of `literature.md` is preprints from 2025-2026: the pages need an "as of" date.

## 2. Hands-on with braindecode 2.1.0

- Install: CPU `torch` and a **matching** `torchaudio` from the same PyTorch index, then
  `pip install "braindecode[hub]"`. Without the `hub` extra, `from_pretrained` fails on a missing `safetensors`;
  a torchaudio from PyPI with a CPU torch fails to import (`_torchaudio.so`). Both are reader pitfalls.
- Weights load with `Model.from_pretrained("braindecode/<repo>")` from the Hugging Face Hub (reachable from
  here, ~750 MB for the five models, BENDR most of it). EEGPT, BIOT and BENDR load with defaults; LaBraM
  and CBraMod need `n_chans`, `n_times`, `sfreq` and `chs_info` (from `epochs.info['chs']`).
- Embeddings: `model(x, return_features=True)` returns a dict with `features` (tokens) and `embedding`
  (pooled). The pooled 200-value embedding of LaBraM and CBraMod lost most of the information in tests; the
  flattened tokens did better.
- LaBraM matches channels by name (`ch_names=` in `forward`) against its 136-name list and refuses unknown
  names. **ERP CORE's EEGLAB files type the EOG channels as EEG**, so `pick('eeg')` keeps them: drop them by
  name.
- Input conventions (papers, see `models.md`): LaBraM and CBraMod 200 Hz, 1-s patches, units of 100 µV
  (µV / 100), LaBraM band-passed 0.1-75 Hz; EEGPT 256 Hz, 250-ms patches, **mV, average reference**; REVE and
  LUNA z-score; BENDR min-max. The models do not resample or rescale: wrong units fail silently.
- Licences: the braindecode copies on the Hub are tagged BSD-3-Clause even where the original weights have
  no licence (BENDR, CSBrain, EEG-DINO) or a restrictive one (LUNA CC BY-ND 4.0, REVE responsible-use
  licence). The page must give the original licence.
- braindecode 2.1.0 cites CodeBrain wrongly (it is Ma et al., ICLR 2026).

## 3. Feasibility of an offline demo on ERP CORE

ERP CORE (already used by the site) appears in none of the five models' pretraining lists. The
Maye-Lasserre paper may itself use ERP CORE MMN/N170/N2pc (unverified, from a summary of its Table 3).

Test (`feasibility.py`): P3 oddball, target vs standard, 34 subjects, 6,471 epochs (1,204 targets),
1-s epochs (−0.2 to 0.8 s), 28 scalp channels. Frozen encoders, flattened tokens, standardized logistic
regression (C = 0.01, not tuned). Baseline: mean amplitudes in 15 bins of 52 ms from 0 to 0.8 s on all
channels, shrinkage LDA. ROC AUC, 5-fold within each subject, and 5-fold grouped by subject.

| Features | Size | Within-subject AUC (mean, sd) | Cross-subject AUC |
|---|---|---|---|
| Binned amplitudes + shrinkage LDA | 420 | 0.808 (0.084) | 0.769 |
| LaBraM, pretrained | 5,600 | 0.629 (0.094) | 0.649 |
| LaBraM, untrained copy | 5,600 | 0.748 (0.094) | 0.693 |
| CBraMod, pretrained | 5,600 | 0.673 (0.091) | 0.674 |
| EEGPT, pretrained | 14,336 | 0.767 (0.106) | 0.712 |

Reading: no frozen encoder reaches the simple baseline, and pretrained LaBraM does worse than an untrained
copy of itself, in line with Maye-Lasserre et al. for ERPs. Not yet a result for the site: the probe was not
tuned, a 1-s window gives LaBraM and CBraMod a single patch per channel, and there is no fine-tuning arm.

Cost: embedding all 34 subjects takes 7-10 s (LaBraM, CBraMod) and ~3 min (EEGPT) on 4 CPU cores; the
logistic regressions on the large token sets take most of the ~25 min. An offline data script is affordable,
including a fine-tuning arm for one small model (to be timed).

## 4. Consequences for the page plan

- Page "Evaluation pitfalls" gains a concrete, checkable case: the EEGBCI overlap (any reader testing LaBraM
  or EEGPT on MNE's motor-imagery example data is testing on pretraining data).
- Page "Using one with MNE" must lead with input conventions (units, rate, reference, channel names) and
  the install pitfalls above.
- The compare page's table can be built from `models.md`, keeping only research-task columns, with
  original licences and an "as of" date.
- Demo for "Adapting a model": learning curves on ERP CORE P3 (number of labelled subjects or trials) for
  baseline, frozen probe, untrained-copy control and fine-tuning, with nested tuning of the probe.

## 5. Verification done in phase 1

Checked against the papers (web pages read directly): Lee et al. 2025 (both abstracts; PMLR 0.5% vs arXiv
0.9-1.2%), Jeon et al. 2026 (abstract: the three claims), Maye-Lasserre et al. 2026 (full text sections 1-3:
random-init comparison, per-family κ, 0.070 → 0.002, EEGNetv4 0.41/0.26), Brookshire et al. 2024 (99.8% vs
53.0%; 17 of 63). Model input conventions for LaBraM, CBraMod and EEGPT cross-checked between the papers'
notes in `models.md` and the braindecode model cards.

Open: BENDR parameter count and hours; EEGPT weights licence; hours for several models; the MOABB 2024 paper's
publication status; EEG-FM-Compass and Zhou et al. DOIs; the ERP datasets in Maye-Lasserre Table 3.
