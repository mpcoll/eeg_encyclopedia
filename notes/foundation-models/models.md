# EEG foundation models: verified fact table

Compiled 2026-12-17. Every fact below is followed by its source in brackets. "unverified" means I could not confirm it from a primary source (the paper, the official repository or the official model card). "derived" means I calculated it from stated numbers; the source does not state it.

Sources for every model were read directly: arXiv/NeurIPS/MICCAI PDFs (converted with pdftotext), raw GitHub README and LICENSE files, and the Hugging Face model API and model cards. braindecode 2.1.0 docstrings were used only to find references, never as evidence.

Conventions: **Research-type** = MI, ERP/P300/ERN, emotion, SSVEP, imagined speech, vigilance, mental arithmetic/stress, gait. **Clinical** = TUAB, TUEV, TUAR, TUSL, seizure (CHB-MIT, IIIC, Siena), mental-disorder diagnosis (Mumtaz). **Sleep** is marked "sleep (clinical-ish)".

---

## Context: TUH EEG Corpus (TUEG)

- Citation: Obeid, I. & Picone, J. (2016). The Temple University Hospital EEG Data Corpus. *Frontiers in Neuroscience*, 10, article 196. DOI 10.3389/fnins.2016.00196. Your recollection is correct. [https://api.crossref.org/works/10.3389/fnins.2016.00196] [https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2016.00196/full]
- Size in the 2016 paper (release v0.6.0): "16,986 sessions from 10,874 unique subjects"; 572 GB of uncompressed EDF files and reports; "14 years of clinical EEG data"; "29.1 years (total duration summed over all EEG channels)". [Frontiers URL above]
- **The 2016 paper gives no total in hours.** The 29.1 years is summed over channels, so it is not recording hours.
- Later sizes come only from secondary sources, the model papers. CBraMod states that TUEG has "69,652 clinical EEG recordings from 14,987 subjects across 26,846 sessions, with a total duration of 27,062 hours" [https://arxiv.org/abs/2412.07236, Sec. 3.1]. LUNA lists TUEG as 14,987 subjects and 21,787.32 h after its own preprocessing [https://arxiv.org/abs/2510.22257, Table 11]. A primary NEDC/TUH source for current hours: unverified.
- TUAB, TUEV, TUAR, TUSL, TUSZ and TUEP are all subsets of TUEG. LaBraM, CBraMod and EEG-DINO say so explicitly [LaBraM arXiv 2405.18765 Sec. 3.1 and App. D; CBraMod App. D; EEG-DINO MICCAI Sec. 3.1].

---

## 1. BENDR

**Citation.** Kostas, D., Aroca-Ouellette, S., & Rudzicz, F. (2021). BENDR: Using Transformers and a Contrastive Self-Supervised Learning Task to Learn From Massive Amounts of EEG Data. *Frontiers in Human Neuroscience*, 15, 653659. DOI 10.3389/fnhum.2021.653659. Preprint: arXiv:2101.12037. [https://api.crossref.org/works/10.3389/fnhum.2021.653659] [https://arxiv.org/abs/2101.12037]

**Pretraining data.**
- TUEG versions 1.1 and 1.2, "approximately 1.5 TB of European-data-format (EDF) EEG recordings before preprocessing". [arXiv Sec. 2.1; Frontiers Sec. 2.1.1]
- The paper describes TUEG as recordings "of over 10,000 people". [same]
- Total hours: unverified (not stated).

**Model size.**
- The Frontiers version states: "The total number of parameters trained in configuration (1) is over one billion parameters." [https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2021.653659/full, Discussion]
- The released files are `encoder.pt` (15.2 MB) and `contextualizer.pt` (584 MB) [https://github.com/SPOClab-ca/BENDR/releases/expanded_assets/v0.1-alpha]. Neither file size fits "over one billion", so the true parameter count is unverified.
- Architecture: a 6-block conv encoder with 512 filters per block, and a transformer with 8 layers, 8 heads, model dimension 1536 and feed-forward dimension 3076. [arXiv Sec. 2.3]
- Later papers list BENDR as 0.39M [LUNA Table 1], which is probably the encoder only. Treat as unverified.

**Objective.** Contrastive self-supervision adapted from wav2vec 2.0. Spans of the conv-encoder features are masked, and the transformer must pick the true feature vector from 20 distractors drawn from the same sequence. Unlike wav2vec 2.0, the targets are not quantized. [arXiv Sec. 2.3–2.4.1]

**Input conventions.**
- Sampling rate: resampled to 256 Hz. [arXiv Sec. 2.2]
- Window: 60 s pretraining sequences (15,360 samples). The architecture is "ostensibly agnostic to sequence length". [arXiv Sec. 2.2]
- Downsampling: the encoder downsamples by 96×, giving about 2.67 Hz (one vector per ~375 ms). [arXiv Sec. 2.3]
- Channels: a fixed montage of 19 UI 10/20 channels mapped through DN3 "Deep1010", plus 1 extra "relative amplitude" channel, for 20 channels in total. Missing channels are set to 0 and extra channels are ignored. [arXiv Sec. 2.2]
- Scaling: each sequence is min-max scaled to [-1, 1]. The added channel carries the constant (max(s_i) − min(s_i)) / (max(S_ds) − min(S_ds)). [arXiv Sec. 2.2]
- Filtering: TUEG files with a higher sampling rate were kept only if their low-pass did not violate Nyquist. The downstream P300 data were low-passed below 120 Hz. No band-pass is described. [arXiv Sec. 2.2]

**Downstream tasks.** None use TUH data, so there is no overlap with the pretraining corpus. [arXiv Table 1]
- MMI (PhysioNet motor imagery L/R): research
- BCIC IV 2a (MI, 4-class): research
- ERN (Kaggle error-related negativity): research
- P300 (Donchin speller): research
- SSC (Sleep-EDF, 5 stages): sleep (clinical-ish)

**Weights and licence.**
- Weights are public as GitHub release v0.1-alpha ("Making pre-trained weights available"). [https://github.com/SPOClab-ca/BENDR/releases/tag/v0.1-alpha]
- **No licence is stated.** The repo has no LICENSE file (raw fetch returned 404), and the GitHub sidebar shows no licence. [https://github.com/SPOClab-ca/BENDR]
- braindecode's Hugging Face mirror `braindecode/braindecode-bendr` carries a `bsd-3-clause` tag. The upstream licence does not support that tag. [https://huggingface.co/api/models/braindecode/braindecode-bendr]

**Non-deep baselines.**
- BENDR runs no non-deep baseline of its own.
- In its background section it notes that, in prior self-supervised sleep work (Banville et al.), "a linear classification of simple hand-crafted features was still highest performing overall". [arXiv Sec. 1.1]
- It also admits: "Outside of the MMI and SSC dataset, remaining results are not competitive with more targeted solutions". [Frontiers, Results]

---

## 2. BIOT

**Citation.** Yang, C., Westover, M. B., & Sun, J. (2023). BIOT: Biosignal Transformer for Cross-data Learning in the Wild. *NeurIPS 2023* (Advances in Neural Information Processing Systems 36). The preprint arXiv:2305.10351 has a different title: "BIOT: Cross-data Biosignal Learning in the Wild". [https://papers.neurips.cc/paper_files/paper/2023/file/f6b30f3e2dd9cb53bbf2024402d02295-Paper-Conference.pdf] [https://arxiv.org/abs/2305.10351]

**Pretraining data.** BIOT is not EEG-only. [NeurIPS PDF Table 1, Sec. 3.4, 3.6, App. A]
- PREST: a **private/proprietary** resting EEG set from a hospital sleep lab. 6,478 recordings, 5,110,992 samples, each 10 s, 16 bipolar montage channels at 200 Hz. The README calls it the "MGH EEG corpus". [https://github.com/ycq091044/BIOT]
- SHHS (sleep EEG): 5,445 recordings, 5,093,522 samples, each 30 s, channels C3-A2 and C4-A1 at 125 Hz.
- Cardiology: ECG, used for the separate ECG models.
- A "6 EEG datasets" checkpoint further trains the PREST+SHHS model, *with labels*, on the training sets of CHB-MIT, IIIC Seizure, TUAB and TUEV. [NeurIPS Sec. 3.6]
- Hours: not stated. Derived from the stated sample counts, PREST is about 14,200 h and SHHS about 42,400 h.

**Model size.** "All the pre-trained models in this paper have a similar scale (∼3.3 million parameters)." [NeurIPS Sec. 3.4] Later papers list 3.2M [LaBraM Table 1].

**Objective.** Contrastive. The model drops channels and tokens to make a perturbed copy of the input, then uses a BYOL-style predictor to predict the embedding of the original from the perturbed copy, with a softmax cross-entropy (contrastive) loss at T = 0.2. [NeurIPS Sec. 2.3(3)]

**Input conventions.**
- Sampling rate: 200 Hz. [README; NeurIPS Sec. 2.1, App. B]
- Tokens: 1 s per channel (200 samples), with 0.5 s overlap in the paper's example. The README runs use `--token_size 200 --hop_length 100`.
- Channels: a learned channel-embedding table indexed by channel. The checkpoints expect the 16 named bipolar channels (FP1-F7 … P4-O2); the 18-channel checkpoints add C3-A2 and C4-A1. [README]
- Scaling: each channel is divided by its 95th percentile of absolute amplitude. [NeurIPS Sec. 2.1]
- Filtering: unverified (not stated).

**Downstream tasks.**
- EEG, all clinical: CHB-MIT (seizure), IIIC Seizure (6 ictal-interictal-injury-continuum patterns), TUAB (abnormal), TUEV (events).
- Non-EEG: PTB-XL (ECG arrhythmia) and HAR (accelerometer).
- No research-type EEG tasks.
- Overlap: PREST and SHHS are not TUH data. However, the "6 EEG datasets" checkpoint was trained with labels on the TUAB and TUEV training sets and then evaluated on those test sets (same corpora). [NeurIPS Sec. 3.6; README]

**Weights and licence.**
- Weights are public in the repo folder `pretrained-models/`: EEG-PREST-16-channels, EEG-SHHS+PREST-18-channels and EEG-six-datasets-18-channels. [README]
- Code is MIT ("Copyright (c) 2023 Chaoqi Yang"). [https://raw.githubusercontent.com/ycq091044/BIOT/main/LICENSE]
- The weights sit in the same MIT repo. No separate weights licence is stated.

**Non-deep baselines.** None. All baselines are deep networks: SPaRCNet, ContraWR, CNN-Transformer, FFCL and ST-Transformer. [NeurIPS Sec. 3.1]

---

## 3. LaBraM

**Citation.** Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024). Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI. *ICLR 2024*. arXiv:2405.18765; OpenReview https://openreview.net/forum?id=QzTpTRVtrP. [arXiv journal_ref; PDF header "Published as a conference paper at ICLR 2024"; https://github.com/935963004/LaBraM]

**Pretraining data.**
- "Total time is 2534.78 hours" from about 20 datasets. [arXiv App. D]
- TUH subsets: TUAR 92.22 h, TUEP 591.22 h, TUSZ 1138.53 h and TUSL 20.59 h.
- Public research datasets: BCI Comp IV-1, Emobrain, Grasp and Lift, Inria BCI, PhysioNet MMI (47.3 h), Raw EEG Data, Resting State, SEED series (SEED, SEED-IV, SEED-GER, SEED-FRA; 166.75 h), Siena, SPIS, Target vs Non-Target, among others.
- 342.23 h of self-collected data from >140 subjects.
- Total subject count: unverified (not stated).

**Model size.** LaBraM-Base 5.8M, Large 46M, Huge 369M. [arXiv Sec. 3.2]

**Objective.**
- Stage 1 trains a VQ neural tokenizer ("vector-quantized neural spectrum prediction") that predicts the Fourier amplitude and phase of each patch.
- Stage 2 trains a transformer to predict the tokenizer's discrete codes for masked EEG channel patches. [arXiv Sec. 2.2–2.3]

**Input conventions.**
- Preprocessing: band-pass 0.1–75 Hz, 50 Hz notch, resample to 200 Hz. [arXiv Sec. 3.2 Preprocessing; README]
- Patches: 1 s (200 samples) per channel; at most 256 patches per sample (e.g. 64 channels × 4 s). [arXiv Sec. 3.2]
- Channels: learned spatial embeddings keyed by electrode name. The code's `standard_1020` list has 136 entries, including 16 bipolar names. The README stresses: "Provide the input channel order list." [https://github.com/935963004/LaBraM/blob/main/utils.py; README]
- Units: the paper says "we normalize it by setting the unit to 0.1 mV". The README says "Set unit to µV", and the code then divides by 100 (`samples / 100`). Net expectation: µV / 100, i.e. units of 100 µV. [arXiv Sec. 3.2; README; https://github.com/935963004/LaBraM/blob/main/engine_for_finetuning.py]

**Downstream tasks.**
- TUAB (abnormal): clinical
- TUEV (events): clinical
- SEED-V (emotion, App. F): research
- MoBI (gait regression, App. F): research
- Overlap: "the four downstream datasets are excluded from the pre-training datasets" and "the recordings of TUAB and TUEV are disjoint from recordings of pre-training datasets". [arXiv Sec. 3.2, 3.5]
- Still, the pretraining data include other TUEG subsets (TUAR, TUEP, TUSZ, TUSL), and SEED-V comes from the same lab as the pretraining SEED series and the self-collected data. Subject-level overlap: unverified.

**Weights and licence.**
- Only **LaBraM-Base** and the VQ tokenizer are released: `checkpoints/labram-base.pth` and `checkpoints/vqnsp.pth`. Large and Huge files return 404. [https://github.com/935963004/LaBraM/tree/main/checkpoints] CBraMod also notes that "only the pre-trained weights of LaBraM-Base are opened publicly". [CBraMod arXiv Sec. 3.2]
- Code is MIT ("Copyright (c) 2024 Weibang Jiang"). The weights sit in the same repo; no separate weights licence. [https://raw.githubusercontent.com/935963004/LaBraM/main/LICENSE]

**Non-deep baselines.** None. Baselines are SPaRCNet, ContraWR, CNN-Transformer, FFCL, ST-Transformer and BIOT. [arXiv Tables 1, 2, 6]

---

## 4. EEGPT

**Citation.** Wang, G., Liu, W., He, Y., Xu, C., Ma, L., & Li, H. (2024). EEGPT: Pretrained Transformer for Universal and Reliable Representation of EEG Signals. *NeurIPS 2024* (Advances in Neural Information Processing Systems 37). OpenReview https://openreview.net/forum?id=lvS2b8CjG5. No arXiv version found. [https://proceedings.neurips.cc/paper_files/paper/2024/file/4540d267eeec4e5dbd9dae9448f0b739-Paper-Conference.pdf]

**Pretraining data.** All research datasets, no TUH data. Hours: unverified (not stated). [PDF Table 1, App. C.1]
- PhysioNet MI/ME: 109 subjects
- HGD (High-Gamma): 14 subjects
- TSU SSVEP benchmark: 35 subjects
- SEED (emotion): 15 subjects
- M3CV (multi-paradigm): 106 subjects
- Derived total: 279 subjects.

**Model size.** The paper is internally inconsistent.
- The abstract and README say "10-million-parameter".
- Table 6 lists 8 pretrained variants: tiny1 0.4M, tiny2 0.5M, tiny3 1.6M, little 6.4M, base1 19M, base2 25M, base3 76M, large 101M.
- The TUAB/TUEV tables report "Ours 25M" and "Ours-Tiny 4.7M".
- "We used the optimal large model … for testing on all downstream tasks." [PDF abstract, Sec. 3.2, Tables 2–3, 6]

**Objective.** Masked autoencoding with two losses: a spatio-temporal representation-alignment loss (masked-input features predicted to match a momentum encoder's features of the full input) and reconstruction of raw masked patches. 50% of time patches and 80% of channel patches are masked. [PDF Sec. 2, 3.2]

**Input conventions.**
- Sampling rate: 256 Hz.
- Window: 4 s (T = 1024).
- Patches: 64 samples (250 ms).
- Channels: up to 58 electrodes (M = 58). Learned channel embeddings are keyed by electrode name through a "codex book" mapping. The code's `CHANNEL_DICT` has 58 names. [PDF Sec. 2.3, 3.2; https://github.com/BINE022/EEGPT/blob/main/downstream/Modules/models/EEGPT_mcae_finetune.py]
- Units: **mV** ("scaling (mV)"; "standardized to mV"). [PDF Sec. 3.1, App. C.1]
- Reference: average re-reference.
- Filtering: a 0–38 Hz band-pass applies to the MI *downstream* datasets. Pretraining filtering is unverified (not stated).

**Downstream tasks.** [PDF Table 1, Sec. 3.3]
- BCIC-2A, BCIC-2B (MI): research
- KaggleERN: research
- PhysioNet P300: research
- Sleep-EDFx: sleep (clinical-ish)
- TUAB, TUEV: clinical
- Overlap: none of the downstream sets are in pretraining, and pretraining has no TUH data. PhysioNet MI (pretraining) and PhysioNet P300 (downstream) are different PhysioNet datasets. [PDF App. C]

**Weights and licence.**
- Only the large checkpoint is released: `eegpt_mcae_58chs_4s_large4E.ckpt`, on a figshare private share link https://figshare.com/s/e37df4f8a907a866df4b. [https://github.com/BINE022/EEGPT README]
- Code is Apache-2.0. [https://raw.githubusercontent.com/BINE022/EEGPT/main/LICENSE]
- Licence of the figshare weights: unverified (page returned 403).

**Non-deep baselines.** None. Comparisons are BENDR, BIOT, LaBraM, and the BIOT baseline set for TUAB/TUEV. [PDF Sec. 3.2]

---

## 5. CBraMod

**Citation.** Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. *ICLR 2025*. arXiv:2412.07236; OpenReview https://openreview.net/forum?id=NPNUHgHF2w (listed as "ICLR 2025 Poster"). [arXiv; OpenReview API]

**Pretraining data.**
- TUEG, cleaned to "1,109,545 EEG samples … longer than 9000 hours". [arXiv Sec. 3.1]
- Cleaning steps: drop recordings ≤ 5 min; trim the first and last minute; reject any 30 s sample with |amplitude| > 100 µV.
- TUEG description in the paper: 14,987 subjects and 26,846 sessions overall. How many subjects were retained: unverified.

**Model size.** 4.0M. [arXiv Tables 7–14 "Params"] LUNA's paper lists CBraMod as 69.3M [LUNA Table 1], which contradicts this.

**Objective.** Masked patch reconstruction: 50% of patches are masked and the raw signal of the masked patches is reconstructed. [arXiv Sec. 2.4, 3.1]

**Input conventions.**
- Preprocessing: band-pass 0.3–75 Hz, **60 Hz** notch, resample to 200 Hz. [arXiv Sec. 3.1]
- Window: 30 s samples.
- Patches: 1 s (200 samples). A 19-channel × 30 s sample gives 570 patches. [arXiv Sec. 3.1]
- Channels: pretrained on a fixed list of 19 channels (Fp1, Fp2, F7, F3, Fz, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2).
- Channel identity: there is no name-keyed embedding. Position comes from "asymmetric conditional positional encoding", a depthwise conv over the channel × time patch grid. [arXiv Sec. 2.2, 3.1]
- Units: "setting the unit to 100 µV", as in LaBraM. [arXiv Sec. 3.1]

**Downstream tasks.** [arXiv Table 1]
- FACED, SEED-V (emotion): research
- PhysioNet-MI, SHU-MI (MI): research
- BCIC2020-3 (imagined speech): research
- SEED-VIG (vigilance): research
- MentalArithmetic (stress): research
- ISRUC: sleep (clinical-ish)
- CHB-MIT (seizure): clinical
- Mumtaz2016 (MDD diagnosis): clinical
- TUEV, TUAB: clinical
- Overlap: the paper acknowledges that TUEV and TUAB are subsets of the pretraining corpus TUEG. Its appendix re-pretrains models with each one excluded ("CBraMod (excluding TUEV/TUAB)") and reports them still competitive. The main results use a model pretrained with those recordings included. [arXiv App. D, Tables 13–14]

**Weights and licence.**
- One pretrained checkpoint is public on Hugging Face (`pretrained_weights.pth`). [https://huggingface.co/weighting666/CBraMod; README]
- Code is MIT ("Copyright (c) 2025 Jiquan Wang"). [https://raw.githubusercontent.com/wjq-learning/CBraMod/main/LICENSE]
- The Hugging Face weights are tagged **apache-2.0**; the card is otherwise empty. [https://huggingface.co/api/models/weighting666/CBraMod]

**Non-deep baselines.** None. The "non-foundation-model baselines" are all deep: EEGNet, EEGConformer, SPaRCNet, ContraWR, CNN-Transformer, FFCL and ST-Transformer. [arXiv Sec. 3.2]

---

## 6. REVE (secondary)

**Citation.** El Ouahidi, Y., Lys, J., Thölke, P., Farrugia, N., Pasdeloup, B., Gripon, V., Jerbi, K., & Lioi, G. (2025). REVE: A Foundation Model for EEG – Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects. *NeurIPS 2025* (poster). arXiv:2510.21585; OpenReview https://openreview.net/forum?id=ZeFMtRBy4Z. [arXiv API; OpenReview API]

**Pretraining data.**
- 92 datasets (OpenNeuro, MOABB, TUH, and others): 24,274 subjects, 150,833 sessions, 61,415 h, 19 TB raw. "The majority … clinical EEG recordings", plus cognitive and BCI data. [arXiv Sec. 3.1.1, App. B]
- Recordings used in downstream tasks were removed. [arXiv Sec. 3.1.1]

**Model size.** Small 12M, Base 69M, Large 408M. [arXiv Table 6]

**Objective.** Masked autoencoder (MAE) with spatio-temporal block masking (55%). The model reconstructs raw masked patches with an L1 loss, plus a secondary loss that reconstructs masked patches from an attention-pooled global token. [arXiv Sec. 2, Table 5]

**Input conventions.**
- Preprocessing: resample to 200 Hz, band-pass 0.5–99.5 Hz. [arXiv Sec. 3.1.1; model card "must be sampled at 200 Hz"]
- Normalization: z-score using statistics across the recording session, then clip at 15 SD. Signals above 100 µV are not rejected.
- Patches: 1 s with 0.1 s overlap. [arXiv Table 5]
- Channels: arbitrary count. A 4D Fourier positional encoding takes the electrodes' **3D coordinates** plus time. The model card maps electrode names to coordinates with the `brain-bzh/reve-positions` bank. [arXiv Sec. 2.2; https://huggingface.co/brain-bzh/reve-base]

**Downstream tasks.** [arXiv Table 1]
- PhysioNet-MI, BCIC-IV-2a (MI): research
- FACED (emotion): research
- MAT (mental arithmetic/stress): research
- BCIC2020-3 (imagined speech): research
- HMC, ISRUC: sleep (clinical-ish)
- TUEV, TUAB: clinical
- Mumtaz: clinical
- Overlap: TUH data are in pretraining, but recordings used downstream were removed. [arXiv Sec. 3.1.1]

**Weights and licence.**
- Public on Hugging Face: `brain-bzh/reve-small`, `reve-base`, `reve-large`, and `reve-positions`. They were not gated when checked (HF API `gated: False`). braindecode's docstring says access had to be requested, so the gating may have changed. [https://huggingface.co/api/models?author=brain-bzh]
- The weights use the custom **"REVE Responsible Use License v1.0"** (effective 14 September 2026; licensor IMT Atlantique). It allows research, commercial, educational and personal use. It forbids re-identification, non-consensual surveillance and similar uses, and states the model is not intended as a medical device. [https://huggingface.co/brain-bzh/reve-base/blob/main/LICENSE]
- Code is MIT. [https://raw.githubusercontent.com/elouayas/reve_eeg/main/LICENSE]

**Non-deep baselines.** None. Baselines are EEGNet, EEGConformer, SPaRCNet, ContraWR, CNN-Transformer, FFCL, ST-Transformer, BIOT, LaBraM and CBraMod. [arXiv Sec. 4]

---

## 7. LUNA (secondary)

**Citation.** Döner, B., Ingolfsson, T. M., Benini, L., & Li, Y. (2025). LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis. *NeurIPS 2025* (poster). arXiv:2510.22257; OpenReview https://openreview.net/forum?id=uazfjnFL0G. [arXiv; OpenReview API]

**Pretraining data.**
- TUEG: 14,987 subjects, 21,787.32 h, bipolar montage. [arXiv Sec. 4.1, Table 11]
- Siena Scalp EEG: 14 subjects, 141.0 h, unipolar.
- Stated total: ">21,000 hours" in the abstract and "over 21,900 hours" in Sec. 4.1.

**Model size.** Base 7M, Large 43M, Huge 311.4M. [arXiv Sec. 4.1, Table 1; https://huggingface.co/PulpBio/LUNA]

**Objective.** Masked patch reconstruction (Smooth-L1 on masked and visible patches) plus an auxiliary "query specialization" loss. Learned queries cross-attend over channels to give a fixed-size latent. [arXiv Sec. 3]

**Input conventions.**
- Preprocessing: band-pass 0.1–75 Hz, 50 or 60 Hz notch, resample to **256 Hz**. [arXiv Sec. 4.1]
- Montage: TUH data use a bipolar double-banana montage; Siena and SEED-V are unipolar.
- Normalization: per-channel z-score per sample.
- Patches: 40 samples. Samples are 5 s (1 s for SEED-V).
- Channels: any number. Identified by NeRF-style sinusoidal encoding of normalized **3D electrode coordinates**. [arXiv Sec. 3.1]

**Downstream tasks.** [arXiv Sec. 4.1]
- TUAB (abnormal): clinical
- TUAR (artifacts): clinical/TUH
- TUSL (slowing): clinical
- SEED-V (emotion): research
- Overlap: "All subjects and recordings from the downstream evaluation datasets … were strictly excluded from this pre-training set".
- Caveat: TUAR and TUSL use **random sample-level 80/10/10 splits**, not subject-wise splits. The authors acknowledge this.

**Weights and licence.**
- Public on Hugging Face: `LUNA_base`, `LUNA_large` and `LUNA_huge` safetensors.
- The weights are **CC BY-ND 4.0**. Commercial use of unmodified weights is allowed, but fine-tuned or adapter weights may not be redistributed. [https://huggingface.co/PulpBio/LUNA]
- Code is Apache-2.0. [https://github.com/pulp-bio/BioFoundation README and LICENSE]

**Non-deep baselines.** None (deep and foundation baselines only). [arXiv Tables 1–2]

---

## 8. CodeBrain (secondary)

**Citation.** Ma, J., Wu, F., Lin, Q., Xing, Y., Liu, C., Jia, Z., & Feng, M. (2026). CodeBrain: Bridging Decoupled Tokenizer and Multi-Scale Architecture for EEG Foundation Model. *ICLR 2026* (poster). arXiv:2506.09110; OpenReview https://openreview.net/forum?id=msJgEkjwh5. [arXiv API comment; OpenReview API; https://github.com/jingyingma01/CodeBrain]
- **The braindecode 2.1.0 docstring gives the wrong authors and title** ("Yi Ding, Xuyang Chen, …", "Scalable Code EEG Pre-Training …").

**Pretraining data.** TUEG with the CBraMod pipeline: 1,109,545 samples, "about 9,246 hours". [arXiv Sec. 3.1]

**Model size.** EEGSSM backbone 15.17M (8 layers). Scaling study from 3.86M to 146.75M. Tokenizer size: unverified. [arXiv Sec. 3.2, 4]

**Objective.** Two stages. First, a "TFDual" VQ tokenizer with separate temporal and frequency codebooks (4,096 codes each). Second, an EEGSSM encoder predicts the discrete tokens of masked patches (masking ratio 0.5) with cross-entropy. [arXiv Sec. 2, 3.2]

**Input conventions.**
- Preprocessing: the 19 channels listed in the paper, band-pass 0.3–75 Hz, 60 Hz notch, resample to 200 Hz.
- Window: 30 s segments.
- Patches: 1 s.
- Scaling: segments with |amplitude| > 100 µV are dropped, and values are divided by 100 (units of 100 µV, assuming µV input). [arXiv Sec. 3.1]
- Channel identification for new montages: unverified.

**Downstream tasks.** [arXiv Table 1]
- FACED, SEED-V (emotion): research
- BCIC2020-T3 (imagined speech): research
- MentalArithmetic: research
- SHU-MI: research
- ISRUC S1/S3: sleep (clinical-ish)
- CHB-MIT: clinical
- TUEV, TUAB: clinical
- Overlap: the paper acknowledges that TUEV and TUAB are part of TUEG. The appendix reports an "excluding" variant. [arXiv App., Tables 7–8]

**Weights and licence.**
- Public on Hugging Face (`CodeBrain.pth` and `CodeBrain_Tokenizer.pth`), tagged apache-2.0. [https://huggingface.co/YjMajy/CodeBrain]
- Code is Apache-2.0. [https://raw.githubusercontent.com/jingyingma01/CodeBrain/main/LICENSE]

**Non-deep baselines.** None (deep and foundation-model baselines only). [arXiv Sec. 3.2]

---

## 9. CSBrain (secondary)

**Citation.** Zhou, Y., Wu, J., Ren, Z., Yao, Z., Lu, W., Peng, K., Zheng, Q., Song, C., Ouyang, W., & Gou, C. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding. *NeurIPS 2025* (spotlight). arXiv:2506.23075; OpenReview https://openreview.net/forum?id=agcXjEHmyW. [arXiv; OpenReview API venue "NeurIPS 2025 spotlight"]

**Pretraining data.** TUEG with the same cleaning as CBraMod: 1,109,545 segments, "over 9,000 hours". [arXiv Sec. 3.1]

**Model size.** 12 layers, hidden size 200 [arXiv App. Table 3]. The ablation says "2 to 12 [layers] … corresponds to model sizes from 1.4M to 4.9M". Derived from those two statements: the released 12-layer model is about 4.9M.

**Objective.** Masked autoencoding: 50% of patches are masked and reconstructed. [arXiv Sec. 3.1]

**Input conventions.**
- Preprocessing: band-pass 0.3–75 Hz, 60 Hz notch, 200 Hz, "normalized to 100 µV". [arXiv Sec. 2, 3.1]
- Window: 30 s samples (6,000 time points).
- Channels: 19 channels.
- Channel identity: tokens are grouped by anatomical brain region (10–20 positions). [arXiv Sec. 2, App. Table 3]

**Downstream tasks.** 16 datasets. [arXiv Table 1]
- BCIC-IV-2a, PhysioNet-MI, SHU-MI (MI): research
- FACED, SEED-V (emotion): research
- BCIC2020-3 (imagined speech): research
- SEED-VIG (vigilance): research
- MentalArithmetic: research
- ISRUC, HMC: sleep (clinical-ish)
- CHB-MIT, Siena (seizure): clinical
- Mumtaz2016: clinical
- TUEV, TUAB, TUSL: clinical
- Overlap: TUEV, TUAB and TUSL are TUEG subsets. **I found no statement that they were excluded from pretraining.**

**Weights and licence.**
- Pretrained and fine-tuned weights are on Google Drive. [https://github.com/yuchen2199/CSBrain README]
- **No licence stated**: no LICENSE file was found (404). braindecode's source comment also notes it "ships no license file".

**Non-deep baselines.** None in the experiments. The related work discusses CSP, Riemannian methods, LDA, SVM and logistic regression but does not test them. [arXiv Sec. 3.2, App. A]

---

## 10. EEG-DINO (secondary)

**Citation.** Wang, X., Liu, X., Liu, X., Si, Q., Xu, Z., Li, Y., & Zhen, X. (2025). EEG-DINO: Learning EEG Foundation Models via Hierarchical Self-Distillation. *MICCAI 2025*, LNCS, pp. 196–205. DOI 10.1007/978-3-032-04927-8_19. [https://api.crossref.org/works/10.1007/978-3-032-04927-8_19] [https://papers.miccai.org/miccai-2025/paper/3347_paper.pdf]

**Pretraining data.** TUEG with CBraMod's preprocessing: 1,109,545 samples, "over 9000 hours". [MICCAI PDF Sec. 3.1]

**Model size.** S 4.6M, M 33M, L 201M. [PDF Table 1; HF card]

**Objective.** DINO-style hierarchical self-distillation between a student and an EMA teacher across channel-aware multi-views (2 global, 2 masked, 8 local), with CLS-level and masked patch-level distillation losses. [PDF Sec. 2]

**Input conventions.**
- Sampling rate: 200 Hz.
- Channels: 19 common 10–20 channels.
- Window: 30 s epochs.
- Patches: 1 s ("1-second temporal segment across all channels").
- Positional embeddings: decoupled spatial and temporal. [PDF Sec. 2.1, 3.1]
- Units, scaling and filtering: the paper says only "following CBraMod". Explicit values are unverified.

**Downstream tasks.**
- TUEV, TUAB: clinical
- SEED-V: research
- Overlap: the paper calls TUEV and TUAB subsets of TUEG; **no exclusion reported**. [PDF Sec. 3.1]

**Weights and licence.**
- Public on Hugging Face: `model_EEG_DINO_S.pt`, `_M.pt` and `_L.pt`. [https://huggingface.co/eegdino/EEG-DINO]
- **No licence stated**: no licence tag or LICENSE file. The braindecode mirror `braindecode/eegdino-small-pretrained` is tagged bsd-3-clause.

**Non-deep baselines.** None. Baselines are BIOT, LaBraM-Base, CBraMod, CNN-Transformer and ST-Transformer. [PDF Sec. 3.1]

---

## Skipped

Brant (intracranial) and BrainOmni (EEG+MEG) were not researched, as instructed.

---

## Summary table

| Model | Venue (year) | Pretraining data | Hours | Params (released) | Objective | fs / patch | Channels identified by | Units / scaling | TUAB/TUEV vs pretraining | Weights | Code licence / weights licence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BENDR | Front. Hum. Neurosci. (2021) | TUEG v1.1–1.2 (~1.5 TB) | unverified | unverified ("over one billion" stated; files 15 MB + 584 MB) | Contrastive, wav2vec 2.0-style | 256 Hz / 96× conv downsampling; 60 s windows | Fixed 19-ch 10/20 (Deep1010) + amplitude channel | Per-sequence min-max to [-1, 1] | Not evaluated on TUH | GitHub release | **None stated** / none stated |
| BIOT | NeurIPS (2023) | PREST (private) + SHHS; "6-dataset" ckpt adds labelled TUAB/TUEV/CHB-MIT/IIIC train sets | not stated (derived ~56k) | ~3.3M | Contrastive (BYOL-style predictor) on channel/token-dropped views | 200 Hz / 1 s tokens | Learned channel-embedding table (16/18 bipolar names) | Per-channel 95th-percentile | **6-dataset ckpt trained on TUAB/TUEV train splits** | GitHub repo | MIT / (in MIT repo) |
| LaBraM | ICLR (2024) | ~20 datasets incl. TUH subsets, SEED series, self-collected | 2,534.78 | Base 5.8M (only Base released; Large 46M, Huge 369M unreleased) | Masked prediction of VQ tokenizer codes (neural spectrum) | 200 Hz / 1 s | Learned embeddings keyed by electrode name (136-entry list) | µV/100 (0.1 mV units) | TUAB/TUEV recordings excluded; other TUEG subsets in | GitHub repo | MIT / (in MIT repo) |
| EEGPT | NeurIPS (2024) | PhysioMI, HGD, TSU, SEED, M3CV (279 subjects, derived) | not stated | Large 101M per Table 6 (abstract says 10M; tables say 25M) | Masked AE + spatio-temporal representation alignment | 256 Hz / 64 samples (250 ms); 4 s | Learned embeddings keyed by name (58 electrodes) | **mV**, average reference | No TUH in pretraining | figshare | Apache-2.0 / unverified |
| CBraMod | ICLR (2025) | TUEG (cleaned) | >9,000 | 4.0M | Masked patch reconstruction | 200 Hz / 1 s; 30 s | Fixed 19 ch; conv positional encoding (no name embedding) | 100 µV units; >100 µV samples rejected | **Subsets of pretraining**; exclusion ablation in appendix | HF | MIT / apache-2.0 tag |
| REVE | NeurIPS (2025) | 92 datasets, 24,274 subjects | 61,415 | S 12M, B 69M, L 408M | MAE, L1 reconstruction | 200 Hz / 1 s (0.1 s overlap) | 3D coordinates (name→position bank) | Session z-score, clip 15 SD | Downstream recordings removed | HF (not gated when checked) | MIT / REVE Responsible Use Licence v1.0 |
| LUNA | NeurIPS (2025) | TUEG + Siena | ~21,900 | B 7M, L 43M, H 311M | Masked patch reconstruction + query loss | 256 Hz / 40 samples | 3D coordinates | Per-channel z-score | Downstream subjects excluded; TUAR/TUSL random splits | HF | Apache-2.0 / **CC BY-ND 4.0** |
| CodeBrain | ICLR (2026) | TUEG (CBraMod pipeline) | ~9,246 | 15.17M backbone | Masked prediction of dual (time/freq) VQ codes | 200 Hz / 1 s | 19 ch (new montages: unverified) | ÷100 (100 µV units) | Subsets; exclusion variant in appendix | HF | Apache-2.0 / apache-2.0 |
| CSBrain | NeurIPS (2025, spotlight) | TUEG (CBraMod pipeline) | >9,000 | ~4.9M (derived) | Masked autoencoding | 200 Hz; 30 s | 19 ch grouped by brain region | 100 µV units | Subsets; **no exclusion stated** | Google Drive | **None stated** / none stated |
| EEG-DINO | MICCAI (2025) | TUEG (CBraMod pipeline) | >9,000 | S 4.6M, M 33M, L 201M | Hierarchical self-distillation (DINO) | 200 Hz / 1 s; 30 s | 19 ch; decoupled spatial/temporal positional embeddings | unverified ("following CBraMod") | Subsets; **no exclusion stated** | HF | **None stated** / none stated |

**Non-deep baselines (field 8):** none of the ten papers compares against a non-deep baseline such as CSP+LDA, Riemannian methods, band-power + logistic regression, or SVM. BENDR is the only one to mention, in its background section, that a linear classifier on hand-crafted features won in prior self-supervised sleep work. CSBrain lists classical pipelines in its related work without testing them.

**Downstream task types:**

| Model | Research-type tasks | Sleep (clinical-ish) | Clinical tasks |
|---|---|---|---|
| BENDR | MI ×2, ERN, P300 | Sleep-EDF | none |
| BIOT | none | none | CHB-MIT, IIIC, TUAB, TUEV |
| LaBraM | SEED-V, MoBI (appendix only) | none | TUAB, TUEV |
| EEGPT | MI ×2, ERN, P300 | Sleep-EDFx | TUAB, TUEV |
| CBraMod | 7 tasks | ISRUC | CHB-MIT, Mumtaz, TUAB, TUEV |
| REVE | 5 tasks | HMC, ISRUC | Mumtaz, TUAB, TUEV |
| LUNA | SEED-V only | none | TUAB, TUAR, TUSL |
| CodeBrain | 5 tasks | ISRUC | CHB-MIT, TUAB, TUEV |
| CSBrain | 8 tasks | ISRUC, HMC | CHB-MIT, Siena, Mumtaz, TUAB, TUEV, TUSL |
| EEG-DINO | SEED-V | none | TUAB, TUEV |
