# Literature: deep learning for EEG and EEG foundation models (verified 2026-12-17)

Conventions
- "Verified from" says what was actually read: **abstract** (abstract page, PubMed record), **full text** (HTML or PDF body), or **full text (partial)** (only some sections or tables read).
- Numbers are given as the paper writes them. Where two versions of a paper disagree, both are listed.
- Task labels: **[R]** = research-type task (motor imagery/execution, ERP/P300, ErrP, SSVEP, emotion, workload, vigilance, visual/cognitive decoding). **[C]** = clinical (abnormal EEG, seizure, events, sleep staging, dementia, psychiatric).
- Many items in section C are **arXiv preprints that have not been peer reviewed**. The venue line says so.

---

## A. Supervised deep learning for EEG: foundational references

### A1. Schirrmeister et al. 2017: ShallowConvNet / Deep4 (braindecode)
- **Citation:** Schirrmeister RT, Springenberg JT, Fiederer LDJ, Glasstetter M, Eggensperger K, Tangermann M, Hutter F, Burgard W, Ball T. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping* 38(11):5391–5420. doi:10.1002/hbm.23730. PMID 28782865, PMC5655781. arXiv:1703.05051.
- **URL:** https://doi.org/10.1002/hbm.23730 ; https://pubmed.ncbi.nlm.nih.gov/28782865/
- **Tasks:** decoding imagined or executed movements from raw EEG [R].
- **Finding:** With batch normalization, exponential linear units and cropped training, deep ConvNets reached "at least as good performance as" filter bank CSP: mean decoding accuracies **82.1% FBCSP vs 84.0% deep ConvNets**. Visualizations showed the ConvNets used spectral power changes in the alpha, beta and high-gamma bands.
- **Takeaway:** the networks *matched or slightly beat* FBCSP. They did not clearly outperform it.
- **Verified from:** abstract (PubMed).

### A2. Lawhern et al. 2018: EEGNet
- **Citation:** Lawhern VJ, Solon AJ, Waytowich NR, Gordon SM, Hung CP, Lance BJ. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering* 15(5):056013. doi:10.1088/1741-2552/aace8c. PMID 29932424. arXiv:1611.08024.
- **URL:** https://doi.org/10.1088/1741-2552/aace8c
- **Tasks:** P300 visual evoked potentials, error-related negativity (ERN), movement-related cortical potentials (MRCP) and sensorimotor rhythms (SMR), all [R]. Within-subject and cross-subject.
- **Finding:** EEGNet "generalizes across paradigms better than, and achieves comparably high performance to, the reference algorithms when only limited training data is available." It is a compact network built from depthwise and separable convolutions. Three ways of visualizing the learned features are shown.
- **Takeaway:** the claim is *comparable* accuracy with *better cross-paradigm generality*, not superiority.
- **Verified from:** abstract (PubMed).

### A3. Roy et al. 2019: systematic review of deep learning for EEG
- **Citation:** Roy Y, Banville H, Albuquerque I, Gramfort A, Falk TH, Faubert J. (2019). Deep learning-based electroencephalography analysis: a systematic review. *Journal of Neural Engineering* 16(5):051001. doi:10.1088/1741-2552/ab260c. PMID 31151119. arXiv:1901.05498.
- **URL:** https://doi.org/10.1088/1741-2552/ab260c ; https://arxiv.org/abs/1901.05498
- **Scope:** **154 papers** in the published version (the arXiv v2 abstract says **156**), January 2010 to July 2018. Domains: epilepsy, sleep, BCI, and cognitive and affective monitoring.
- **Findings:**
  - "the median gain in accuracy of DL approaches over traditional baselines was **5.4%** across all relevant studies." The figure is from the arXiv abstract; the PubMed abstract renders it as an unrendered formula.
  - About 40% of studies used CNNs and 14% used RNNs (arXiv abstract).
  - More than half used public data, and there was a shift from intra-subject to inter-subject designs.
  - "a majority of papers would be hard or impossible to reproduce given the unavailability of their data and code."
- **Verified from:** abstract (PubMed and arXiv).

### A4. Craik et al. 2019: review (secondary)
- **Citation:** Craik A, He Y, Contreras-Vidal JL. (2019). Deep learning for electroencephalogram (EEG) classification tasks: a review. *Journal of Neural Engineering* 16(3):031001. doi:10.1088/1741-2552/ab0ab5. PMID 30808014.
- **URL:** https://doi.org/10.1088/1741-2552/ab0ab5
- **Scope:** **90 studies** from Web of Science and PubMed. Task groups: emotion recognition, motor imagery, mental workload, seizure detection, ERP detection and sleep scoring.
- **Finding:** CNNs, RNNs and deep belief networks outperformed stacked autoencoders and MLPs. The review gives hyperparameter recommendations but no pooled effect size versus classical methods.
- **Relevance:** lower than Roy et al. Useful for its task taxonomy only.
- **Verified from:** abstract (PubMed).

### A5. Jayaram & Barachant 2018: MOABB
- **Citation:** Jayaram V, Barachant A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering* 15(6):066011. doi:10.1088/1741-2552/aadea0. PMID 30177583.
- **URL:** https://doi.org/10.1088/1741-2552/aadea0
- **Scope:** 12 open datasets, more than 250 subjects [R: BCI paradigms].
- **Finding:** "even for the best methods, there are datasets which do not show significant improvements," and "many previously validated methods do not generalize well outside the datasets they were tested on." Algorithms validated on a single dataset "are not representative."
- **Note:** the abstract does not include a deep-learning comparison.
- **Verified from:** abstract (PubMed).

### A6. Chevallier et al. 2024: MOABB reproducibility benchmark (deep learning vs Riemannian)
- **Citation:** Chevallier S, Carrara I, Aristimunha B, Guetschel P, Sedlar S, Lopes B, Velut S, Khazem S, Moreau T. (2024). The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. **arXiv preprint** arXiv:2404.15319 (v1, 3 Apr 2024; HAL hal-04537061).
  - The comments say it was submitted to J. Neural Eng. **Journal publication: unverified.** No journal DOI was found.
- **URL:** https://arxiv.org/abs/2404.15319
- **Scope:** 30 pipelines (11 raw-signal, 13 Riemannian, 6 deep learning) on 36 public datasets: 14 motor imagery, 15 P300 and 7 SSVEP, all [R]. Each dataset has 10–100 subjects. Statistics are a meta-analysis (Stouffer's Z).
- **Findings:**
  - Abstract: Riemannian approaches based on spatial covariance matrices performed best. Deep learning needs large data volumes to be competitive.
  - Section 5.1: Riemannian pipelines "consistently" outperform deep learning and raw pipelines. The authors note that deep learning hyperparameters were not tuned per dataset and no data augmentation was used.
  - Sections 5.3–5.4: deep learning generally needed **more than 150 trials per class** for satisfactory performance. The stronger group (ShallowConvNet, EEGNet-8.2, DeepConvNet) needed about 50.
  - Section 5.4: Riemannian and raw pipelines did well on right-hand vs feet motor imagery with fewer than 50 trials.
  - Section 5.5: ACM+TS+SVM was consistently near the top of the rankings.
- **Not read:** the per-dataset numbers in Appendix D.
- **Verified from:** abstract plus full text (partial: sections 5.1–5.5 of the HTML v1).

---

## B. Evaluation pitfalls for deep learning on EEG

### B1. Brookshire et al. 2024: data leakage from segment-based splits
- **Citation:** Brookshire G, Kasper J, Blauch NM, Wu YC, Glatt R, Merrill DA, Gerrol S, Yoder KJ, Quirk C, Lucero C. (2024). Data leakage in deep learning studies of translational EEG. *Frontiers in Neuroscience* 18:1373515. doi:10.3389/fnins.2024.1373515. PMC11099244.
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11099244/
- **Tasks:** Alzheimer's disease and seizure detection [C]. The lesson applies to any task where one person contributes many segments.
- **Size of the inflation:**
  - Alzheimer's CNN: segment-based holdout gave **99.8% (99.1–100.0%)**. Subject-based holdout dropped to **53.0% (43.1–64.8%)**.
  - Seizure CNN: **79.1% (78.8–79.4%)** segment-based vs **65.1% (61.3–69.1%)** subject-based.
- **Literature review:** of 63 relevant papers, "only 17 (27.0%) unambiguously avoided this type of data leakage."
- **Verified from:** full text (partial: results and review section).

### B2. Li et al. 2021: block design artefact (critique of the Spampinato "ImageNet-EEG" work)
- **Citation:** Li R, Johansen JS, Ahmed H, Ilyevsky TV, Wilbur RB, Bharadwaj HM, Siskind JM. (2021). The perils and pitfalls of block design for EEG classification experiments. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 43(1):316–333. doi:10.1109/TPAMI.2020.2973153.
  - The volume, pages and DOI come from the dblp and IEEE DataPort records found in search. The paper itself was read from the author manuscript on NSF PAR.
- **URL:** https://par.nsf.gov/servlets/purl/10284053
- **Task:** 40-class visual object decoding from ImageNet images [R].
- **Findings:**
  - When all stimuli of one class are shown in a single block, the classifiers pick up block-level temporal correlations (DC and very-low-frequency drift) rather than responses to the stimuli.
  - With a rapid-event design (classes randomly intermixed), accuracy "drops to chance" for all classifiers.
  - With splits in which test trials come from blocks not used in training, accuracy also drops to chance.
  - When the original code was rerun on the original data after high-pass filtering, accuracy fell from **93%** to **32.4% (14 Hz), 29.8% (10 Hz) and 29.7% (5 Hz)**.
  - The authors also screened 122 EEG classification papers and say "a significant fraction" are problematic in the same way.
- **Dispute:** Palazzo et al. (arXiv:2012.03849, preprint) reply that the claim is "drastically overstated." They report about 50% accuracy on 40 classes with newer methods, but also find near-chance accuracy under their own rapid design.
- **Verified from:** full text (author manuscript, sections 1–3.7); rebuttal from its abstract.

### B3. General: leakage and reproducibility in ML-based science
- **Citation:** Kapoor S, Narayanan A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804. doi:10.1016/j.patter.2023.100804. arXiv:2207.07048.
- **Finding:** the authors propose a taxonomy of 8 leakage types.
  - arXiv abstract: errors in **17 fields affecting 329 papers**.
  - A search summary of the published version gives "at least 294 papers"; I did not read the published abstract myself, so the published figure is **unverified**.
- **Relevance:** general background, not EEG-specific.
- **Verified from:** abstract (arXiv). The journal details come from search results (PMC10499856).

### B4. Reporting and reproducibility in deep-learning EEG studies
- See A3: a majority of the papers Roy et al. reviewed would be hard or impossible to reproduce.
- See A5: MOABB found that single-dataset validation does not generalize.
- See C10 for the reporting practices proposed specifically for foundation-model studies.

---

## C. EEG foundation models: independent evaluations and critiques

### Independent benchmarks

#### C1. EEG-FM-Bench (exists; ICML 2026)
- **Citation:** Xiong W, Li J, Li J, Zhu K, Jiang C. (2025/2026). EEG-FM-Bench: A Comprehensive Benchmark for the Systematic Evaluation and Diagnostic Analyses of EEG Foundation Models. arXiv:2508.17742 (v3, 15 Jun 2026). The arXiv comments say "accepted by ICML 2026"; search results also list it at PMLR vol. 306.
- **URL:** https://arxiv.org/abs/2508.17742
- **Datasets:** 14 datasets across 10 paradigms.
  - [R]: motor imagery (PhysioMI, Mimul-11, BCIC-2a), emotion (SEED, SEED-V, SEED-VII), workload, visual target detection (Things-EEG-2).
  - [C]: Siena, TUAB, TUEV, TUSL, ADFTD, HMC sleep.
- **Models:** BENDR, BIOT, LaBraM, EEGPT, CBraMod, CSBrain and REVE, plus the general time-series models Mantis and Moment. The baseline is the *same architectures trained from scratch*; there is no EEGNet-type baseline.
- **Findings:**
  - "Frozen-backbone transfer exhibits a substantial generalization gap."
  - Pre-training "generally outperforms training from scratch," but "the gap ... can be narrow in selected cases."
  - Multi-task training often acts as a regularizer, though negative transfer occurs.
  - Gradient conflicts between reconstruction objectives and downstream tasks limit how efficient pretraining is.
  - "model or data scale alone does not fully explain transfer performance."
  - Model–dataset pairs with pretraining overlap (LaBraM on SEED; EEGPT on SEED and PhysioMI) were excluded from the averages.
- **Numbers:** the frozen vs fine-tuned values appear only in figures and were not extracted.
- **Verified from:** abstract plus full text (partial, first ~100k characters of HTML v3).

#### C2. AdaBrain-Bench (exists; arXiv preprint)
- **Citation:** Wu J, Ren Z, Wang J, Zhu P, Song Y, Liu M, Zheng Q, Bai L, Ouyang W, Song C. (2025). AdaBrain-Bench: Benchmarking Brain Foundation Models for Brain-Computer Interface Applications. **arXiv preprint** arXiv:2507.09882 (v2, 5 Aug 2025).
- **URL:** https://arxiv.org/abs/2507.09882
- **Tasks:**
  - [R]: emotion (SEED, SEED-IV), workload (EEGMAT), vigilance (SEED-VIG), motor imagery (BCI-IV-2a, SHU), visual decoding (Things-EEG).
  - [C]: anomaly detection (TUEV, TUAB, Siena), sleep (HMC, SHHS, Sleep-EDF).
  - No ERP/P300 or SSVEP tasks.
- **Models:** foundation models BIOT, EEGPT, LaBraM and CBraMod, against EEGNet, LDMA, ST-Tran and Conformer. Metric is balanced accuracy; cross-subject, multi-subject and few-shot settings.
- **Findings:**
  - "foundation models consistently outperform traditional baselines trained from scratch ... on most of datasets."
  - On clinical monitoring, they "perform comparable or even worse than traditional models."
  - Cross-subject motor imagery: BCI-IV-2a LaBraM 54.98% vs EEGNet 47.83%; SHU CBraMod 59.21% vs EEGNet 56.48%.
  - Cross-subject emotion: SEED LaBraM 55.78% vs LDMA 53.34%.
  - Linear probing "remains a challenging setting." The current models "are not prepared for direct generalization with frozen representations."
  - Few-shot performance "consistently lags behind the full-data performance by a significant margin."
- **Caveat:** the paper's own Table 7 shows pretraining corpora overlapping with test sets (BIOT on TUAB and TUEV; CBraMod on TUH subsets; LaBraM on the SEED series; EEGPT on SEED). The text does not discuss this.
- **Verified from:** abstract plus full text (partial, HTML v2).

#### C3. EEG-Bench (exists; NeurIPS 2025 workshop)
- **Citation:** Kastrati A, Bürki J, Lauer J, Xuan C, Iaquinto R, Wattenhofer R. (2025). EEG-Bench: A Benchmark for EEG Foundation Models in Clinical Applications. arXiv:2512.08959. Venue: Foundation Models for the Brain and Body workshop (BrainBodyFM@NeurIPS 2025).
- **URL:** https://arxiv.org/abs/2512.08959
- **Tasks:** 11 tasks on 14 datasets, all [C]: abnormal EEG, epilepsy, Parkinson's, OCD, mTBI, schizophrenia, artifacts, sleep, seizure. Strict cross-subject evaluation.
- **Models:** BENDR, Neuro-GPT and LaBraM against LDA and SVM on handcrafted "Brainfeatures".
- **Findings:** "simpler models often remain competitive, particularly under clinical distribution shifts." Balanced accuracy examples:
  - Abnormal: LaBraM 0.838 vs SVM 0.722.
  - mTBI: LDA 0.813 beat all foundation models (best FM: LaBraM 0.740).
  - Schizophrenia: SVM 0.679 vs ≤0.545 for the foundation models.
  - Sleep stages: SVM 0.652 and LDA 0.671 vs foundation models 0.166–0.192.
- **Verified from:** abstract plus full text (Table 3).

#### C4. Brain4FMs (exists; arXiv preprint)
- **Citation:** Shen F, Yang E, Li J, Hong J, Pan X, Yuan Z, Li M, Yang Y. (2026). Brain4FMs: A Benchmark of Foundation Models for Electrical Brain Signal. **arXiv preprint** arXiv:2602.11558 (v2, 4 Sep 2026).
- **URL:** https://arxiv.org/abs/2602.11558
- **Scope:** 17 models and 21 datasets, EEG and iEEG, cross-subject.
  - [C]: clinical diagnosis, sleep.
  - [R]: "communication" (motor imagery, motor execution, workload) and affective computing.
- **Findings:**
  - "no single BFM consistently dominating all evaluation scenarios."
  - Foundation models surpassed task-specific supervised references on most clinical tasks.
  - On emotion, cross-subject concept decoding and visual classification, the BCI-tailored supervised baseline MSCARNet "outperforms most BFMs."
  - Foundation models did better on motor-related tasks.
  - Pairs with possible overlap (e.g. NeuroLM and LaBraM on SEED-IV) were excluded from the main analyses.
- **Verified from:** abstract plus full text (partial, PDF text sections on task performance and overlap).

#### C5. NeuralBench / NeuralBench-EEG v1.0 (arXiv white paper)
- **Citation:** Banville H, d'Ascoli S, Dahan S, Rapin J, Careil M, Benchetrit Y, Lévy J, Panchavati S, Ratouchniak A, Zhang M, Cascardi E, Begany K, Brooks T, King J-R. (2026). NeuralBench: A Unifying Framework to Benchmark NeuroAI Models. **arXiv preprint** arXiv:2605.08495 (v1, 8 May 2026).
- **URL:** https://arxiv.org/abs/2605.08495
- **Scope:** 36 EEG tasks, 94 datasets, 9,478 subjects, 13,603 hours. 14 architectures: 8 task-specific and 6 foundation models. All foundation models were fully fine-tuned; there was no linear probing.
- **Findings:**
  - "current foundation models only marginally outperform task-specific models."
  - Top overall were REVE, LaBraM and LUNA. CTNet (about 150K parameters vs 69.2M for REVE) took third place in the full ranking.
  - Foundation models stand out on cognitive decoding (sentence, speech, video) [R].
  - They do not always win on evoked responses [R] or clinical tasks [C].
  - Cross-subject motor imagery, P300 and N2pc were "close to dummy level" [R].
  - For SSVEP, a handcrafted (covariance) baseline beat most models on some datasets.
  - The authors "did not notice a clear trend suggesting pretraining 'leakage' improves downstream performance."
- **Verified from:** abstract plus full text (partial, first ~100k characters of HTML).

#### C6. EEG-FM-Compass (National Science Review 2026)
- **Citation:** Liu D, Chen Y, Chen Z, Cui Z, Wen Y, An J, Luo J, Wu D. (2026). EEG-FM-Compass: Progress, Benchmarking, and Future Directions for EEG Foundation Models. *National Science Review* (2026; journal-ref on arXiv). arXiv:2601.17883 (v3). The journal DOI was not retrieved.
- **URL:** https://arxiv.org/abs/2601.17883
- **Scope:** reviews 55 models and benchmarks 12 open foundation models against 8 specialist baselines (1 classical ML, 4 CNN, 3 Transformer). 13 datasets across 9 paradigms, evaluated leave-one-subject-out and with within-subject few-shot calibration.
  - Datasets are mostly [R]: motor imagery (BNCI2014001, BNCI2014004, BNCI2015001), P300/RSVP (BNCI2014008, BNCI2014009), SSVEP (Nakanishi2015), emotion (SEED), workload (EEGMat), vigilance (SEED-VIG), Things-EEG2.
  - [C]: CHB-MIT, TUAB, Sleep-EDFx.
- **Findings:**
  - "linear probing is frequently insufficient." Full fine-tuning beat linear probing significantly for **9 of 12** models; EEGPT was the only model where linear probing was significantly better.
  - "specialist models trained from scratch remain competitive." Among the top five models in the top-1 and top-3 counts, **four were specialist models**. **EEGNet (~2K parameters) had the most top-1 placements.**
  - EEGPT costs about 361 GFLOPs per forward pass vs 0.35 for EEGNet.
  - Larger models did not generalize better.
  - A leakage-aware ranking, which drops each model's pretraining datasets, kept the same top models.
- **Caveat:** the PDF text extraction was two-column garbled around the specialist comparison. The qualitative statements match the abstract.
- **Verified from:** abstract plus full text (partial, PDF text).

#### C7. EEG-Arena: "Benchmarking EEG Foundation Models at Scale" (arXiv preprint; the most positive benchmark)
- **Citation:** Chen Z, Peng S, Qin C, Liu R, Yang R, Tan KC, Wu J. (2026). Benchmarking EEG Foundation Models at Scale: Lessons from 20,000 Evaluations. **arXiv preprint** arXiv:2609.32743 (v1, 26 Sep 2026).
- **URL:** https://arxiv.org/abs/2609.32743
- **Scope:** 30 foundation models and 25 supervised baselines, 57 tasks from 23 datasets, 7 paradigms including motor imagery, cognitive/workload, emotion and sleep, plus P300 and SSVEP tasks. More than 20,000 evaluations under 5 protocols.
- **Findings:**
  - Foundation models "outperform strong task-specific supervised baselines on most tasks, especially in non-bipolar settings."
  - Pretraining helps compared with architecture-matched training from scratch, and the gains grow with the amount of labeled data.
  - Parameter count does not predict performance.
  - Results were excluded when a model's pretraining data overlapped with the downstream dataset.
- **Note:** this is a counterweight to C6 and C10.
- **Verified from:** abstract plus full text (partial, PDF text for protocol and RQ1).

#### C8. OmniEEG-Bench (arXiv preprint)
- **Citation:** Lu Z, Li Z, Shen X, Lou K, Xin Y, Chen X, Wang S, Chen X, Fan J, Huang C, Xu X, Hou Z, Wei C, Liu Q. (2026). OmniEEG-Bench: A Standardized Evaluation Benchmark for EEG Foundation Models. **arXiv preprint** arXiv:2606.00815.
- **URL:** https://arxiv.org/abs/2606.00815
- **Scope:** 54 datasets in 6 task families, many [R] (cognition/emotion, motor/interaction including ErrP), and 10 foundation models compared with EEGConformer and EEGNet.
- **Findings:**
  - With full fine-tuning, 7 of 10 foundation models beat EEGConformer on average rank.
  - With linear probing, only 5 did: "the advantage of foundation models diminishes significantly," and frozen representations "remain substantially limited for direct transfer."
  - Pretraining data diversity and model size are associated with better ranks.
- **Caveat:** the paper's Appendix E contradicts Section 4.1 on the top three models. The handling of overlap is not fully clear.
- **Verified from:** abstract plus full text (partial).

### Papers testing whether pretraining helps, against simple and supervised baselines

#### C9. Lee et al. 2025 (ICML): "Are Large Brainwave Foundation Models Capable Yet?"
- **Citation:** Lee N, Barmpas K, Panagakis Y, Adamos D, Laskaris N, Zafeiriou S. (2025). Are Large Brainwave Foundation Models Capable Yet? Insights from Fine-tuning. *Proceedings of the 42nd International Conference on Machine Learning*, PMLR 267:32878–32888. arXiv:2507.01196.
- **URL:** https://proceedings.mlr.press/v267/lee25a.html
- **Tasks:** High-Gamma motor [R], Korea University ERP [R], working memory [R], Sleep-EDF [C], eyes open/closed. 10-fold subject-independent cross-validation.
- **Models:** LaBraM and NeuroGPT against EEGNet and EEG-Inception.
- **Findings:**
  - Gains are "only marginal": **0.5%** in the PMLR abstract and **0.9%–1.2%** in the arXiv v1 abstract.
  - Mean accuracy: EEGNet 0.731 (2,394 parameters), LaBraM 0.742 (5,854,288 parameters), NeuroGPT encoder 0.745.
  - EEGNet beat LaBraM on motor imagery (0.657 vs 0.614).
- **Related:** a companion ICLR 2025 workshop paper (SCSL) reports similar results.
- **Verified from:** abstract (both versions) plus full text (Table 1).

#### C10. Jeon et al. 2026: Controlled evaluation (random-init twin, band-power, validation-selected probes)
- **Citation:** Jeon M, Cho S, Suh JY. (2026). Controlled Evaluation of EEG Foundation Models: Random Initialisation, Band-Power and Validation-Selected Probes. **arXiv preprint** arXiv:2610.32067.
- **URL:** https://arxiv.org/abs/2610.32067
- **Models:** LaBraM, CBraMod, EEGPT, LUNA and LuMamba, plus one in-house model.
- **Tasks:**
  - [C]: APAVA, TUSL, TUAB, ISRUC sleep.
  - [R]: BCI IV 2a, Lee2019 MI, BNCI2014-009 P300, FACED emotion.
- **Findings:**
  - Choosing the probed layer by test score inflates the peak by an average of **+0.034**.
  - With validation-selected layers, random initialisation "matched or beat pretraining for half of the models on sleep and emotion."
  - "No model beat a five-band log-power baseline on emotion or motor imagery."
  - After full fine-tuning, "only 5 of 30 model–benchmark pairs gained beyond twice their seed spread." There was one clear loss of −0.290 AUROC.
  - The paper notes that five of the six models' pretraining corpora contain TUH-derived recordings, so TUAB and TUSL "may therefore have been seen in pretraining."
  - It proposes four reporting practices: matched random-init and band-power controls, validation-selected layers, seed reporting, and treating shared-protocol numbers as a floor.
- **Verified from:** abstract plus full text (nearly complete HTML).

#### C11. Maye-Lasserre et al. 2026: "Promises & Perils of EEG Foundation Models: On the Role of Pretraining"
- **Citation:** Maye-Lasserre T, Nguyen V-T, Simidjievski N. (2026). Promises & Perils of EEG Foundation Models: On the Role of Pretraining. **arXiv preprint** arXiv:2611.37346.
- **URL:** https://arxiv.org/abs/2611.37346
- **Scope:** 23 published encoder configurations, 34 datasets, frozen encoders compared with randomly initialized copies.
- **Findings (gain from pretraining, Cohen's κ):**
  - Sleep **+0.162** [C], clinical **+0.105** [C], SSVEP **+0.055**, motor imagery **+0.029**, ERP **−0.002** [R].
  - Adding handcrafted spectral and covariance features to the classifier shrank the mean gain from **0.070 to 0.002 κ**.
  - For comparison, supervised EEGNetv4 reached κ 0.41 on motor imagery vs 0.10 for pretrained frozen encoders, and 0.26 on ERP vs 0.02.
  - Conclusion: "good reconstruction ... does not assure" useful motor-imagery or ERP representations.
- **Verified from:** abstract plus full text (partial).

#### C12. EEG-FM-Audit (arXiv preprint)
- **Citation:** Wang X, Yang Y, Coyle D. (2026). EEG-FM-Audit: A Systematic Evaluation and Analysis Pipeline for EEG Foundation Models. **arXiv preprint** arXiv:2605.26910 (v2).
- **URL:** https://arxiv.org/abs/2605.26910
- **Scope:** 4 foundation models and 5 supervised models on 4 datasets, with per-model hyperparameter optimization.
- **Findings:**
  - Well-tuned supervised baselines "can match or sometimes outperform" tuned foundation models with far fewer parameters.
  - Pretraining is essential for data-scarce tasks.
  - A search snippet says foundation models win on the large TUAB and TUEV datasets and supervised models match them on small ones. **That snippet is not verified from the paper.**
- **Verified from:** abstract only.

#### C13. Negative-control protocol, clinical (single-author preprint; lower weight)
- **Citation:** Zare M. (2026). A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing. **arXiv preprint** arXiv:2607.24519 (v4).
- **URL:** https://arxiv.org/abs/2607.24519
- **Tasks:** all [C].
- **Findings:**
  - CAUEEG dementia classification: classical features 0.734 macro-AUROC vs BIOT 0.677, CBraMod 0.669, REVE 0.568. A fully random encoder scored 0.667 vs pretrained REVE 0.570.
  - All five encoders decoded *dataset identity* at 1.000.
- **Verified from:** abstract only.

### Overlap between pretraining corpora (TUH EEG / TUEG) and test sets (TUAB / TUEV)

#### C14. Primary evidence
- **CBraMod** (Wang J et al., *ICLR 2025*; arXiv:2412.07236; ICLR venue confirmed from the iclr.cc listing via search)
  - Pretrained on TUEG: 69,652 recordings, 14,987 subjects, about 27,062 hours raw and more than 9,000 hours after cleaning.
  - Appendix E.7/E.8 re-pretrained the model without TUEV or TUAB because they "are subsets of TUEG."
  - TUEV balanced accuracy: 0.6659 (TUEV excluded) vs 0.6671 (full). TUAB balanced accuracy: 0.8249 vs 0.8289.
  - Read on its own, this suggests a small effect *for this model*.
  - Verified from: full text (appendix).
- **LaBraM** (Jiang W-B, Zhao L-M, Lu B-L, *ICLR 2024*; arXiv:2405.18765)
  - About 2,500 hours from about 20 datasets.
  - States "the four downstream datasets are excluded from the pre-training datasets" and "the recordings of TUAB and TUEV are disjoint from recordings of pre-training datasets."
  - Other TUEG subsets (TUAR, TUSL, etc.) are in the pretraining set, and **subject-level** overlap is not addressed.
  - Verified from: abstract plus full text (partial).
- **Other papers:**
  - C10 explicitly flags TUAB and TUSL as possibly seen in pretraining.
  - C2's own tables show the overlap without discussing it.
  - C6 and C7 run leakage-aware rankings or exclusions; C5 reports no clear leakage benefit.
  - The JNE critical review (C15) notes that some foundation-model evaluations "were in-distribution."

### Reviews and surveys (pick 1–3)

#### C15. Kuruppu et al. 2026: critical review (recommended primary review)
- **Citation:** Kuruppu G, Wagh N, Kremen V, Varatharajah Y. (2026). EEG foundation models: a critical review of current progress and future directions. *Journal of Neural Engineering* 23(2):021001. doi:10.1088/1741-2552/ae4455. arXiv:2507.11783.
- **URL:** https://iopscience.iop.org/article/10.1088/1741-2552/ae4455
- **Scope:** 10 early foundation models, January 2021 to September 2024.
- **Findings:**
  - Most use transformers and masked reconstruction.
  - Evaluations are "heterogeneous and limited."
  - Linear probing was rarely reported and "relatively worse" where it was. For BrainBERT, linear-probed performance matched randomly initialized supervised networks on most tasks.
  - Recommends identical subject-level splits, temporal splits, and out-of-distribution evaluation.
- **Verified from:** abstract plus full text (partial).

#### C16. Portmann & Morishima 2026: systematic review (arXiv preprint)
- **Citation:** Portmann H, Morishima Y. (2026). Systematic review of self-supervised foundation models for brain network representation using electroencephalography. **arXiv preprint** arXiv:2602.03269.
- **URL:** https://arxiv.org/abs/2602.03269
- **Scope:** 19 studies, with searches through 21 July 2025.
- **Findings:** most studies "relied heavily on the Temple University EEG corpus." Benchmarks are not standardized, and "a generalizable EEG foundation model does not yet exist."
- **Verified from:** abstract.

#### C17. Zhou et al. 2025: broad survey (brain foundation models)
- **Citation:** Zhou X, Liu C, Chen Z, Wang K, Ding Y, Jia Z, Wen Q. (2025). Brain Foundation Models: A Survey on Advancements in Neural Signal Processing and Brain Discovery. arXiv:2503.00580. The arXiv comment says *IEEE Signal Processing Magazine*; the published version and DOI are **unverified**.
- **Content:** definitions and a framework for brain foundation models, not an evaluation.
- **Verified from:** abstract.

### Not verified or not found
- "30 of 206 TUSZ subjects in TUEG": appeared in a search summary; no primary source was found.
- Per-dataset numbers for EEG-FM-Bench (in figures only), for MOABB 2024 Appendix D (not read), and for EEG-FM-Compass tables (garbled extraction).
- Journal publication of Chevallier et al. 2024; DOIs for EEG-FM-Compass (NSR) and the Zhou et al. survey.
