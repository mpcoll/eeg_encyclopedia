# EEG Encyclopedia — Project Plan

An interactive website explaining every step of an EEG study, from signal origins to
reporting, with a strong focus on **analysis** and on **choosing between methods**.

## Scope decisions

| Decision | Choice | Consequence |
|---|---|---|
| Audience | Graduate students and researchers who use EEG | Foundations are a refresher, not an intro course. Math is shown (collapsible) and every page focuses on the *decisions* a researcher must make. |
| Core theme | **Choices and trade-offs between methods** | No method is presented alone: every analysis step shows the alternatives, their assumptions, and when each one wins or fails (see section 3). |
| Language | English only (for now) | No i18n framework. Content lives in Markdown files, never hard-coded in components, so translation stays possible later. |
| Toolbox | MNE-Python first | Code examples, downloadable notebooks and demo data generation all use MNE. The code-tab component is built so EEGLAB/FieldTrip tabs can be added later. |
| Visibility | Public | Free hosting on GitHub Pages. Repo goes public when the first deploy is set up. |
| License | Code under MIT, written content under CC BY 4.0 | See `LICENSE` and `LICENSE-CONTENT`. |

---

## 1. Site architecture

- **Homepage = interactive pipeline map.** A clickable flowchart
  *Design → Record → Preprocess → Analyze (sensor space) → Statistics → Report*, with
  **Source localization** as a branch off preprocessing that rejoins at analysis and
  statistics. Each node opens its section.
- **Learning paths** (curated page sequences):
  - *EEG refresher* — Foundations in one sitting
  - *My first ERP study* — design → preprocessing → ERP measurement → stats
  - *Oscillations & time-frequency* — spectral → TF → connectivity → stats
  - *Going to source space* — forward model → inverse methods → comparison → source stats
  - *Choosing methods* — the comparison pages and decision guides, in pipeline order
  - *Reviewing an EEG paper* — pitfalls and reporting checklists
- **Global features:** full-text search, glossary hover cards, light/dark mode,
  per-page citations, "previous / next step in the pipeline" navigation.

---

## 2. Content sections

### 0. Foundations (refresher)
- Neural origins: pyramidal neurons, dipoles, volume conduction
- What EEG can and cannot see (spatial vs temporal resolution; EEG vs MEG vs fMRI)
- Signal basics: sampling, Nyquist, aliasing, quantization, dynamic range
- Fourier intuition: every signal is a sum of sinusoids
- Evoked vs induced vs ongoing activity

### 1. Experimental design & recording
- Designing for EEG: trial counts, ISI jitter, counterbalancing, motor/ocular confounds
- Hardware: wet/dry/active electrodes, amplifiers, impedance, ground vs reference
- Montages: 10-20 / 10-10, high-density systems (and what density means for source localization)
- Triggers and timing: latency verification, photodiodes, event codes
- Electrode position digitization
- Data formats and EEG-BIDS

### 2. Preprocessing
- Import, channel locations, inspecting raw data
- Filtering: high-pass, low-pass, notch; FIR vs IIR; causal vs zero-phase; filter artifacts on ERPs
- Resampling and anti-aliasing
- Re-referencing: average, linked mastoids, REST, CSD/surface Laplacian
- Bad channels: detection and interpolation
- Artifact gallery: blinks, saccades, muscle, ECG, line noise, sweat, movement
- Artifact handling: ICA (+ ICLabel), ASR, regression, rejection
- Epoching, baseline correction, trial rejection
- Order of operations; automated pipelines (PREP, HAPPE, Autoreject)
- **Compare:** artifact strategies · reference schemes · filter designs

### 3. Sensor-space analysis
- **3a. ERPs** — averaging and SNR; component atlas (P1, N1, N170, MMN, P3, N400, ERN…);
  measurement (peak vs mean amplitude, fractional-area latency, jackknifing);
  difference waves; lateralized components (LRP, N2pc, CDA)
  — **Compare:** ERP measurement methods
- **3b. Spectral** — periodogram, Welch, multitaper; bands and individual alpha frequency;
  periodic vs aperiodic (specparam/FOOOF) (frontal asymmetry moved to drafts/small-studies, for a future Statistics page on small studies)
  — **Compare:** spectral estimators
- **3c. Time-frequency** — Morlet wavelets and the cycles trade-off, STFT, Hilbert,
  multitaper TF; baseline normalization (dB, %, z); evoked vs induced power; inter-trial coherence
  — **Compare:** TF decompositions · baseline normalizations
- **3d. Connectivity** — coherence, imaginary coherence, PLV, PLI/wPLI, amplitude
  envelope correlation; Granger/PDC; volume conduction pitfalls; graph metrics
  — **Compare:** connectivity metrics (sensitivity to volume conduction, bias with trial count, directedness)
- **3e. Cross-frequency coupling** — PAC methods and pitfalls
  — **Compare:** PAC estimators
- **3f. Regression approaches** — mass-univariate GLM, rERPs, overlap correction
  (Unfold), single-trial models (LIMO), temporal response functions (TRF) for continuous
  stimuli: forward/encoding and backward/decoding models (mTRF)
- **3g. Multivariate** — time-resolved decoding, temporal generalization, RSA,
  cross-validation pitfalls
  — **Compare:** classifiers and cross-validation schemes
- **3h. Other** — microstates, entropy/complexity measures

### 4. Source localization (dedicated module)

**4.1 The problem**
- Why go to source space, and when you shouldn't
- The inverse problem is ill-posed: infinitely many source configurations explain one scalp map
- Every inverse method = data + forward model + *assumptions* (priors). The assumptions
  are what distinguish the methods.

**4.2 Forward modeling**
- Head models: spherical, BEM, FEM; tissue conductivities (skull conductivity uncertainty)
- Individual MRI vs template anatomy (fsaverage); what you lose with a template
- Electrode positions: digitized vs template; coregistration and its errors
- Source space: cortical surface vs volume grid; fixed vs loose vs free orientation
- The leadfield (gain) matrix
- Noise covariance: estimation, regularization, choice of baseline

**4.3 Inverse methods** (one page each, same template)
- Dipole fitting: single/multiple equivalent current dipoles
- Minimum-norm family: MNE, depth-weighted MNE, dSPM, sLORETA, eLORETA
- Beamformers: LCMV (time domain), DICS (frequency domain)
- Sparse / Bayesian: MxNE, Gamma-MAP
- Scanning methods: MUSIC / RAP-MUSIC

**4.4 Comparing inverse methods** — centerpiece of the module
- Comparison matrix: assumptions, focal vs distributed sources, depth bias,
  localization bias, spatial resolution, handling of correlated sources,
  sensitivity to noise/regularization, sensitivity to forward-model error,
  computational cost, output units (current density vs statistic)
- Resolution analysis: resolution matrix, point-spread and cross-talk functions
- Evaluation metrics: peak localization error, spatial dispersion, ground-truth simulations
- How performance changes with electrode count (32 / 64 / 128 / 256), SNR, source depth,
  and template vs individual head models
- Known failure modes: beamformers with correlated sources, dipole fits with
  distributed activity, MNE's superficial bias, low-density EEG
- **Decision guide**: focal evoked response → dipole / sLORETA; distributed evoked → dSPM /
  eLORETA; oscillatory power → DICS / LCMV; sparse transient → MxNE; etc., with caveats

**4.5 Source-space analysis**
- ROIs and parcellations (atlases); extracting ROI time courses (mean, PCA, sign flip)
- Spectral and time-frequency analysis in source space
- Source-space connectivity and signal leakage (orthogonalization, symmetric correction)
- Group analysis: morphing to a template, source-space statistics
- What is defensible to claim from low-density EEG; reporting source analyses

### 5. Statistics
- The multiple comparisons problem (channels × time × frequency × sources)
- Cluster-based permutation (step-by-step), TFCE, FDR, Bonferroni, max-statistic
- Mixed-effects models on single trials
- Bayesian approaches
- Effect sizes, power, reliability (standardized measurement error)
- Researcher degrees of freedom and multiverse analysis
- **Compare:** multiple-comparison corrections (false-positive rate, power, and what
  each lets you claim — e.g. clusters don't localize effects in time)

### 6. Visualization, reporting & reproducibility
- Butterfly plots, topomaps, TF maps, source maps; colormap choices
- Reporting guidelines: COBIDAS-MEEG, ARTEM-IS
- Pre-registration, data and code sharing

### 7. Reference
- **Master method-comparison matrix** (all comparison tables in one place, filterable)
- Glossary
- Cheat sheets (e.g. recommended filter settings, inverse-method selection)
- Common pitfalls / FAQ
- Annotated bibliography
- Toolbox comparison

---

## 3. Choices and trade-offs: how they appear everywhere

Making method choice a first-class part of the site, at four levels:

1. **On every method page** — a *"Choosing this method"* block: assumptions, when it is
   the right choice, when it fails, what to use instead, and the key parameters with
   recommended defaults.
2. **A "Compare" page per analysis family** (marked **Compare** in section 2) — a
   comparison table plus a side-by-side demo running all methods on the *same data*.
3. **Interactive decision guides** — short question flows ("Is the effect phase-locked?",
   "How many electrodes?", "Do you have individual MRIs?") ending in a recommendation,
   alternatives, and the caveats that apply to your situation.
4. **Comparison arenas** — reusable demo component: one simulated (ground truth known) or
   real dataset, several methods side by side, shared sliders for the factors that drive
   the trade-off (SNR, trial count, electrode count, source depth…). Used for filters,
   artifact correction, spectral estimators, TF decompositions, connectivity metrics,
   inverse methods and multiple-comparison corrections.

---

## 4. Page template

Every method page follows the same structure:

1. **TL;DR** — 2–3 sentences
2. **Intuition** — plain-language explanation with a figure
3. **Interactive demo**
4. **The math** — collapsible, KaTeX
5. **A classic result** — a landmark or high-impact study using the method: design, findings,
   why it matters for the method, later critiques, and a simulated demo of the reported pattern
6. **Choosing this method** — assumptions, when to use, when it fails, alternatives
7. **Decisions you'll make** — parameters, recommended defaults, trade-offs, with citations
8. **Common pitfalls**
9. **MNE-Python code** — copyable snippet + downloadable/Colab notebook on open data
10. **How to report it** — suggested methods-section wording and what must be reported
11. **Key references** (DOIs verified against Crossref)
12. **Previous / next step in the pipeline**

Compare pages use a shorter template: comparison table → comparison arena → decision
guide → references.

---

## 5. Signature interactive demos

| Demo | What it teaches |
|---|---|
| Dipole → scalp simulator | Move a source, watch the topography; effect of reference choice |
| Signal builder | Add sines + noise, see the spectrum update live |
| Aliasing explorer | What undersampling does |
| Filter playground | Impulse response; how a 1 Hz high-pass distorts an ERP; FIR vs IIR |
| Averaging demo | SNR grows with √N trials |
| ICA unmixing | Separating a blink from brain signal |
| Wavelet cycles slider | Time vs frequency precision trade-off |
| Baseline normalization comparison | Same data in dB / % / z |
| Volume conduction trap | Spurious coherence vs wPLI |
| Cluster permutation stepper | Builds the null distribution one shuffle at a time |
| Correction showdown | Cluster vs TFCE vs FDR vs Bonferroni on simulated effects: hits and false alarms |
| Pipeline builder | Pick preprocessing choices, see the effect on the final ERP (mini multiverse) |
| **Non-uniqueness demo** | Several different source configurations producing the same scalp map |
| **Inverse method arena** | Place a simulated source on a 3D brain; see MNE, dSPM, sLORETA, eLORETA, LCMV and a dipole fit side by side, with localization error and spread. Sliders: SNR, depth, electrode count, second correlated source, head-model error |
| **Point-spread viewer** | Click a cortical location, see how each method blurs it |
| **Regularization slider** | Effect of λ / SNR assumption on an inverse solution |

Demos use simulated signals plus small excerpts from open datasets (MNE sample
data, ERP CORE).

---

## 6. Tech stack

- **Astro + MDX + React islands** — pages written in Markdown, demos embedded as components
- **Browser DSP in TypeScript** — FFT, filters, wavelets (`src/lib/dsp/`)
- **D3 / Plotly** for plots, **KaTeX** for math
- **three.js** for 3D brain and head rendering (fsaverage cortical mesh)
- **Python/MNE scripts** in the repo precompute demo data (compact JSON/binary)
  and generate the per-page notebooks. Source-localization demos are precomputed
  with MNE over a grid of parameter values (source location × SNR × electrode count ×
  method) and the browser interpolates/looks up results. Simple linear inverses
  (MNE/dSPM/sLORETA) can also run live in the browser from a precomputed,
  downsampled leadfield.
- **GitHub Pages** deployment via GitHub Actions

### Repo layout

```
src/content/        # one MDX file per topic, organized by section
src/components/     # demos, comparison arenas, decision guides, glossary cards, pipeline map
src/lib/dsp/        # browser signal processing
src/lib/source/     # browser-side inverse solvers and 3D rendering helpers
notebooks/          # MNE-Python notebooks linked from each page
data/scripts/       # Python/MNE scripts that generate demo data
public/data/        # generated data files (incl. meshes, leadfields, precomputed inverses)
references.bib
```

---

## 7. Build order

1. **Skeleton** — pipeline map, page template, navigation, deployment
2. **One complete example: "Filtering" + "Compare filter designs"** — locks in the method
   page template, the compare-page template and the comparison-arena component
3. Foundations + Preprocessing
4. ERPs + Time-frequency (with their Compare pages)
5. Statistics (incl. correction showdown)
6. **Source localization module** — forward model → inverse method pages → inverse
   method arena and comparison → source-space analysis
7. Connectivity, Multivariate, remaining sections
8. Master comparison matrix, decision guides, learning paths, glossary, polish
