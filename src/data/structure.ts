/**
 * Single source of truth for the site's structure: sections, groups and topics.
 *
 * Every topic listed here gets a page at /<section>/<topic>/. If a matching file
 * exists at src/content/topics/<section>/<topic>.mdx, that content is rendered;
 * otherwise the page shows a "planned" placeholder with the topic summary.
 *
 * Order here = reading order (sidebar, previous/next links).
 */

export type TopicKind = 'concept' | 'method' | 'compare' | 'guide';

export interface Topic {
  slug: string;
  title: string;
  summary: string;
  kind?: TopicKind; // defaults to 'concept'
  /** Rendered by a custom page in src/pages instead of the generic topic route. */
  custom?: boolean;
}

export interface Group {
  title: string;
  topics: Topic[];
}

export interface Section {
  id: string;
  title: string;
  /** Short label used in the pipeline map. */
  short: string;
  description: string;
  /** Shown in the pipeline map on the homepage. */
  inPipeline: boolean;
  groups: Group[];
}

export const sections: Section[] = [
  {
    id: 'foundations',
    title: 'Foundations',
    short: 'Foundations',
    description:
      'A refresher on where the EEG signal comes from and the signal-processing ideas every later page relies on.',
    inPipeline: true,
    groups: [
      {
        title: 'Foundations',
        topics: [
          { slug: 'neural-origins', title: 'Neural origins of EEG', summary: 'Pyramidal neurons, current dipoles and volume conduction: what the electrodes actually pick up.' },
          { slug: 'what-eeg-sees', title: 'What EEG can and cannot see', summary: 'Spatial vs temporal resolution, and how EEG compares with MEG and fMRI.' },
          { slug: 'signal-basics', title: 'Digital signal basics', summary: 'Sampling, the Nyquist frequency, aliasing, quantization and dynamic range.' },
          { slug: 'fourier', title: 'Fourier intuition', summary: 'Every signal is a sum of sinusoids: amplitude, phase and the frequency domain.' },
          { slug: 'evoked-induced-ongoing', title: 'Evoked, induced and ongoing activity', summary: 'Three kinds of brain activity and why they call for different analyses.' },
        ],
      },
    ],
  },
  {
    id: 'design-recording',
    title: 'Design & recording',
    short: 'Design & recording',
    description: 'Designing experiments for EEG and acquiring clean, well-documented data.',
    inPipeline: true,
    groups: [
      {
        title: 'Design & recording',
        topics: [
          { slug: 'experimental-design', title: 'Designing for EEG', summary: 'Trial counts, ISI jitter, counterbalancing and avoiding motor and ocular confounds.' },
          { slug: 'hardware', title: 'Hardware', summary: 'Wet, dry and active electrodes, amplifiers, impedance, ground and reference.' },
          { slug: 'montages', title: 'Montages', summary: 'The 10-20 and 10-10 systems, high-density caps, and what density buys you.' },
          { slug: 'triggers-timing', title: 'Triggers and timing', summary: 'Event codes, latency verification and photodiodes.' },
          { slug: 'digitization', title: 'Electrode digitization', summary: 'Measuring electrode positions, and why it matters for source localization.' },
          { slug: 'formats-bids', title: 'Data formats and EEG-BIDS', summary: 'Common file formats and organizing datasets with EEG-BIDS.' },
        ],
      },
    ],
  },
  {
    id: 'preprocessing',
    title: 'Preprocessing',
    short: 'Preprocessing',
    description: 'From raw recordings to clean epochs: filtering, referencing, artifact handling and epoching.',
    inPipeline: true,
    groups: [
      {
        title: 'Getting started',
        topics: [
          { slug: 'import-inspection', title: 'Import and inspection', summary: 'Loading data, channel locations and looking at raw signals before touching them.' },
        ],
      },
      {
        title: 'Filtering & resampling',
        topics: [
          { slug: 'filtering', title: 'Filtering', summary: 'High-pass, low-pass and notch filters; FIR vs IIR; causal vs zero-phase.', kind: 'method' },
          { slug: 'compare-filters', title: 'Compare: filter designs', summary: 'Filter designs and cutoffs side by side, including how they distort ERPs.', kind: 'compare' },
          { slug: 'resampling', title: 'Resampling', summary: 'Downsampling safely with anti-aliasing filters.', kind: 'method' },
        ],
      },
      {
        title: 'Referencing & channels',
        topics: [
          { slug: 'referencing', title: 'Re-referencing', summary: 'Average, linked mastoids, REST and CSD/surface Laplacian.', kind: 'method' },
          { slug: 'compare-references', title: 'Compare: reference schemes', summary: 'How the reference changes topographies, amplitudes and connectivity.', kind: 'compare' },
          { slug: 'bad-channels', title: 'Bad channels', summary: 'Detecting bad channels and interpolating them.', kind: 'method' },
        ],
      },
      {
        title: 'Artifacts',
        topics: [
          { slug: 'artifact-gallery', title: 'Artifact gallery', summary: 'Blinks, saccades, muscle, ECG, line noise, sweat and movement: how to recognize each.' },
          { slug: 'ica', title: 'ICA', summary: 'Independent component analysis for artifact removal, with ICLabel.', kind: 'method' },
          { slug: 'artifact-correction', title: 'Other artifact strategies', summary: 'ASR, regression and rejection.', kind: 'method' },
          { slug: 'compare-artifact-strategies', title: 'Compare: artifact strategies', summary: 'Rejection vs ICA vs ASR vs regression on the same data.', kind: 'compare' },
        ],
      },
      {
        title: 'Epochs & pipelines',
        topics: [
          { slug: 'epoching-baseline', title: 'Epoching and baseline correction', summary: 'Cutting epochs, baseline correction and trial rejection.', kind: 'method' },
          { slug: 'pipeline-order', title: 'Order of operations and automated pipelines', summary: 'Why step order matters; PREP, HAPPE and Autoreject.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'analysis',
    title: 'Sensor-space analysis',
    short: 'Sensor analysis',
    description: 'Analyzing EEG at the electrodes: ERPs, spectra, time-frequency, connectivity, regression and multivariate methods.',
    inPipeline: true,
    groups: [
      {
        title: 'ERPs',
        topics: [
          { slug: 'erp-averaging', title: 'Averaging and SNR', summary: 'Why averaging works and how many trials you need.', kind: 'method' },
          { slug: 'erp-components', title: 'ERP component atlas', summary: 'P1, N1, N170, MMN, P3, N400, ERN and more.' },
          { slug: 'erp-measurement', title: 'Measuring ERPs', summary: 'Peak vs mean amplitude, fractional-area latency and jackknifing.', kind: 'method' },
          { slug: 'difference-waves', title: 'Difference waves and lateralized components', summary: 'Difference waves, LRP, N2pc and CDA.', kind: 'method' },
          { slug: 'compare-erp-measures', title: 'Compare: ERP measurement methods', summary: 'Bias, reliability and noise sensitivity of ERP measures.', kind: 'compare' },
        ],
      },
      {
        title: 'Spectral analysis',
        topics: [
          { slug: 'power-spectra', title: 'Power spectra', summary: 'Periodogram, Welch and multitaper estimates of the power spectrum.', kind: 'method' },
          { slug: 'aperiodic', title: 'Periodic vs aperiodic activity', summary: 'Separating oscillations from the 1/f background with specparam (FOOOF).', kind: 'method' },
          { slug: 'bands-alpha', title: 'Frequency bands and individual alpha frequency', summary: 'Canonical bands, why they are a convention, and individualized bands.' },
          { slug: 'compare-spectral', title: 'Compare: spectral estimators', summary: 'Bias, variance and resolution of spectral estimators.', kind: 'compare' },
        ],
      },
      {
        title: 'Time-frequency',
        topics: [
          { slug: 'tf-introduction', title: 'Why time-frequency?', summary: 'Tracking how oscillatory power and phase change over time, and the time-frequency uncertainty principle.' },
          { slug: 'morlet-wavelets', title: 'Morlet wavelets', summary: 'Wavelet convolution and the number-of-cycles trade-off.', kind: 'method' },
          { slug: 'stft', title: 'Short-time Fourier transform', summary: 'Sliding-window Fourier analysis and fixed resolution.', kind: 'method' },
          { slug: 'hilbert', title: 'Filter-Hilbert', summary: 'Band-pass filtering plus the analytic signal.', kind: 'method' },
          { slug: 'multitaper-tf', title: 'Multitaper time-frequency', summary: 'Using several tapers to trade frequency smoothing for lower variance.', kind: 'method' },
          { slug: 'compare-tf', title: 'Compare: time-frequency decompositions', summary: 'Wavelets, STFT, filter-Hilbert and multitaper on the same data.', kind: 'compare' },
          { slug: 'baseline-normalization', title: 'Baseline normalization', summary: 'dB, percent change and z-scores, and why raw power is hard to interpret.', kind: 'method' },
          { slug: 'compare-baselines', title: 'Compare: baseline normalizations', summary: 'The same data under different normalizations and baseline windows.', kind: 'compare' },
          { slug: 'evoked-induced', title: 'Evoked vs induced power', summary: 'Separating phase-locked from non-phase-locked activity.', kind: 'method' },
          { slug: 'itc', title: 'Inter-trial phase coherence', summary: 'Measuring phase consistency across trials, and its bias with trial count.', kind: 'method' },
        ],
      },
      {
        title: 'Connectivity',
        topics: [
          { slug: 'connectivity-intro', title: 'Connectivity and volume conduction', summary: 'What connectivity measures can and cannot tell you at the sensor level.' },
          { slug: 'coherence', title: 'Coherence', summary: 'Coherence and imaginary coherence.', kind: 'method' },
          { slug: 'phase-synchrony', title: 'Phase synchrony', summary: 'PLV, PLI and wPLI.', kind: 'method' },
          { slug: 'envelope-correlation', title: 'Amplitude envelope correlation', summary: 'Correlating band-limited amplitude envelopes, with and without orthogonalization.', kind: 'method' },
          { slug: 'directed-connectivity', title: 'Directed connectivity', summary: 'Granger causality and partial directed coherence.', kind: 'method' },
          { slug: 'graph-metrics', title: 'Graph metrics', summary: 'Summarizing connectivity matrices as networks, and the pitfalls.', kind: 'method' },
          { slug: 'compare-connectivity', title: 'Compare: connectivity metrics', summary: 'Sensitivity to volume conduction, bias with trial count, and directedness.', kind: 'compare' },
        ],
      },
      {
        title: 'Cross-frequency coupling',
        topics: [
          { slug: 'pac', title: 'Phase-amplitude coupling', summary: 'PAC estimators and their pitfalls.', kind: 'method' },
          { slug: 'compare-pac', title: 'Compare: PAC estimators', summary: 'Modulation index, mean vector length and others on simulated data.', kind: 'compare' },
        ],
      },
      {
        title: 'Regression approaches',
        topics: [
          { slug: 'mass-univariate-glm', title: 'Mass-univariate GLM and rERPs', summary: 'Regression-based ERPs and continuous predictors.', kind: 'method' },
          { slug: 'overlap-correction', title: 'Overlap correction', summary: 'Deconvolving overlapping responses (Unfold).', kind: 'method' },
          { slug: 'single-trial-models', title: 'Single-trial models', summary: 'Hierarchical single-trial modelling (LIMO).', kind: 'method' },
          { slug: 'temporal-response-functions', title: 'Temporal response functions (TRF)', summary: 'Modelling EEG responses to continuous stimuli such as speech or music with regularized regression: forward (encoding) and backward (decoding) models, as in the mTRF toolbox.', kind: 'method' },
        ],
      },
      {
        title: 'Multivariate',
        topics: [
          { slug: 'decoding', title: 'Time-resolved decoding', summary: 'Classifying conditions from patterns across electrodes over time.', kind: 'method' },
          { slug: 'temporal-generalization', title: 'Temporal generalization', summary: 'Training at one time, testing at another.', kind: 'method' },
          { slug: 'rsa', title: 'Representational similarity analysis', summary: 'Comparing representational geometries across time, models and modalities.', kind: 'method' },
          { slug: 'compare-classifiers', title: 'Compare: classifiers and cross-validation', summary: 'Classifier choice, cross-validation schemes and leakage pitfalls.', kind: 'compare' },
        ],
      },
      {
        title: 'Other approaches',
        topics: [
          { slug: 'microstates', title: 'Microstates', summary: 'Quasi-stable scalp topographies and their dynamics.', kind: 'method' },
          { slug: 'complexity', title: 'Entropy and complexity', summary: 'Sample entropy, Lempel-Ziv and related measures.', kind: 'method' },
        ],
      },
    ],
  },
  {
    id: 'source',
    title: 'Source localization',
    short: 'Source localization',
    description: 'Estimating where activity comes from in the brain, and choosing between inverse methods.',
    inPipeline: true,
    groups: [
      {
        title: 'The problem',
        topics: [
          { slug: 'why-source', title: 'Why (and when not) to go to source space', summary: 'What source localization can add, and when sensor-space analysis is enough.' },
          { slug: 'inverse-problem', title: 'The inverse problem', summary: 'Why infinitely many source configurations explain one scalp map, and why assumptions distinguish methods.' },
        ],
      },
      {
        title: 'Forward modeling',
        topics: [
          { slug: 'head-models', title: 'Head models', summary: 'Spherical, BEM and FEM models and tissue conductivities.', kind: 'method' },
          { slug: 'template-anatomy', title: 'Individual or template anatomy', summary: 'fsaverage and other templates: when a template is a sound default and when an MRI or an age-matched template is needed.', kind: 'method' },
          { slug: 'coregistration', title: 'Electrode positions and coregistration', summary: 'Digitized vs template positions and coregistration errors.', kind: 'method' },
          { slug: 'source-space', title: 'Source space', summary: 'Surface vs volume source spaces, spacing and orientation constraints.', kind: 'method' },
          { slug: 'leadfield', title: 'The leadfield', summary: 'The gain matrix: one scalp map per source, its rank, depth bias and cancellation.', kind: 'method' },
          { slug: 'noise-covariance', title: 'Noise covariance', summary: 'Estimating and regularizing the noise covariance.', kind: 'method' },
        ],
      },
      {
        title: 'Inverse methods',
        topics: [
          { slug: 'dipole-fitting', title: 'Dipole fitting', summary: 'Single and multiple equivalent current dipoles.', kind: 'method' },
          { slug: 'minimum-norm', title: 'Minimum-norm family', summary: 'MNE, depth-weighted MNE, dSPM, sLORETA and eLORETA.', kind: 'method' },
          { slug: 'beamformers', title: 'Beamformers', summary: 'LCMV in the time domain and DICS in the frequency domain.', kind: 'method' },
          { slug: 'sparse-bayesian', title: 'Sparse and Bayesian methods', summary: 'MxNE and Gamma-MAP.', kind: 'method' },
          { slug: 'music', title: 'Scanning methods', summary: 'MUSIC and RAP-MUSIC.', kind: 'method' },
        ],
      },
      {
        title: 'Comparing methods',
        topics: [
          { slug: 'compare-inverse', title: 'Compare: inverse methods', summary: 'Assumptions, biases, resolution and failure modes of each inverse method, side by side.', kind: 'compare' },
          { slug: 'resolution-analysis', title: 'Resolution analysis', summary: 'Resolution matrices, point-spread and cross-talk functions.', kind: 'method' },
          { slug: 'choosing-inverse', title: 'Choosing an inverse method', summary: 'A decision guide based on your signal, electrode count and anatomy.', kind: 'guide' },
        ],
      },
      {
        title: 'Source-space analysis',
        topics: [
          { slug: 'roi-extraction', title: 'ROIs and parcellations', summary: 'Atlases and extracting ROI time courses (mean, PCA, sign flip).', kind: 'method' },
          { slug: 'source-connectivity', title: 'Source-space connectivity', summary: 'Signal leakage and leakage correction.', kind: 'method' },
          { slug: 'source-group-stats', title: 'Group analysis in source space', summary: 'Morphing to a template and source-space statistics.', kind: 'method' },
          { slug: 'low-density', title: 'Low-density EEG and reporting', summary: 'What is defensible to claim with few electrodes, and how to report source analyses.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'statistics',
    title: 'Statistics',
    short: 'Statistics',
    description: 'Drawing valid inferences from high-dimensional EEG data.',
    inPipeline: true,
    groups: [
      {
        title: 'Multiple comparisons',
        topics: [
          { slug: 'multiple-comparisons', title: 'The multiple comparisons problem', summary: 'Channels × time × frequency × sources: why EEG has so many tests.' },
          { slug: 'cluster-permutation', title: 'Cluster-based permutation', summary: 'Step by step, including what a significant cluster does and does not tell you.', kind: 'method' },
          { slug: 'tfce', title: 'TFCE', summary: 'Threshold-free cluster enhancement.', kind: 'method' },
          { slug: 'fdr-bonferroni', title: 'FDR, Bonferroni and max-statistic', summary: 'Point-wise corrections and their assumptions.', kind: 'method' },
          { slug: 'compare-corrections', title: 'Compare: multiple-comparison corrections', summary: 'False-positive rate, power and what each correction lets you claim.', kind: 'compare' },
        ],
      },
      {
        title: 'Models & inference',
        topics: [
          { slug: 'mixed-models', title: 'Mixed-effects models', summary: 'Modelling single trials with participants and items as random effects.', kind: 'method' },
          { slug: 'bayesian', title: 'Bayesian approaches', summary: 'Bayes factors and Bayesian estimation for EEG.', kind: 'method' },
          { slug: 'effect-sizes-power', title: 'Effect sizes and power', summary: 'Reporting effect sizes and planning sample sizes.' },
          { slug: 'small-studies', title: 'Small studies and inflated effects', summary: 'Why small significant studies overestimate effects and replicate poorly, with frontal alpha asymmetry as a case study.', kind: 'concept' },
          { slug: 'reliability', title: 'Reliability', summary: 'Standardized measurement error and internal consistency.', kind: 'method' },
          { slug: 'multiverse', title: 'Researcher degrees of freedom and multiverse analysis', summary: 'How analytic choices change results, and how to show it.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'deep-learning',
    title: 'Deep learning & foundation models',
    short: 'Deep learning',
    description: 'Deep networks and pretrained foundation models for EEG, and how to tell whether they beat simpler methods.',
    inPipeline: true,
    groups: [
      {
        title: 'Supervised deep learning',
        topics: [
          { slug: 'supervised-networks', title: 'Supervised deep networks', summary: 'EEGNet, ShallowConvNet and Deep4: what they learn, how much data they need and when they beat linear decoding.', kind: 'method' },
        ],
      },
      {
        title: 'Foundation models',
        topics: [
          { slug: 'foundation-models', title: 'What a foundation model is', summary: 'Pretraining on thousands of hours of unlabelled EEG, then adapting to a small labelled task: the claims and the evidence.' },
          { slug: 'pretraining', title: 'Pretraining objectives', summary: 'Contrastive learning, masked reconstruction and masked token prediction.' },
          { slug: 'patches-and-montages', title: 'Patches, tokens and montages', summary: 'How models cut EEG into patches and cope with different channels, montages and sampling rates.' },
          { slug: 'adapting', title: 'Adapting a pretrained model', summary: 'Linear probing, fine-tuning and few-shot learning, and how many labelled trials each needs.', kind: 'method' },
          { slug: 'evaluation-pitfalls', title: 'Evaluating deep models', summary: 'Subject-wise splits, pretraining data in the test set, simple baselines and untrained controls.', kind: 'guide' },
          { slug: 'compare-foundation-models', title: 'Compare: EEG foundation models', summary: 'Pretraining data, size, input conventions, research tasks tested and licences of ten models.', kind: 'compare' },
          { slug: 'foundation-models-mne', title: 'Using a foundation model with MNE', summary: 'From MNE epochs to embeddings and a linear probe, with the input conventions that fail silently.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'reporting',
    title: 'Visualization & reporting',
    short: 'Reporting',
    description: 'Showing results honestly and making analyses reproducible.',
    inPipeline: true,
    groups: [
      {
        title: 'Visualization & reporting',
        topics: [
          { slug: 'visualization', title: 'Visualizing EEG results', summary: 'Butterfly plots, topomaps, TF maps, source maps and colormap choices.' },
          { slug: 'reporting-guidelines', title: 'Reporting guidelines', summary: 'COBIDAS-MEEG and ARTEM-IS.', kind: 'guide' },
          { slug: 'open-science', title: 'Pre-registration and sharing', summary: 'Pre-registering EEG studies and sharing data and code.', kind: 'guide' },
        ],
      },
    ],
  },
  {
    id: 'reference',
    title: 'Reference',
    short: 'Reference',
    description: 'Comparison matrix, glossary, cheat sheets and bibliography.',
    inPipeline: true,
    groups: [
      {
        title: 'Reference',
        topics: [
          { slug: 'comparison-matrix', title: 'Method comparison matrix', summary: 'All comparison tables in one filterable place.', kind: 'compare' },
          { slug: 'glossary', title: 'Glossary', summary: 'Definitions of the terms used across the site.', custom: true },
          { slug: 'cheat-sheets', title: 'Cheat sheets', summary: 'Recommended defaults at a glance.' },
          { slug: 'pitfalls', title: 'Common pitfalls', summary: 'The mistakes reviewers see most often.' },
          { slug: 'bibliography', title: 'Annotated bibliography', summary: 'Key papers and books, with notes.' },
          { slug: 'toolboxes', title: 'Toolbox comparison', summary: 'MNE-Python, EEGLAB, FieldTrip and Brainstorm.' },
        ],
      },
    ],
  },
  {
    id: 'about',
    title: 'About this site',
    short: 'About',
    description: 'How to use the encyclopedia and how its pages are built.',
    inPipeline: false,
    groups: [
      {
        title: 'About this site',
        topics: [
          { slug: 'how-to-use', title: 'How to use this site', summary: 'Navigating the pipeline, learning paths and page structure.', kind: 'guide' },
          { slug: 'page-template', title: 'Page template', summary: 'The structure every method page follows, with live examples of each building block.', kind: 'guide' },
        ],
      },
    ],
  },
];

export const kindLabels: Record<TopicKind, string> = {
  concept: 'Concept',
  method: 'Method',
  compare: 'Compare',
  guide: 'Guide',
};

export function getSection(id: string): Section | undefined {
  return sections.find((s) => s.id === id);
}

export interface FlatTopic extends Topic {
  section: Section;
  group: Group;
  id: string; // "<section>/<slug>"
}

export const allTopics: FlatTopic[] = sections.flatMap((section) =>
  section.groups.flatMap((group) =>
    group.topics.map((t) => ({ ...t, section, group, id: `${section.id}/${t.slug}` })),
  ),
);
