/** Learning paths: curated sequences of topic ids ("section/slug"). */
export interface LearningPath {
  id: string;
  title: string;
  description: string;
  topics: string[];
}

export const learningPaths: LearningPath[] = [
  {
    id: 'refresher',
    title: 'EEG refresher',
    description: 'The foundations in one sitting: where the signal comes from and the signal processing behind every analysis.',
    topics: ['foundations/neural-origins', 'foundations/what-eeg-sees', 'foundations/signal-basics', 'foundations/fourier', 'foundations/evoked-induced-ongoing'],
  },
  {
    id: 'first-erp',
    title: 'My first ERP study',
    description: 'From design to statistics for a classic ERP experiment.',
    topics: ['design-recording/experimental-design', 'preprocessing/filtering', 'preprocessing/referencing', 'preprocessing/ica', 'preprocessing/epoching-baseline', 'analysis/erp-averaging', 'analysis/erp-measurement', 'statistics/cluster-permutation'],
  },
  {
    id: 'oscillations',
    title: 'Oscillations & time-frequency',
    description: 'Spectral and time-frequency analysis, then connectivity and the statistics to go with them.',
    topics: ['analysis/power-spectra', 'analysis/aperiodic', 'analysis/tf-introduction', 'analysis/morlet-wavelets', 'analysis/compare-tf', 'analysis/baseline-normalization', 'analysis/evoked-induced', 'analysis/itc', 'analysis/connectivity-intro', 'statistics/cluster-permutation'],
  },
  {
    id: 'source',
    title: 'Going to source space',
    description: 'Forward models, inverse methods, how they compare, and analysis in source space.',
    topics: ['source/why-source', 'source/inverse-problem', 'source/head-models', 'source/source-space', 'source/leadfield', 'source/minimum-norm', 'source/beamformers', 'source/compare-inverse', 'source/choosing-inverse', 'source/roi-extraction'],
  },
  {
    id: 'deep-learning',
    title: 'Deep learning & foundation models',
    description: 'From linear decoding to deep networks and pretrained foundation models, and how to test whether they beat the simpler methods.',
    topics: ['analysis/decoding', 'analysis/compare-classifiers', 'deep-learning/supervised-networks', 'deep-learning/foundation-models', 'deep-learning/pretraining', 'deep-learning/patches-and-montages', 'deep-learning/adapting', 'deep-learning/evaluation-pitfalls', 'deep-learning/compare-foundation-models', 'deep-learning/foundation-models-mne'],
  },
  {
    id: 'choosing',
    title: 'Choosing methods',
    description: 'All comparison pages and decision guides, in pipeline order.',
    topics: ['preprocessing/compare-filters', 'preprocessing/compare-references', 'preprocessing/compare-artifact-strategies', 'analysis/compare-erp-measures', 'analysis/compare-spectral', 'analysis/compare-tf', 'analysis/compare-baselines', 'analysis/compare-connectivity', 'source/compare-inverse', 'source/choosing-inverse', 'statistics/compare-corrections'],
  },
  {
    id: 'reviewing',
    title: 'Reviewing an EEG paper',
    description: 'What to check, what is often missing, and what good reporting looks like.',
    topics: ['preprocessing/pipeline-order', 'statistics/multiple-comparisons', 'statistics/multiverse', 'reporting/reporting-guidelines', 'reference/pitfalls'],
  },
];
