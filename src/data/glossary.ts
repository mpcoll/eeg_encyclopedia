/**
 * Glossary terms. Use in MDX with <Term id="...">text</Term>; the full list is
 * rendered at /reference/glossary/.
 */
export interface GlossaryEntry {
  term: string;
  definition: string;
  /** Optional topic id ("section/slug") with the full explanation. */
  see?: string;
}

export const glossary: Record<string, GlossaryEntry> = {
  epoch: {
    term: 'Epoch',
    definition: 'A segment of continuous EEG cut around an event of interest, e.g. −200 to 800 ms around stimulus onset.',
    see: 'preprocessing/epoching-baseline',
  },
  erp: {
    term: 'Event-related potential (ERP)',
    definition: 'The average voltage response time-locked to an event. Averaging keeps activity that is consistent in time and phase across trials.',
    see: 'analysis/erp-averaging',
  },
  nyquist: {
    term: 'Nyquist frequency',
    definition: 'Half the sampling rate: the highest frequency a sampled signal can represent without aliasing.',
    see: 'foundations/signal-basics',
  },
  wavelet: {
    term: 'Morlet wavelet',
    definition: 'A complex sinusoid tapered by a Gaussian window. Convolving EEG with it estimates power and phase at one frequency over time.',
    see: 'analysis/morlet-wavelets',
  },
  convolution: {
    term: 'Convolution',
    definition: 'Sliding a kernel (e.g. a wavelet) along a signal and computing their dot product at every time point. Equivalent to multiplying their spectra (convolution theorem).',
    see: 'analysis/morlet-wavelets',
  },
  fwhm: {
    term: 'Full width at half maximum (FWHM)',
    definition: 'The width of a peak measured at half its height. For a wavelet, the temporal and spectral FWHM describe how much the time-frequency map is smoothed in time and frequency.',
    see: 'analysis/morlet-wavelets',
  },
  itc: {
    term: 'Inter-trial phase coherence (ITC)',
    definition: 'How consistent the phase at a given time and frequency is across trials, from 0 (random) to 1 (identical). Biased upward with few trials.',
    see: 'analysis/itc',
  },
  'volume-conduction': {
    term: 'Volume conduction',
    definition: 'The instantaneous spread of electrical fields through the head, so that one source is recorded at many electrodes.',
    see: 'analysis/connectivity-intro',
  },
  leadfield: {
    term: 'Leadfield (gain matrix)',
    definition: 'The forward model: how a unit source at each brain location projects to each electrode.',
    see: 'source/source-space',
  },
  'inverse-problem': {
    term: 'Inverse problem',
    definition: 'Estimating brain sources from scalp recordings. It has no unique solution, so every method adds assumptions.',
    see: 'source/inverse-problem',
  },
};
