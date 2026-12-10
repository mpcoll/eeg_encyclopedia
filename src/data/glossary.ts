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
  sme: {
    term: 'Standardized measurement error (SME)',
    definition: 'The standard error of a score measured from one participant’s averaged ERP (e.g. a mean amplitude), i.e. how much the score would vary if the session were repeated. For a mean amplitude it is the SD of the single-trial scores divided by √N.',
    see: 'analysis/erp-averaging',
  },
  jackknife: {
    term: 'Jackknife (ERP latency)',
    definition: 'Scoring a latency on leave-one-out grand averages (each omits one participant) instead of on noisy single-participant averages. The test statistic is then divided by n − 1 (t) or (n − 1)² (F) to undo the reduced variance of the subsamples.',
    see: 'analysis/erp-measurement',
  },
  'collapsed-localizer': {
    term: 'Collapsed localizer',
    definition: 'Choosing an ERP measurement window and electrodes from the average of all conditions combined, so that the choice cannot favour a difference between them.',
    see: 'analysis/erp-measurement',
  },
  'latency-jitter': {
    term: 'Latency jitter',
    definition: 'Trial-to-trial variation in the timing of a component. Averaging jittered trials gives a smaller, wider component with the same area.',
    see: 'analysis/erp-averaging',
  },
  'erp-component': {
    term: 'ERP component',
    definition: 'A functional brain process with a characteristic scalp distribution and latency (e.g. N170, P3b) that contributes to the ERP. Several components overlap in time, so a peak in the waveform is not the same thing as a component.',
    see: 'analysis/erp-components',
  },
  'difference-wave': {
    term: 'Difference wave',
    definition: 'The ERP of one condition minus the ERP of another (e.g. deviant − standard). Activity common to both cancels, leaving what differs; the difference is noisier than either average.',
    see: 'analysis/difference-waves',
  },
  'lateralized-component': {
    term: 'Lateralized component',
    definition: 'An ERP measured as contralateral minus ipsilateral activity, relative to a responding hand (LRP) or an attended hemifield (N2pc, CDA), averaged over both sides so that asymmetries unrelated to the task cancel.',
    see: 'analysis/difference-waves',
  },
  nyquist: {
    term: 'Nyquist frequency',
    definition: 'Half the sampling rate: the highest frequency a sampled signal can represent without aliasing.',
    see: 'foundations/signal-basics',
  },
  aliasing: {
    term: 'Aliasing',
    definition: 'After sampling, activity above the Nyquist frequency appears at a lower frequency (folded back from it) and cannot be told apart from genuine activity there. Prevented by low-pass filtering before sampling or downsampling.',
    see: 'foundations/signal-basics',
  },
  'fourier-transform': {
    term: 'Fourier transform',
    definition: 'Describes a signal as a sum of sinusoids: for each frequency, the amplitude and phase of the sinusoid it contains. The discrete version (DFT, computed with the FFT) gives one value every 1/T Hz for T seconds of data.',
    see: 'foundations/fourier',
  },
  harmonic: {
    term: 'Harmonic',
    definition: 'A component at an integer multiple of a fundamental frequency. A periodic but non-sinusoidal waveform at f Hz has power at f, 2f, 3f… Hz, so a peak at 2f is not by itself evidence of a second rhythm.',
    see: 'foundations/fourier',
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
  'ongoing-activity': {
    term: 'Ongoing activity',
    definition: 'Spontaneous EEG that is present whether or not an event occurs: the aperiodic 1/f background and rhythms such as alpha. Its phase is unrelated to the event, so it cancels in the average of many trials.',
    see: 'foundations/evoked-induced-ongoing',
  },
  'evoked-activity': {
    term: 'Evoked activity',
    definition: 'Activity that is time-locked and phase-locked to an event: it has the same waveform on every trial, so it survives averaging and forms the ERP.',
    see: 'foundations/evoked-induced-ongoing',
  },
  'induced-activity': {
    term: 'Induced activity',
    definition: 'A change in activity that is time-locked to an event but not phase-locked, such as an increase of gamma or a decrease of alpha power. It cancels in the ERP; it is measured as power computed on each trial before averaging.',
    see: 'foundations/evoked-induced-ongoing',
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
  'current-dipole': {
    term: 'Current dipole',
    definition: 'An idealized source made of a current source and sink very close together. A patch of cortex in which pyramidal neurons are synchronously active is well described by one, with a moment (in nA·m) proportional to the active area.',
    see: 'foundations/neural-origins',
  },
  'eeg-reference': {
    term: 'Reference (EEG)',
    definition: 'The electrode or combination of electrodes against which every channel is measured. A voltage is always a difference between two points, so changing the reference changes every waveform and topography.',
    see: 'preprocessing/referencing',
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
  bold: {
    term: 'BOLD signal',
    definition: 'The blood-oxygenation-level-dependent signal measured by fMRI. It follows neural activity through a haemodynamic response that peaks several seconds after a brief event and lasts many seconds.',
    see: 'foundations/what-eeg-sees',
  },
  ica: {
    term: 'Independent component analysis (ICA)',
    definition: 'A blind source separation method that finds an unmixing matrix turning the channels into components whose time courses are as statistically independent as possible. In EEG it is used mainly to isolate and remove artifacts such as blinks, eye movements and the heartbeat.',
    see: 'preprocessing/ica',
  },
  'bad-channel': {
    term: 'Bad channel',
    definition: 'A channel whose signal is consistently artifactual or of low quality for the whole recording (flat, very noisy, bridged to a neighbour, or full of pops), as opposed to a short artifact that touches all channels. It is usually removed and then interpolated from its neighbours.',
    see: 'preprocessing/bad-channels',
  },
  'electrode-bridge': {
    term: 'Electrode bridge',
    definition: 'A low-resistance path between two neighbouring electrodes, usually electrolyte gel smeared across the scalp. The two channels then record nearly the same signal, so their difference has almost no variance.',
    see: 'preprocessing/bad-channels',
  },
  artifact: {
    term: 'Artifact',
    definition: 'Any part of the recorded signal that does not come from the brain activity of interest: eye movements and blinks, muscle, the heartbeat, sweat, line noise, or electrode and cable problems.',
    see: 'preprocessing/artifact-gallery',
  },
};
