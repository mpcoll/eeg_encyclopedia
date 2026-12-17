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
  /* preprocessing/filtering */
  'frequency-response': {
    term: 'Frequency response',
    definition: 'How much a filter passes (gain) and delays (phase) each frequency. The gain, usually plotted in dB, defines the passband (gain close to 1, i.e. 0 dB), the transition band and the stopband (gain close to 0).',
    see: 'preprocessing/filtering',
  },
  'impulse-response': {
    term: 'Impulse response',
    definition: 'The output of a filter when the input is a single brief pulse. Filtering is convolution with the impulse response, so its length is how far in time the filter spreads every sample of the data.',
    see: 'preprocessing/filtering',
  },
  'transition-band': {
    term: 'Transition band',
    definition: 'The frequency range between a filter’s passband and stopband, over which the gain falls from about 1 to about 0. A narrower transition band needs a longer filter. In MNE, the cutoff you give is the passband edge, and the gain is one half (−6 dB) in the middle of the transition band.',
    see: 'preprocessing/filtering',
  },
  'fir-filter': {
    term: 'FIR filter',
    definition: 'Finite impulse response filter: each output sample is a weighted sum of a fixed number of input samples. Always stable and can have exactly linear phase (a constant delay that can be removed), but steep or low-frequency filters need many coefficients.',
    see: 'preprocessing/filtering',
  },
  'iir-filter': {
    term: 'IIR filter',
    definition: 'Infinite impulse response filter: each output sample also depends on previous output samples, so the response to a pulse never quite ends. Steep with few coefficients (e.g. a Butterworth filter), but its phase is not linear and it should be computed as second-order sections to stay numerically stable.',
    see: 'preprocessing/filtering',
  },
  'zero-phase-filter': {
    term: 'Zero-phase filter',
    definition: 'A filter that delays no frequency. It can still change a component’s shape, amplitude and peak latency by removing part of its frequency content. It is non-causal: each output sample depends on later input too, so filtered activity can start before it does in the data. MNE’s default FIR filters are zero-phase; IIR filters are made zero-phase by filtering forwards and then backwards.',
    see: 'preprocessing/filtering',
  },
  'causal-filter': {
    term: 'Causal filter',
    definition: 'A filter whose output depends only on present and past input, so nothing can appear in the output before it happens in the data. The price is a delay, which for minimum-phase FIR and for IIR filters differs between frequencies and so changes the shape of the signal.',
    see: 'preprocessing/filtering',
  },
  /* end preprocessing/filtering */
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
    see: 'source/leadfield',
  },
  'inverse-problem': {
    term: 'Inverse problem',
    definition: 'Estimating brain sources from scalp recordings. It has no unique solution, so every method adds assumptions.',
    see: 'source/inverse-problem',
  },
  'null-space': {
    term: 'Null space (of the leadfield)',
    definition: 'The source patterns that produce no signal at any electrode. Adding any of them to a solution leaves the data unchanged, which is why the inverse problem has no unique solution.',
    see: 'source/inverse-problem',
  },
  'ill-posed': {
    term: 'Ill-posed problem',
    definition: 'A problem whose solution is not unique, or does not depend stably on the data, so that small amounts of noise produce large changes in the answer. The EEG inverse problem is both.',
    see: 'source/inverse-problem',
  },
  regularization: {
    term: 'Regularization',
    definition: 'Trading a perfect fit to the data for a stable, plausible solution, by adding a penalty (e.g. on the source strength) weighted by a parameter λ. Too little lets noise explode; too much blurs and shrinks the estimate.',
    see: 'source/inverse-problem',
  },
  'source-leakage': {
    term: 'Source leakage',
    definition: 'The spread of a source estimate onto other locations, because an inverse solution cannot fully unmix the sources: activity at one place appears, weaker, at its neighbours (and sometimes farther), which creates spurious correlations between source estimates.',
    see: 'source/why-source',
  },
  'source-prior': {
    term: 'Prior (source model)',
    definition: 'The assumption an inverse method uses to pick one solution among all those that fit the data: weakest currents (minimum norm), smoothness (LORETA), sparsity, a few dipoles, or uncorrelated sources (beamformers).',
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
  /* preprocessing/referencing */
  'average-reference': {
    term: 'Average reference',
    definition: 'Re-referencing every channel to the mean of all scalp channels, so that the channels sum to zero at every moment. It approximates a reference at infinity only when the electrodes cover the head densely and evenly.',
    see: 'preprocessing/referencing',
  },
  'surface-laplacian': {
    term: 'Surface Laplacian (current source density, CSD)',
    definition: 'A spatial second derivative of the scalp potential, estimated with spherical splines. It does not depend on the reference, sharpens topographies and removes broad fields from distant or deep sources. Units: µV/cm².',
    see: 'preprocessing/referencing',
  },
  /* end preprocessing/referencing */
  /* preprocessing/epoching-baseline + pipeline-order */
  'baseline-correction': {
    term: 'Baseline correction',
    definition: 'Subtracting, from every channel of an epoch or average, its mean voltage over a reference interval, usually just before the event. It removes offsets that are the same throughout the epoch, and moves any condition difference inside the interval into the rest of the epoch with the opposite sign.',
    see: 'preprocessing/epoching-baseline',
  },
  'erp-overlap': {
    term: 'Overlap (adjacent responses)',
    definition: 'Responses to the previous and next events falling inside an epoch when events are closer together than the response lasts. In the average it appears as the response convolved with the distribution of the neighbouring onsets (Woldorff, 1993).',
    see: 'preprocessing/epoching-baseline',
  },
  'multiverse-analysis': {
    term: 'Multiverse analysis',
    definition: 'Running the same analysis through every combination of defensible processing choices and reporting the whole distribution of results, instead of one pipeline chosen among many.',
    see: 'statistics/multiverse',
  },
  /* end preprocessing/epoching-baseline + pipeline-order */
  /* preprocessing/artifact-correction */
  'propagation-factor': {
    term: 'Propagation factor',
    definition: 'The fraction of the voltage in an EOG channel that appears at a given EEG channel, estimated by regressing the EEG channel on the EOG channel(s). EOG regression subtracts the factor times the EOG from the EEG.',
    see: 'preprocessing/artifact-correction',
  },
  asr: {
    term: 'Artifact subspace reconstruction (ASR)',
    definition: 'An automatic cleaning method that learns the covariance of clean calibration data, then, in short sliding windows, removes principal components whose variance exceeds a cutoff of k standard deviations of the clean data and reconstructs the channels from the rest.',
    see: 'preprocessing/artifact-correction',
  },
  /* end preprocessing/artifact-correction */
  /* source/source-space + head-models */
  'source-space': {
    term: 'Source space',
    definition: 'The set of candidate source locations an inverse method may use: points on the cortical surface (a surface source space, typically 4,000 to 20,000) or on a 3D grid through the brain (a volume source space), each carrying one dipole of fixed orientation or three of free orientation.',
    see: 'source/source-space',
  },
  'forward-model': {
    term: 'Forward model',
    definition: 'The computation of the scalp potentials produced by a known source, from a head model, a source space and the electrode positions. Its result for every source is the leadfield.',
    see: 'source/leadfield',
  },
  'head-model': {
    term: 'Head model (volume conductor)',
    definition: 'A description of the shape and electrical conductivity of the tissues of the head (scalp, skull, cerebrospinal fluid, brain), from nested spheres to compartments taken from an MRI, used to compute how currents in the brain reach the electrodes.',
    see: 'source/head-models',
  },
  bem: {
    term: 'Boundary element method (BEM)',
    definition: 'A numerical method for the forward model that treats the head as nested compartments of uniform conductivity (typically brain, skull and scalp) and solves only on the surfaces between them. The standard realistic head model for EEG.',
    see: 'source/head-models',
  },
  fem: {
    term: 'Finite element method (FEM)',
    definition: 'A numerical method for the forward model that divides the whole head volume into small elements, so that every element can have its own, even direction-dependent, conductivity (CSF, grey and white matter, compact and spongy skull).',
    see: 'source/head-models',
  },
  'fixed-orientation': {
    term: 'Fixed orientation (orientation constraint)',
    definition: 'The assumption that the dipole at each cortical source points perpendicular to the cortical surface, as the pyramidal cells do. It leaves one unknown per location instead of three; loose constraints allow some tilt away from the normal.',
    see: 'source/source-space',
  },
  fsaverage: {
    term: 'fsaverage',
    definition: 'FreeSurfer’s template brain, an average of 40 cortical surfaces aligned on their folding patterns, used as a common space for group analyses and, without an individual MRI, as a template anatomy for source modelling.',
    see: 'source/template-anatomy',
  },
  coregistration: {
    term: 'Coregistration',
    definition: 'Aligning the electrode positions with the anatomy of the head model (MRI or template), usually by matching fiducials (nasion, preauricular points) and digitized head-shape points. Errors move every source estimate.',
    see: 'source/coregistration',
  },
  'skull-conductivity': {
    term: 'Brain-to-skull conductivity ratio',
    definition: 'How many times better the brain conducts than the skull. Classic models assumed about 80; in vivo estimates are lower, about 15 to 50 and varying between people, and the value assumed changes both the strength and the spread of the modelled scalp maps.',
    see: 'source/head-models',
  },
  /* end source/source-space + head-models */
  'resolution-matrix': {
    term: 'Resolution matrix',
    definition: 'For a linear inverse method with kernel K and leadfield G, the matrix R = K·G that maps true source activity to estimated activity. Its columns are point-spread functions and its rows cross-talk functions; the identity would be perfect resolution.',
    see: 'source/resolution-analysis',
  },
  'point-spread-function': {
    term: 'Point-spread function (PSF)',
    definition: 'The estimate a linear inverse method returns for a single active point source (a column of the resolution matrix): how that source is blurred and where its peak ends up.',
    see: 'source/resolution-analysis',
  },
  'cross-talk-function': {
    term: 'Cross-talk function (CTF)',
    definition: 'How much every source contributes to the estimate at one location (a row of the resolution matrix): the sensitivity map of that location’s spatial filter, and so the leakage into an ROI time course.',
    see: 'source/resolution-analysis',
  },
  'peak-localization-error': {
    term: 'Peak localization error (PLE)',
    definition: 'The distance between a source and the peak of its point-spread function (or between a location and the peak of its cross-talk function). Zero for every single noiseless source with sLORETA and eLORETA, which says nothing about blur or about several sources.',
    see: 'source/resolution-analysis',
  },
  'spatial-dispersion': {
    term: 'Spatial dispersion (SD)',
    definition: 'The spread of a point-spread or cross-talk function around its source: the root-mean-square distance from the source, weighted by the squared values of the function (Molins et al., 2008).',
    see: 'source/resolution-analysis',
  },
  /* end source/resolution-analysis */
  /* source/coregistration + low-density */
  fiducials: {
    term: 'Fiducials',
    definition: 'Landmarks recorded with the electrodes and found again on the MRI, usually the nasion and the left and right preauricular points (LPA, RPA). They define the head coordinate frame and give the first estimate of the transform between head and MRI coordinates.',
    see: 'source/coregistration',
  },
  'head-shape-points': {
    term: 'Head-shape points',
    definition: 'Extra points digitized on the scalp and face, besides the fiducials and electrodes. Fitting them to the MRI scalp (iterative closest point) refines the head-to-MRI transform.',
    see: 'source/coregistration',
  },
  'electrode-coverage': {
    term: 'Electrode coverage',
    definition: 'How much of the head surface the electrodes sample. Standard caps stop at the ears and the inion; rows below them (the 10-10 positions F9 to P10 and lower) see inferior temporal and ventral sources better.',
    see: 'source/low-density',
  },
  beamformer: {
    term: 'Beamformer',
    definition: 'A spatial filter computed separately for each source location: it passes activity from that location with a fixed gain and minimizes the total output power, which suppresses activity from everywhere else that is not correlated with it. Needs a data covariance; fails for strongly correlated sources.',
    see: 'source/beamformers',
  },
  lcmv: {
    term: 'LCMV beamformer',
    definition: 'Linearly constrained minimum variance beamformer: the weights w = C⁻¹g / (gᵀC⁻¹g) give unit gain for the leadfield g of one location and minimum variance for the data covariance C. Usually applied to time-domain data (evoked responses).',
    see: 'source/beamformers',
  },
  dics: {
    term: 'DICS',
    definition: 'Dynamic imaging of coherent sources: a beamformer built from the cross-spectral density at one frequency or band, used to map oscillatory power (and coherence) in source space.',
    see: 'source/beamformers',
  },
  'cross-spectral-density': {
    term: 'Cross-spectral density (CSD)',
    definition: 'The frequency-domain counterpart of the covariance matrix: for each pair of channels, the average product of their Fourier coefficients at a frequency. Its diagonal is the power spectrum of each channel.',
    see: 'source/beamformers',
  },
  'weight-normalization': {
    term: 'Weight normalization',
    definition: 'Rescaling beamformer weights so that the map is not biased toward deep sources. Unit-gain weights grow where the leadfield is weak (deep cortex) and amplify noise there; unit-noise-gain weights (‖w‖ = 1 after whitening) give every location the same noise output.',
    see: 'source/beamformers',
  },
  erd: {
    term: 'Event-related desynchronization (ERD)',
    definition: 'A drop in band power (typically alpha/mu or beta) relative to a reference period, time-locked to an event. Over sensorimotor cortex it accompanies movement, its preparation and its imagery; the rebound above baseline is event-related synchronization (ERS).',
    see: 'source/beamformers',
  },
  mxne: {
    term: 'Mixed-norm estimate (MxNE)',
    definition: 'A sparse inverse solution that penalizes the sum over sources of the L2 norm of each source time course (an L1/L2 mixed norm): few sources are active, and those that are have smooth, full time courses.',
    see: 'source/sparse-bayesian',
  },
  'gamma-map': {
    term: 'Gamma-MAP',
    definition: 'A hierarchical Bayesian inverse method: each source has its own prior variance (γ), estimated from the data by maximizing the evidence; most γ shrink to zero, leaving a sparse set of active sources.',
    see: 'source/sparse-bayesian',
  },
  parcellation: {
    term: 'Parcellation (atlas)',
    definition: 'A division of the cortex into labelled regions (ROIs), anatomical (from gyri and sulci, e.g. Desikan–Killiany, Destrieux) or functional (from connectivity or multimodal data, e.g. Schaefer, HCP-MMP). Source analyses use it to reduce thousands of sources to one time course per region.',
    see: 'source/roi-extraction',
  },
  'sign-flip': {
    term: 'Sign flip (ROI)',
    definition: 'With sources oriented normal to the folded cortex, sources on opposite walls of a sulcus point in opposite directions, and their estimates have opposite signs for the same activity. A sign flip multiplies each source by ±1 (the sign of its normal against the label’s dominant orientation) before averaging, so they do not cancel.',
    see: 'source/roi-extraction',
  },
  'imaginary-coherency': {
    term: 'Imaginary coherency',
    definition: 'The imaginary part of the complex coherency of two signals. Instantaneous mixing (volume conduction, source leakage) only adds to the real part, so a non-zero imaginary part reveals an interaction with a time lag; zero-lag interactions are missed.',
    see: 'source/source-connectivity',
  },
  wpli: {
    term: 'Weighted phase-lag index (wPLI)',
    definition: 'A phase-synchronization measure built from the imaginary part of the cross-spectrum, weighted by its magnitude: |mean Im(S_xy)| / mean |Im(S_xy)|. Like imaginary coherency it ignores zero-lag mixing; the weighting makes it more robust to noise than the unweighted phase-lag index, because cross-spectra whose imaginary part is near zero (and easily flipped in sign by noise) count little.',
    see: 'source/source-connectivity',
  },
  'leakage-correction': {
    term: 'Leakage correction (orthogonalization)',
    definition: 'Removing from one source time course the part that is a zero-lag copy of another before computing connectivity: pairwise, by keeping only the component orthogonal to the other signal at each time point (Hipp et al.), or for all regions at once (symmetric multivariate orthogonalization, Colclough et al.).',
    see: 'source/source-connectivity',
  },
  'cluster-permutation': {
    term: 'Cluster-based permutation test',
    definition: 'A test that controls the familywise error rate over many sources, channels or time points: neighbours exceeding a cluster-forming threshold are grouped, each cluster is scored (e.g. summed t), and its p-value is the share of random permutations (sign flips for a one-sample test) whose largest cluster score is as large.',
    see: 'statistics/cluster-permutation',
  },
  fwer: {
    term: 'Familywise error rate (FWER)',
    definition: 'The probability of at least one false positive among all the tests of an analysis (e.g. all sources). Bonferroni, maximum-statistic permutation tests and cluster tests control it at, typically, 5%.',
    see: 'statistics/multiple-comparisons',
  },
  morphing: {
    term: 'Morphing (source space)',
    definition: 'Mapping a source estimate from an individual cortex onto a template such as fsaverage, through the alignment of the two cortical surfaces on a sphere by their folding patterns, so that participants can be averaged and compared source by source.',
    see: 'source/source-group-stats',
  },
  /* source/minimum-norm + noise-covariance */
  'minimum-norm-estimate': {
    term: 'Minimum-norm estimate (MNE)',
    definition: 'The distributed source estimate that explains the (whitened) data with the smallest total source power, traded against the fit by a regularization parameter λ². Linear: one operator, computed from the leadfield and the noise covariance, applied to every time point.',
    see: 'source/minimum-norm',
  },
  'depth-weighting': {
    term: 'Depth weighting',
    definition: 'Giving each source a prior variance that grows as its leadfield weakens (in MNE, the inverse of the leadfield norm raised to the power 2 × 0.8), so that a minimum-norm estimate does not put every source in the superficial cortex nearest the electrodes. A heuristic: it moves peaks but does not make them exact.',
    see: 'source/minimum-norm',
  },
  dspm: {
    term: 'dSPM',
    definition: 'Dynamic statistical parametric mapping: a minimum-norm estimate divided, at each source, by the standard deviation that noise alone would give there, so that values are signal-to-noise ratios (like z-scores). Removes the superficial bias of MNE but overcorrects toward deep sources.',
    see: 'source/minimum-norm',
  },
  sloreta: {
    term: 'sLORETA',
    definition: 'Standardized low-resolution electromagnetic tomography: a minimum-norm estimate divided, at each source, by the standard deviation it would have if the data were noise plus random sources everywhere (the diagonal of the resolution matrix). Zero peak localization error for any single source without noise.',
    see: 'source/minimum-norm',
  },
  eloreta: {
    term: 'eLORETA',
    definition: 'Exact low-resolution electromagnetic tomography: a weighted minimum-norm estimate whose source weights are found iteratively so that the estimate itself, not a rescaled version, has zero peak localization error for any single noiseless source. Values stay in current units.',
    see: 'source/minimum-norm',
  },
  'noise-covariance': {
    term: 'Noise covariance',
    definition: 'The channel-by-channel covariance of everything in the recordings that is not the signal of interest (sensor noise and background brain activity), usually estimated from a pre-stimulus baseline. Minimum-norm methods use it to whiten the data and leadfield and to set the noise level that dSPM divides by.',
    see: 'source/noise-covariance',
  },
  whitening: {
    term: 'Whitening (prewhitening)',
    definition: 'Multiplying the data by a matrix W with WᵀW = C⁻¹ (C the noise covariance), so that noise becomes uncorrelated with unit variance on every channel. With a correct C, whitened baseline data have a variance of about 1; after an average reference the null dimension is dropped.',
    see: 'source/noise-covariance',
  },
  'covariance-shrinkage': {
    term: 'Covariance shrinkage',
    definition: 'Replacing a covariance estimated from few samples by a weighted mix of it and a simple target (usually a scaled identity): C = (1 − α)·S + α·tr(S)/n·I. The weight α is set analytically (Ledoit–Wolf) or by cross-validation. Fixes the too-small eigenvalues of a noisy estimate.',
    see: 'source/noise-covariance',
  },
  /* end source/minimum-norm + noise-covariance */
  /* source/dipole-fitting + source/music */
  'equivalent-current-dipole': {
    term: 'Equivalent current dipole (ECD)',
    definition: 'A single current dipole whose scalp field matches that of an extended active region. Its position lies near the region’s centre (deeper if the region is curved) and its moment is the vector sum of the region’s currents, smaller than their total when currents on opposite walls of a sulcus cancel.',
    see: 'source/dipole-fitting',
  },
  'goodness-of-fit': {
    term: 'Goodness of fit (GOF)',
    definition: 'In dipole fitting, the share of the data variance explained by the model: 1 − ‖residual‖²/‖data‖², usually on whitened data. It always increases with more dipoles and cannot exceed the share of the data that is not noise, so a high GOF does not show that the model is right.',
    see: 'source/dipole-fitting',
  },
  'model-order': {
    term: 'Model order',
    definition: 'The number of sources (dipoles) a parametric model assumes. It has to be chosen before fitting; too few dipoles move the fitted ones to compromise positions, too many fit noise. Residual variance against the noise level, and the eigenvalues of the data, guide the choice.',
    see: 'source/dipole-fitting',
  },
  'signal-subspace': {
    term: 'Signal subspace',
    definition: 'The span of the few spatial patterns (eigenvectors of the data covariance with eigenvalues above the noise) that contain the signal. With uncorrelated sources its dimension equals their number; perfectly correlated sources share one dimension.',
    see: 'source/music',
  },
  music: {
    term: 'MUSIC',
    definition: 'Multiple signal classification: scans every source position for how well its leadfield fits into the signal subspace of the data (the subspace correlation, 1 = inside it). Peaks mark sources; RAP-MUSIC finds them one at a time, projecting each out before the next scan.',
    see: 'source/music',
  },
  /* end source/dipole-fitting + source/music */
  /* design-recording/experimental-design + design-recording/triggers-timing */
  'statistical-power': {
    term: 'Statistical power',
    definition: 'The probability that a study finds a statistically significant effect when the effect exists. In EEG it depends on the effect size, the number of participants, the number of trials per participant and how much the effect varies between participants.',
    see: 'design-recording/experimental-design',
  },
  'hillyard-principle': {
    term: 'Hillyard principle',
    definition: 'Luck’s name for the rule of comparing ERPs elicited by physically identical stimuli, varying only the psychological condition (for example which location is attended), so that a difference cannot come from the stimuli themselves.',
    see: 'design-recording/experimental-design',
  },
  'stim-channel': {
    term: 'Stim (trigger) channel',
    definition: 'A channel recorded with the EEG that holds the integer code on the trigger input at each sample, 0 between events. mne.find_events() turns its steps into events.',
    see: 'design-recording/triggers-timing',
  },
  photodiode: {
    term: 'Photodiode',
    definition: 'A light sensor placed on the screen over a patch that changes with the stimulus and recorded as an extra channel, so that the time the light actually appears can be measured on every trial.',
    see: 'design-recording/triggers-timing',
  },
  'timing-accuracy-precision': {
    term: 'Timing accuracy and precision',
    definition: 'Accuracy is the constant error (lag) between the trigger and the stimulus; it can be corrected by shifting every event. Precision is the trial-to-trial variability (jitter); it cannot be corrected afterwards unless each trial’s onset was measured.',
    see: 'design-recording/triggers-timing',
  },
  /* end design-recording/experimental-design + design-recording/triggers-timing */
  /* design-recording/digitization + design-recording/formats-bids */
  'eeg-bids': {
    term: 'EEG-BIDS',
    definition: 'The EEG extension of the Brain Imaging Data Structure: a standard for naming and organizing the files of an EEG dataset (sub-01/eeg/sub-01_task-x_eeg.edf …) and for describing it in sidecar files (JSON and TSV), so that people and software can use it without asking.',
    see: 'design-recording/formats-bids',
  },
  sidecar: {
    term: 'Sidecar file',
    definition: 'In BIDS, a small text file stored next to a data file with the same name and a different suffix, holding its metadata: _eeg.json (amplifier, reference, filters), _channels.tsv, _events.tsv, _electrodes.tsv.',
    see: 'design-recording/formats-bids',
  },
  edf: {
    term: 'EDF / BDF',
    definition: 'European Data Format: an open file format that stores each channel as 16-bit integers (EDF; 24-bit in BioSemi’s BDF variant) with a physical minimum and maximum in the header that convert them to volts. EDF+ adds annotations.',
    see: 'design-recording/formats-bids',
  },
  'physical-range': {
    term: 'Physical range (EDF)',
    definition: 'The physical minimum and maximum written for each channel of an EDF/BDF file: the voltages that the smallest and largest integers stand for. The range divided by the number of integer steps (65 535 for EDF) is the resolution; data outside it are clipped.',
    see: 'design-recording/formats-bids',
  },
  /* end design-recording/digitization + design-recording/formats-bids */
  /* design-recording/hardware + design-recording/montages */
  'electrode-impedance': {
    term: 'Electrode impedance',
    definition: 'The opposition of the electrode–gel–skin junction to an alternating current, usually measured at a few tens of Hz and quoted in kΩ. Most of it sits in the outer layer of the skin, which abrasion or gel soaking lowers. What matters is how it compares with the amplifier’s input impedance and how much it differs between electrodes.',
    see: 'design-recording/hardware',
  },
  'cmrr': {
    term: 'Common-mode rejection (CMRR)',
    definition: 'How strongly a differential amplifier suppresses a voltage that is common to both inputs, expressed as the ratio of differential to common-mode gain in dB (100 dB = a factor of 100 000). The rejection of the whole recording is lower than the amplifier’s own when the electrode impedances differ.',
    see: 'design-recording/hardware',
  },
  'driven-right-leg': {
    term: 'Driven right leg (DRL)',
    definition: 'A feedback circuit that senses the common-mode voltage of the body on the recording electrodes and drives it back towards the amplifier’s common through an extra electrode, reducing line interference. BioSemi’s CMS/DRL pair is a variant: CMS is the sensing point to which every channel is recorded.',
    see: 'design-recording/hardware',
  },
  'active-electrode': {
    term: 'Active electrode',
    definition: 'An electrode with an amplifier (a buffer) mounted on it, so the lead to the amplifier is driven by a low impedance and picks up little interference from cable movement or nearby mains wiring. Passive electrodes are plain metal contacts whose high-impedance leads pick up more.',
    see: 'design-recording/hardware',
  },
  'skin-potential': {
    term: 'Skin potential',
    definition: 'A slowly varying voltage across the skin, generated mostly by sweat glands and the outer skin layer. It adds low-frequency noise and drift to EEG, more in warm rooms and at high-impedance (unabraded) electrodes.',
    see: 'design-recording/hardware',
  },
  'dc-offset': {
    term: 'DC offset (electrode)',
    definition: 'The constant voltage between an electrode and the amplifier common caused by half-cell and skin potentials, typically tens of mV, a thousand times larger than EEG. DC-coupled amplifiers record it and need a wide input range; AC-coupled ones remove it with a hardware high-pass filter.',
    see: 'design-recording/hardware',
  },
  'ten-twenty-system': {
    term: '10-20 system',
    definition: 'The international scheme for placing EEG electrodes at 10% and 20% steps of the distances between nasion, inion and the preauricular points, with names that give the region (Fp, F, C, P, O, T) and side (odd = left, even = right, z = midline). The 10-10 and 10-5 systems subdivide the same lines into finer steps.',
    see: 'design-recording/montages',
  },
  'montage-layout': {
    term: 'Montage (electrode layout)',
    definition: 'The set and positions of electrodes recorded, such as a 32-channel 10-10 subset or a 128-channel geodesic net. In clinical EEG, montage also means the set of channel pairs displayed (bipolar or referential).',
    see: 'design-recording/montages',
  },
  'spatial-aliasing': {
    term: 'Spatial aliasing',
    definition: 'The error from sampling the scalp potential with electrodes too far apart for its finest detail: the interpolated map misses or misplaces features and their energy appears as broader, false patterns, the spatial counterpart of temporal aliasing.',
    see: 'design-recording/montages',
  },
  /* end design-recording/hardware + design-recording/montages */
  /* analysis/envelope-correlation + analysis/directed-connectivity */
  'amplitude-envelope-correlation': {
    term: 'Amplitude envelope correlation (AEC)',
    definition: 'The correlation over time between the amplitude envelopes (or log power) of two band-limited signals. It detects co-fluctuations of power regardless of phase, and is inflated by volume conduction unless the signals are orthogonalized first.',
    see: 'analysis/envelope-correlation',
  },
  orthogonalization: {
    term: 'Orthogonalization (leakage correction)',
    definition: 'Removing from one signal the part that has the same phase as another (zero-lag, linear mixing) before computing their connectivity, as in pairwise envelope orthogonalization (Hipp et al., 2012). It also removes true zero-lag coupling.',
    see: 'analysis/envelope-correlation',
  },
  'granger-causality': {
    term: 'Granger causality',
    definition: 'Signal Y Granger-causes X if the past of Y improves the prediction of X beyond what the past of X (and of other modelled signals) already provides. Measured as the log ratio of the prediction-error variances without and with Y. It is a statement about prediction, not physical causation.',
    see: 'analysis/directed-connectivity',
  },
  mvar: {
    term: 'Multivariate autoregressive (MVAR) model',
    definition: 'A model in which each signal at time t is a weighted sum of the past values (up to a model order p) of all signals, plus noise. Granger causality, PDC and DTF are computed from its coefficients and residual covariance.',
    see: 'analysis/directed-connectivity',
  },
  pdc: {
    term: 'Partial directed coherence (PDC)',
    definition: 'A frequency-domain measure of directed influence built from the coefficients of an MVAR model (Baccalá & Sameshima, 2001), so that it reflects direct connections only; it is normalized by all the outflow of the source.',
    see: 'analysis/directed-connectivity',
  },
  dtf: {
    term: 'Directed transfer function (DTF)',
    definition: 'A frequency-domain measure of directed influence from the transfer function of an MVAR model (Kamiński & Blinowska, 1991), normalized by all the inflow to the target. It reflects direct and indirect (cascade) influences.',
    see: 'analysis/directed-connectivity',
  },
  'time-reversed-granger': {
    term: 'Time-reversed Granger causality (TRGC)',
    definition: 'A robustness check that compares net Granger causality on the original data with net Granger causality on the time-reversed data. Directions created by mixing or unequal noise tend to keep their sign after reversal; genuine time-lagged influences flip (Haufe et al., 2013).',
    see: 'analysis/directed-connectivity',
  },
  /* end analysis/envelope-correlation + analysis/directed-connectivity */
  /* analysis/graph-metrics + analysis/compare-connectivity */
  'graph-density': {
    term: 'Graph density',
    definition: 'The fraction of all possible edges that a graph contains: 2m / (n(n − 1)) for m edges between n nodes. Most graph metrics change with density alone, so graphs are compared at equal density or with metrics normalized against random graphs of the same density.',
    see: 'analysis/graph-metrics',
  },
  'proportional-threshold': {
    term: 'Proportional (density) threshold',
    definition: 'Turning a connectivity matrix into a graph by keeping a fixed fraction of its strongest edges (for example the top 10%), so that every graph has the same density whatever its overall level of connectivity.',
    see: 'analysis/graph-metrics',
  },
  'clustering-coefficient': {
    term: 'Clustering coefficient',
    definition: 'For one node, the fraction of pairs of its neighbours that are themselves connected (the density of triangles around it); averaged over nodes for a whole graph. In a random graph it equals the density.',
    see: 'analysis/graph-metrics',
  },
  'characteristic-path-length': {
    term: 'Characteristic path length',
    definition: 'The average, over all pairs of nodes, of the smallest number of edges (or, in weighted graphs, the smallest total length) needed to go from one to the other. Global efficiency is the average of its inverse, which stays defined when the graph falls apart.',
    see: 'analysis/graph-metrics',
  },
  'small-world': {
    term: 'Small-world network',
    definition: 'A graph that is much more clustered than a random graph of the same size and density, while its path length is nearly as short (Watts & Strogatz, 1998). Summarized by the small-world index σ = (C/C_rand)/(L/L_rand) > 1. Thresholded EEG correlation and coherence graphs are almost always small-world, partly because of volume conduction.',
    see: 'analysis/graph-metrics',
  },
  modularity: {
    term: 'Modularity',
    definition: 'How well a graph divides into communities (modules) with many edges within them and few between them, compared with a random graph with the same degrees; Q ranges up to 1 and is maximized by algorithms such as Louvain.',
    see: 'analysis/graph-metrics',
  },
  'minimum-spanning-tree': {
    term: 'Minimum spanning tree (MST)',
    definition: 'The tree that connects all n nodes with n − 1 edges and no loops, chosen to include the strongest connections (a maximum spanning tree of the connectivity weights). It gives every graph the same number of edges, avoiding the choice of a threshold (Tewarie et al., 2015).',
    see: 'analysis/graph-metrics',
  },
  /* end analysis/graph-metrics + analysis/compare-connectivity */
  /* analysis/connectivity-intro + analysis/coherence + analysis/phase-synchrony */
  'functional-connectivity': {
    term: 'Functional connectivity',
    definition: 'A statistical dependence between signals recorded at different places, such as coherence, phase synchrony or amplitude-envelope correlation, without a claim about which region influences which (Friston, 2011). In sensor-level EEG it is confounded by volume conduction and by the reference.',
    see: 'analysis/connectivity-intro',
  },
  'effective-connectivity': {
    term: 'Effective connectivity',
    definition: 'The directed influence that one neural population exerts on another, estimated with a model of how the signals are generated (for example dynamic causal modelling), as opposed to the statistical dependence measured by functional connectivity.',
    see: 'analysis/connectivity-intro',
  },
  coherence: {
    term: 'Coherence',
    definition: 'The magnitude of the coherency of two signals at one frequency: the mean cross-spectrum over epochs divided by the square root of the product of the mean power spectra. From 0 (no consistent phase and amplitude relation) to 1. Raised by volume conduction and the reference, which add zero-lag correlation. Some software reports its square (magnitude-squared coherence).',
    see: 'analysis/coherence',
  },
  'lagged-coherence': {
    term: 'Lagged coherence',
    definition: 'Pascual-Marqui’s measure Im(C)² / (1 − Re(C)²) for the complex coherency C: the squared imaginary part, rescaled by the variance left once the zero-lag (real) part is removed, so a lagged interaction is not underestimated when strong zero-lag mixing is also present.',
    see: 'analysis/coherence',
  },
  'phase-locking-value': {
    term: 'Phase-locking value (PLV)',
    definition: 'The length of the mean, over epochs, of the unit phasors of the phase difference between two signals at one frequency: 0 when the phase difference is random, 1 when it is constant. Ignores amplitude; biased upward with few epochs; sensitive to zero-lag mixing (Lachaux et al., 1999).',
    see: 'analysis/phase-synchrony',
  },
  'phase-lag-index': {
    term: 'Phase-lag index (PLI)',
    definition: 'The absolute mean, over epochs, of the sign of the phase difference between two signals (the sign of the imaginary part of the cross-spectrum): how consistently one signal leads the other. Zero-lag mixing does not raise it, but noise near 0° and 180° flips signs easily (Stam et al., 2007).',
    see: 'analysis/phase-synchrony',
  },
  'pairwise-phase-consistency': {
    term: 'Pairwise phase consistency (PPC)',
    definition: 'The mean cosine of the difference between the phases of all pairs of epochs (or trials): an unbiased estimator of the squared phase-locking value, so it does not depend on the number of epochs. Can be slightly negative by chance (Vinck et al., 2010).',
    see: 'analysis/phase-synchrony',
  },
  /* end analysis/connectivity-intro + analysis/coherence + analysis/phase-synchrony */
  /* begin analysis/mass-univariate-glm + analysis/overlap-correction */
  rerp: {
    term: 'Regression ERP (rERP)',
    definition: 'An ERP waveform estimated by regressing the single trials on predictors, one regression per time point (and channel), instead of averaging (Smith & Kutas, 2015). With one dummy-coded predictor per condition the rERPs are the condition averages; continuous predictors give slope waveforms (µV per unit of the predictor).',
    see: 'analysis/mass-univariate-glm',
  },
  'design-matrix': {
    term: 'Design matrix',
    definition: 'The matrix X of a linear model: one row per observation (trial, or sample in a time-expanded model) and one column per predictor. The estimated coefficients are (XᵀX)⁻¹XᵀY, and what each coefficient means depends entirely on how the columns are coded.',
    see: 'analysis/mass-univariate-glm',
  },
  'dummy-coding': {
    term: 'Dummy, treatment and effect coding',
    definition: 'Ways to turn a categorical factor into predictor columns. Dummy coding: one 0/1 column per level, no intercept, betas = level means. Treatment coding: an intercept plus 0/1 columns for all but a reference level, betas = differences from the reference. Effect (sum) coding: ±1 columns, intercept = mean of the level means. The fit is identical; the betas answer different questions.',
    see: 'analysis/mass-univariate-glm',
  },
  vif: {
    term: 'Variance inflation factor (VIF)',
    definition: 'How much the sampling variance of one regression coefficient is inflated because its predictor is correlated with the other predictors: 1/(1 − R²), with R² from regressing that predictor on the others. A VIF of 4 means the estimate is as noisy as it would be with a quarter of the trials in an uncorrelated design.',
    see: 'analysis/mass-univariate-glm',
  },
  'time-expanded-design': {
    term: 'Time-expanded design (deconvolution)',
    definition: 'A regression on the continuous EEG in which every predictor is copied into one column per time lag, so that each event adds its whole response waveform to the samples that follow it. Responses to events that overlap in time are then estimated jointly, by least squares, instead of being averaged together (overlap correction; Smith & Kutas, 2015; Ehinger & Dimigen, 2019).',
    see: 'analysis/overlap-correction',
  },
  /* end analysis/mass-univariate-glm + analysis/overlap-correction */
  /* begin analysis/pac + analysis/compare-pac */
  pac: {
    term: 'Phase-amplitude coupling (PAC)',
    definition: 'A form of cross-frequency coupling in which the amplitude of faster activity varies with the phase of a slower rhythm, e.g. high-gamma power that is largest at the trough of theta. Measured from the phase of one band-passed signal and the amplitude envelope of another.',
    see: 'analysis/pac',
  },
  comodulogram: {
    term: 'Comodulogram',
    definition: 'A map of a coupling measure (e.g. the modulation index) over many pairs of phase frequency (x axis) and amplitude frequency (y axis). Every cell is a separate test, so a comodulogram needs a correction for multiple comparisons.',
    see: 'analysis/pac',
  },
  'modulation-index': {
    term: 'Modulation index (MI, Tort)',
    definition: 'A phase-amplitude coupling measure: the mean amplitude in each of N phase bins is normalized to a distribution, and its Kullback–Leibler divergence from the uniform distribution is divided by log N. 0 when the amplitude does not depend on phase (Tort et al., 2010).',
    see: 'analysis/pac',
  },
  'mean-vector-length': {
    term: 'Mean vector length (MVL)',
    definition: 'A phase-amplitude coupling measure: the length of the average of the complex values A·e^(iφ), amplitude times phase (Canolty et al., 2006). It scales with the amplitude, so it is normalized, debiased or z-scored against surrogates before comparisons.',
    see: 'analysis/pac',
  },
  'surrogate-data': {
    term: 'Surrogate data',
    definition: 'Artificial data built from the real data so that one property (e.g. the timing relation between phase and amplitude) is destroyed while others (spectra, amplitude distribution) are kept; the measure computed on many surrogates gives its distribution under the null hypothesis.',
    see: 'analysis/pac',
  },
  /* end analysis/pac + analysis/compare-pac */
  /* begin analysis/single-trial-models + analysis/temporal-response-functions */
  'two-level-model': {
    term: 'Two-level (hierarchical) model',
    definition: 'A group analysis in two stages: a regression is fitted to each participant’s single trials (first level), and the participants’ coefficients are then tested or modelled across participants (second level). The approach of LIMO EEG; also called the summary-statistics approach.',
    see: 'analysis/single-trial-models',
  },
  'mixed-effects-model': {
    term: 'Linear mixed-effects model',
    definition: 'A regression with fixed effects, shared by all participants (or items), and random effects, deviations of each participant from them, with their variances estimated from the data. Fitted to all single trials at once, usually by (restricted) maximum likelihood.',
    see: 'analysis/single-trial-models',
  },
  'partial-pooling': {
    term: 'Partial pooling (shrinkage)',
    definition: 'Estimating each participant’s effect as a compromise between their own data and the group: noisy estimates (few trials, much noise) are pulled more towards the group mean. A mixed model’s predictions of the random effects (BLUPs) are partially pooled; no pooling fits each participant alone, complete pooling ignores participants.',
    see: 'analysis/single-trial-models',
  },
  'trimmed-mean': {
    term: 'Trimmed mean',
    definition: 'The mean after removing a fixed proportion (often 20%) of the smallest and the largest values; a robust estimate of the centre. Its one-sample t-test (Tukey–McLaughlin; Yuen’s test for two groups) takes the standard error from the winsorized variance.',
    see: 'analysis/single-trial-models',
  },
  trf: {
    term: 'Temporal response function (TRF)',
    definition: 'The linear filter that maps a continuous stimulus feature (e.g. the speech envelope) onto the EEG over a range of time lags, estimated by regularized regression; like an ERP obtained without discrete events.',
    see: 'analysis/temporal-response-functions',
  },
  'encoding-model': {
    term: 'Encoding (forward) model',
    definition: 'A model that predicts the brain signal from the stimulus, e.g. a TRF predicting each EEG channel from the speech envelope. Its weights are interpretable as responses (unlike a decoder’s). Not to be confused with the forward model of source analysis.',
    see: 'analysis/temporal-response-functions',
  },
  'decoding-model': {
    term: 'Decoding (backward) model',
    definition: 'A model that reconstructs the stimulus (or classifies the condition) from many channels and lags at once. It usually predicts better than an encoding model, but its weights also cancel noise and are not maps of brain activity; transform them into patterns (Haufe et al., 2014) before interpreting them.',
    see: 'analysis/temporal-response-functions',
  },
  'ridge-regression': {
    term: 'Ridge regression',
    definition: 'Least-squares regression with a penalty λ on the sum of squared weights, w = (XᵀX + λI)⁻¹Xᵀy: stabilizes the weights when predictors are many or correlated (e.g. neighbouring time lags), at the cost of shrinking them. λ is chosen by cross-validation.',
    see: 'analysis/temporal-response-functions',
  },
  'nested-cross-validation': {
    term: 'Nested cross-validation',
    definition: 'Cross-validation with two loops: the inner loop chooses a hyperparameter (e.g. λ) on the training data only, the outer loop tests the resulting model on data that played no part in that choice. Gives an unbiased estimate of accuracy; picking the hyperparameter from the curve that reports accuracy does not.',
    see: 'analysis/temporal-response-functions',
  },
  'activation-pattern': {
    term: 'Activation pattern (Haufe transformation)',
    definition: 'The forward-model counterpart of a decoder’s weights: A = Cov(X)·w / Var(ŝ), the covariance of each channel with the decoded signal. Unlike the weights, patterns show where the decoded signal is in the data (Haufe et al., 2014).',
    see: 'analysis/temporal-response-functions',
  },
  /* end analysis/single-trial-models + analysis/temporal-response-functions */
  /* begin analysis/decoding + analysis/temporal-generalization */
  'time-resolved-decoding': {
    term: 'Time-resolved decoding (MVPA)',
    definition: 'Training a classifier on the pattern across channels at each time point and testing it on held-out trials. The resulting time course of cross-validated accuracy (or AUC) says when the conditions can be told apart from the scalp pattern, not where or how.',
    see: 'analysis/decoding',
  },
  'cross-validation': {
    term: 'Cross-validation',
    definition: 'Estimating how well a model predicts new data by fitting it on part of the trials and scoring it on the rest, rotating so that every trial is tested once (k-fold) or repeatedly (repeated random splits). Everything that is fitted, including scaling, must be fitted inside the training part.',
    see: 'analysis/decoding',
  },
  'roc-auc': {
    term: 'ROC AUC',
    definition: 'Area under the receiver operating characteristic curve: the probability that a randomly chosen trial of class 1 gets a higher classifier score than a randomly chosen trial of class 0. Chance is 0.5 whatever the class balance, and it uses the graded scores rather than hard decisions.',
    see: 'analysis/decoding',
  },
  'shrinkage-lda': {
    term: 'Shrinkage LDA',
    definition: 'Linear discriminant analysis whose covariance estimate is pulled toward a scaled identity matrix, with the amount chosen analytically (Ledoit–Wolf). Stable with many channels and few trials; the usual first choice for ERP decoding (Blankertz et al., 2011).',
    see: 'analysis/decoding',
  },
  'pseudo-trials': {
    term: 'Pseudo-trials',
    definition: 'Averages of small random groups of same-class trials, used as the samples for decoding. Averaging raises the signal-to-noise ratio of each sample at the cost of fewer samples; the groups must be formed within the training and test sets separately.',
    see: 'analysis/decoding',
  },
  'chance-level': {
    term: 'Chance level (decoding)',
    definition: 'The expected score of random guessing: 50% accuracy or 0.5 AUC for two balanced classes, whatever the number of trials. The number of trials changes how widely chance scores scatter around it, and so the score needed to show above-chance decoding: with few trials a single participant’s 60% can be noise (Combrisson & Jerbi, 2015). Test against a binomial threshold or a permutation null, not against 50%.',
    see: 'analysis/decoding',
  },
  'temporal-generalization': {
    term: 'Temporal generalization',
    definition: 'Training a classifier at one time and testing it at every other time, giving a train-time × test-time matrix of scores. A narrow diagonal means the code keeps changing; a square means one code is sustained (King & Dehaene, 2014).',
    see: 'analysis/temporal-generalization',
  },
  /* end analysis/decoding + analysis/temporal-generalization */
  /* begin analysis/rsa + analysis/compare-classifiers */
  rdm: {
    term: 'Representational dissimilarity matrix (RDM)',
    definition: 'A conditions × conditions matrix whose cells are the distances between the brain patterns evoked by each pair of conditions. It summarizes what a representation distinguishes without reference to channels, so RDMs from EEG, fMRI, behaviour and models can be compared directly (Kriegeskorte et al., 2008).',
    see: 'analysis/rsa',
  },
  rsa: {
    term: 'Representational similarity analysis (RSA)',
    definition: 'Testing hypotheses about a representation by comparing its RDM with model RDMs (or with RDMs from another modality) using a rank correlation, instead of comparing activity patterns channel by channel.',
    see: 'analysis/rsa',
  },
  crossnobis: {
    term: 'Crossnobis distance',
    definition: 'The cross-validated Mahalanobis distance: the product of a pattern difference measured in one data split and the same difference in another split, after whitening by the noise covariance. Noise is independent across splits, so its expected value is zero when the patterns are equal, unlike any squared distance (Walther et al., 2016).',
    see: 'analysis/rsa',
  },
  'noise-ceiling': {
    term: 'Noise ceiling',
    definition: 'The range of model fit that the true model could reach given the noise in the data, estimated from how well each participant’s RDM matches the group mean RDM (upper bound: group mean including that participant; lower bound: excluding them). A model reaching the lower bound explains as much as the data allow (Nili et al., 2014).',
    see: 'analysis/rsa',
  },
  'kendall-tau-a': {
    term: 'Kendall’s τa',
    definition: 'A rank correlation that counts concordant minus discordant pairs of pairs, divided by all pairs, without correcting for ties. Recommended for comparing RDMs with models that predict ties (e.g. two-category models), because tie-corrected coefficients reward such models unduly (Nili et al., 2014).',
    see: 'analysis/rsa',
  },
  'data-leakage': {
    term: 'Data leakage (decoding)',
    definition: 'Any route by which information from the test trials reaches the fitted model: scaling, feature selection or hyperparameter choice on all trials, neighbouring correlated trials split across train and test, or picking the best time point after looking at the scores. It inflates accuracy, even on pure noise.',
    see: 'analysis/compare-classifiers',
  },
  'balanced-accuracy': {
    term: 'Balanced accuracy',
    definition: 'The mean of the per-class hit rates. Chance is 1/(number of classes) regardless of class proportions, whereas plain accuracy rewards always guessing the majority class.',
    see: 'analysis/compare-classifiers',
  },
  /* end analysis/rsa + analysis/compare-classifiers */
  /* begin analysis/microstates + analysis/complexity */
  gfp: {
    term: 'Global field power (GFP)',
    definition: 'The spatial standard deviation of the potentials over all electrodes at one time point (with the average reference). It measures the strength of the scalp field, independently of its shape and of the reference.',
    see: 'analysis/microstates',
  },
  microstate: {
    term: 'Microstate',
    definition: 'A period, typically around 100 ms, during which the topography of the scalp field stays nearly constant (up to its polarity) while its strength waxes and wanes; resting EEG is described as a sequence of a few recurring microstate classes.',
    see: 'analysis/microstates',
  },
  'modified-k-means': {
    term: 'Modified k-means',
    definition: 'The clustering used for microstates: k-means on topographies in which a map and its polarity-reversed copy count as the same, so the similarity is the absolute spatial correlation and each centroid is the first principal component of its members.',
    see: 'analysis/microstates',
  },
  gev: {
    term: 'Global explained variance (GEV)',
    definition: 'The share of the variance of the scalp field explained by a set of microstate maps: the squared spatial correlation between each time point and its assigned map, weighted by the squared GFP, summed and divided by the summed squared GFP.',
    see: 'analysis/microstates',
  },
  'back-fitting': {
    term: 'Back-fitting',
    definition: 'Assigning every time point of a recording to the microstate map it correlates with best (ignoring polarity), usually followed by temporal smoothing; durations, occurrences and coverage are computed from the resulting label sequence.',
    see: 'analysis/microstates',
  },
  'sample-entropy': {
    term: 'Sample entropy',
    definition: 'Minus the logarithm of the conditional probability that two segments of a signal that are similar for m samples (within a tolerance r) remain similar at the next sample, excluding self-matches. Low values mean regular, predictable signals.',
    see: 'analysis/complexity',
  },
  'permutation-entropy': {
    term: 'Permutation entropy',
    definition: 'The Shannon entropy of the ordinal patterns (rank orders) of short sequences of samples. It ignores amplitudes and is fast and robust, but depends on the sampling rate and on the spectrum.',
    see: 'analysis/complexity',
  },
  'lempel-ziv-complexity': {
    term: 'Lempel-Ziv complexity (LZC)',
    definition: 'The number of distinct patterns found when a binarized signal is parsed from left to right (Lempel & Ziv, 1976), usually normalized so that a random sequence scores about 1.',
    see: 'analysis/complexity',
  },
  'multiscale-entropy': {
    term: 'Multiscale entropy (MSE)',
    definition: 'Sample entropy computed on successively coarse-grained versions of a signal (means of non-overlapping windows of 1, 2, 3, … samples), giving entropy as a function of time scale. Coarse-graining is a low-pass filter, so the curve depends strongly on the spectrum.',
    see: 'analysis/complexity',
  },
  /* end analysis/microstates + analysis/complexity */
  /* statistics: multiple comparisons, FDR / Bonferroni / maxT, cluster permutation (fork W) */
  fdr: {
    term: 'False discovery rate (FDR)',
    definition: 'The expected proportion of false positives among the tests declared significant (zero when nothing is declared). Controlling it at 5% (Benjamini–Hochberg) allows some false positives in exchange for power, unlike the familywise error rate.',
    see: 'statistics/fdr-bonferroni',
  },
  'max-statistic': {
    term: 'Maximum-statistic (maxT) correction',
    definition: 'A permutation correction that compares each test with the distribution of the largest |t| over all tests in each permutation. It controls the familywise error rate like Bonferroni but adapts to correlation between tests, so its threshold is lower when the tests are correlated.',
    see: 'statistics/fdr-bonferroni',
  },
  'cluster-forming-threshold': {
    term: 'Cluster-forming threshold',
    definition: 'The point-wise statistic (e.g. |t| at p < .05 uncorrected) that a sample must exceed to join a cluster in a cluster-based permutation test. It sets which effects the test is sensitive to (broad and weak, or focal and strong) but is not itself a significance threshold.',
    see: 'statistics/cluster-permutation',
  },
  'weak-fwer': {
    term: 'Weak vs strong FWER control',
    definition: 'Weak control: the familywise error rate is held at α only when there is no effect anywhere. Strong control: it is held for any subset of true null hypotheses, so each significant sample can be trusted on its own. Cluster tests give weak control at the level of samples; Bonferroni, Holm and maxT give strong control.',
    see: 'statistics/multiple-comparisons',
  },
  /* end statistics (fork W) */
  /* statistics: tfce, compare-corrections (fork X) */
  tfce: {
    term: 'Threshold-free cluster enhancement (TFCE)',
    definition: 'A transform of a statistic map in which each point’s score sums, over all thresholds h up to its own value, the extent of the cluster it belongs to raised to E times h raised to H (usually E = 0.5, H = 2). Tested against the permutation distribution of the maximum score, it gives a p-value at every point without a cluster-forming threshold.',
    see: 'statistics/tfce',
  },
  'familywise-power': {
    term: 'Familywise power',
    definition: 'The probability that a mass-univariate analysis finds at least one significant test (or cluster) when an effect is present: the power to detect that there is an effect somewhere, not to delineate it.',
    see: 'statistics/compare-corrections',
  },
  /* end statistics (fork X) */
  /* statistics: small studies, reliability, multiverse (fork Z) */
  'split-half-reliability': {
    term: 'Split-half reliability',
    definition: 'The correlation across participants between scores computed from two halves of each participant’s trials, corrected with the Spearman–Brown formula to the reliability of the full set. Averaging over many random splits (permutation split-half) removes the dependence on one particular split.',
    see: 'statistics/reliability',
  },
  'spearman-brown': {
    term: 'Spearman–Brown formula',
    definition: 'The reliability of a score made k times longer, from the reliability r of the original: kr ÷ (1 + (k − 1)r). With k = 2 it turns the correlation between two half-scores into the reliability of the whole.',
    see: 'statistics/reliability',
  },
  'icc': {
    term: 'Intraclass correlation (ICC)',
    definition: 'A reliability coefficient from an analysis of variance: between-participant variance as a share of total variance. Its forms differ in whether systematic differences between sessions or raters count as error (absolute agreement) or not (consistency), and whether one or the average of k measurements is scored.',
    see: 'statistics/reliability',
  },
  'cronbach-alpha': {
    term: 'Cronbach’s alpha',
    definition: 'Internal consistency of a score made of k parts (items, or parcels of trials): k ÷ (k − 1) × (1 − sum of part variances ÷ variance of the total). It equals the consistency ICC of the average, ICC(3,k).',
    see: 'statistics/reliability',
  },
  'attenuation': {
    term: 'Attenuation (of a correlation)',
    definition: 'The shrinking of an observed correlation by measurement error: the expected observed correlation is the true correlation times √(reliability of x × reliability of y).',
    see: 'statistics/reliability',
  },
  'type-m-error': {
    term: 'Type M error (exaggeration ratio)',
    definition: 'The factor by which a statistically significant estimate overstates the true effect, on average. It is large when power is low: small studies can only reach significance with overestimated effects.',
    see: 'statistics/small-studies',
  },
  'type-s-error': {
    term: 'Type S error',
    definition: 'A statistically significant estimate with the wrong sign. Its probability is negligible at reasonable power but not when the true effect is small relative to the standard error.',
    see: 'statistics/small-studies',
  },
  'winners-curse': {
    term: 'Winner’s curse',
    definition: 'The overestimation of effects that were selected because they passed a threshold, such as p < .05. The first, significant report of an effect tends to be larger than later replications.',
    see: 'statistics/small-studies',
  },
  'publication-bias': {
    term: 'Publication bias',
    definition: 'The selective publication of studies with significant or striking results. A meta-analysis of the published studies then overestimates the effect.',
    see: 'statistics/small-studies',
  },
  'funnel-plot': {
    term: 'Funnel plot',
    definition: 'A scatter plot of each study’s effect size against its sample size or precision. Without bias it is a symmetric funnel around the true effect; a missing corner of small, non-significant studies suggests publication bias or small-study effects.',
    see: 'statistics/small-studies',
  },
  'frontal-alpha-asymmetry': {
    term: 'Frontal alpha asymmetry',
    definition: 'The difference of log alpha power between a right and a left frontal electrode, usually ln(F4) − ln(F3), from resting EEG; positive values are read as relatively greater left frontal activity. Its link with depression has not held up in large samples.',
    see: 'statistics/small-studies',
  },
  'researcher-degrees-of-freedom': {
    term: 'Researcher degrees of freedom',
    definition: 'The many defensible choices in collecting, processing and analysing data. When they are made after seeing the data, they raise the false-positive rate even without any intent to deceive (the garden of forking paths).',
    see: 'statistics/multiverse',
  },
  'specification-curve': {
    term: 'Specification curve',
    definition: 'A plot of the result of every reasonable specification of an analysis, sorted by effect size, with the choices of each specification marked underneath.',
    see: 'statistics/multiverse',
  },
  /* end small studies, reliability, multiverse (fork Z) */
  /* statistics: mixed-models, bayesian, effect-sizes-power (fork Y) */
  'crossed-random-effects': {
    term: 'Crossed random effects',
    definition: 'Random effects of two grouping factors that are not nested in each other, typically participants and items (images, words): every participant sees many items and every item is seen by many participants, so both are sampled from larger populations.',
    see: 'statistics/mixed-models',
  },
  'random-slope': {
    term: 'Random slope',
    definition: 'In a mixed model, a by-participant (or by-item) deviation from the fixed effect of a predictor, such as the condition effect: it lets the effect differ between participants. Leaving it out treats the effect as identical for everyone and makes its standard error too small.',
    see: 'statistics/mixed-models',
  },
  'singular-fit': {
    term: 'Singular fit',
    definition: 'A mixed-model fit in which a variance is estimated at zero (or a correlation at ±1): the data do not support that random effect. Not an error in itself, but a sign that the random-effects structure is more complex than the data can estimate.',
    see: 'statistics/mixed-models',
  },
  reml: {
    term: 'REML',
    definition: 'Restricted (residual) maximum likelihood: estimates the variance components of a mixed model from the likelihood of the residuals after the fixed effects, which removes the downward bias of maximum-likelihood variances. Models that differ in their fixed effects are compared with ML fits, not REML.',
    see: 'statistics/mixed-models',
  },
  'bayes-factor': {
    term: 'Bayes factor',
    definition: 'The ratio of how well two hypotheses predicted the observed data, for example BF₁₀ = p(data | H₁) / p(data | H₀). Values above 1 favour H₁, values below 1 favour H₀; it depends on the prior placed on the effect under H₁.',
    see: 'statistics/bayesian',
  },
  'jzs-prior': {
    term: 'JZS prior',
    definition: 'The Jeffreys–Zellner–Siow default prior of the Bayesian t-test: a Cauchy distribution of width r on the standardized effect δ under H₁ and a Jeffreys prior on the variance. pingouin and JASP use r = 0.707 by default.',
    see: 'statistics/bayesian',
  },
  'credible-interval': {
    term: 'Credible interval',
    definition: 'An interval that contains a parameter with a stated posterior probability (e.g. 95%), given the model, the prior and the data.',
    see: 'statistics/bayesian',
  },
  rope: {
    term: 'ROPE',
    definition: 'Region of practical equivalence: a range of effect sizes around zero considered negligible in practice. The posterior probability inside it, or whether the credible interval falls inside or outside it, supports decisions about the null value.',
    see: 'statistics/bayesian',
  },
  'optional-stopping': {
    term: 'Optional stopping',
    definition: 'Deciding whether to collect more data after looking at the result. With p-values and a fixed α it inflates the false-positive rate; sequential designs plan the looks and the stopping rule in advance.',
    see: 'statistics/bayesian',
  },
  'cohens-d-z': {
    term: 'Cohen’s d_z',
    definition: 'The mean of the within-participant differences divided by their standard deviation: the standardized effect that sets the power of a paired t-test (t = d_z √n).',
    see: 'statistics/effect-sizes-power',
  },
  'cohens-d-av': {
    term: 'Cohen’s d_av',
    definition: 'The mean difference between two conditions divided by the average of their standard deviations; for within-participant designs it ignores the correlation between conditions and is comparable with between-group d.',
    see: 'statistics/effect-sizes-power',
  },
  'partial-eta-squared': {
    term: 'Partial η²',
    definition: 'The proportion of variance attributed to an effect relative to that effect plus its error term; for a paired t-test, t² / (t² + df). Not comparable across designs with different error terms.',
    see: 'statistics/effect-sizes-power',
  },
  /* end mixed-models, bayesian, effect-sizes-power (fork Y) */
  /* rank (fork R) */
  'data-rank': {
    term: 'Rank (of the data)',
    definition: 'The number of independent directions in which the channels vary: the number of non-zero singular values of the channels × samples matrix. A channel that is a combination of others (after a re-reference, an interpolation or the removal of ICA components) adds no direction, so the rank is lower than the number of channels; ICA, whitening and beamformers must use the rank, not the channel count.',
    see: 'preprocessing/referencing',
  },
  /* end rank (fork R) */
  /* visualization (fork VA) */
  'perceptual-colormap': {
    term: 'Perceptually uniform colour map',
    definition: 'A colour map in which equal steps in the data look like equal steps in colour, usually with lightness changing monotonically (e.g. viridis). Rainbow maps such as jet are not: their bright yellow and cyan bands create boundaries that are not in the data.',
    see: 'reporting/visualization',
  },
  'diverging-colormap': {
    term: 'Diverging colour map',
    definition: 'A colour map with a light neutral middle and two hues for values below and above it (e.g. RdBu_r, blue–white–red), for signed data such as voltages or baseline-corrected power. Its middle means zero only if the colour limits are symmetric around zero.',
    see: 'reporting/visualization',
  },
  'butterfly-plot': {
    term: 'Butterfly plot',
    definition: 'All channels of an ERP overlaid on one time axis, often with the global field power below, to show when the scalp field is strong before choosing channels or times.',
    see: 'reporting/visualization',
  },
  'erp-image': {
    term: 'ERP image',
    definition: 'An image with one row per single trial and colour for voltage, often sorted by a variable such as response time and smoothed across neighbouring rows, with the average below (Jung et al., 2001; mne.viz.plot_epochs_image).',
    see: 'reporting/visualization',
  },
  'within-subject-ci': {
    term: 'Within-participant confidence interval',
    definition: 'An interval for a condition mean that leaves out the variability between participants’ overall levels, which does not affect comparisons between conditions measured in the same participants (Cousineau, 2005, with Morey’s 2008 correction). It describes the precision of condition differences, not of the absolute level.',
    see: 'reporting/visualization',
  },
  /* end visualization (fork VA) */
  /* deep learning & foundation models */
  'deep-network': {
    term: 'Deep neural network',
    definition: 'A classifier or regression model made of many stacked layers of learned filters and nonlinearities, trained end to end from raw or lightly preprocessed data. For EEG, mostly convolutional networks (EEGNet, ShallowConvNet, Deep4) and, more recently, transformers.',
    see: 'deep-learning/supervised-networks',
  },
  'foundation-model': {
    term: 'Foundation model',
    definition: 'A large model pretrained on a broad body of unlabelled data, usually with self-supervised learning, and then adapted to many downstream tasks with little labelled data. EEG foundation models are mostly pretrained on thousands of hours of clinical EEG.',
    see: 'deep-learning/foundation-models',
  },
  'self-supervised-learning': {
    term: 'Self-supervised learning',
    definition: 'Training on unlabelled data with a task made from the data itself, such as reconstructing masked parts of a recording or telling matching segments from non-matching ones. Used to pretrain foundation models.',
    see: 'deep-learning/pretraining',
  },
  pretraining: {
    term: 'Pretraining',
    definition: 'The first training stage of a foundation model, on a large dataset with a self-supervised task, before it is adapted to the task of interest. Data seen in pretraining must not reappear in the test set of the downstream task.',
    see: 'deep-learning/pretraining',
  },
  'masked-modeling': {
    term: 'Masked modelling',
    definition: 'A self-supervised task in which parts of the input (patches of EEG) are hidden and the model learns to predict them, either the signal itself (masked reconstruction) or discrete codes assigned to it by a tokenizer (masked token prediction).',
    see: 'deep-learning/pretraining',
  },
  'eeg-patch': {
    term: 'Patch (token)',
    definition: 'A short segment of one channel, typically 0.25 to 1 s, that a transformer treats as one input unit. A 4-s, 64-channel epoch cut into 1-s patches gives 256 tokens.',
    see: 'deep-learning/patches-and-montages',
  },
  embedding: {
    term: 'Embedding',
    definition: 'The vector of numbers a trained network outputs for an input, used as features for a downstream classifier. In a foundation model it is the output of the pretrained encoder, per patch (tokens) or pooled over patches.',
    see: 'deep-learning/adapting',
  },
  'linear-probe': {
    term: 'Linear probe',
    definition: 'Adapting a pretrained model by freezing it and training only a linear classifier on its embeddings. Cheap and hard to overfit, but it only tests what the pretrained features already contain.',
    see: 'deep-learning/adapting',
  },
  'fine-tuning': {
    term: 'Fine-tuning',
    definition: 'Adapting a pretrained model by continuing to train some or all of its weights, together with a new output layer, on the labelled data of the downstream task. Usually better than a linear probe, but slower and easier to overfit.',
    see: 'deep-learning/adapting',
  },
  /* end deep learning & foundation models */
};
