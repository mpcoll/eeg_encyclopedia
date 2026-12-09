/**
 * Central bibliography. Cite in MDX with <Cite id="..." /> and list with
 * <References ids={[...]} />. Every DOI here has been checked against Crossref.
 */
export interface Reference {
  /** Full author list as it should be printed (APA-style). */
  authors: string;
  /** Short form used in in-text citations, e.g. "Cohen" or "Tallon-Baudry et al.". */
  short: string;
  year: number;
  title: string;
  /** Journal or publisher. */
  source: string;
  volume?: string;
  issue?: string;
  pages?: string;
  doi?: string;
  url?: string;
  /** Is it a book (title italicized instead of source)? */
  book?: boolean;
}

export const references: Record<string, Reference> = {
  bruns2004: {
    authors: 'Bruns, A.',
    short: 'Bruns',
    year: 2004,
    title: 'Fourier-, Hilbert- and wavelet-based signal analysis: Are they really different approaches?',
    source: 'Journal of Neuroscience Methods',
    volume: '137',
    issue: '2',
    pages: '321–332',
    doi: '10.1016/j.jneumeth.2004.03.002',
  },
  cohen2014: {
    authors: 'Cohen, M. X.',
    short: 'Cohen',
    year: 2014,
    title: 'Analyzing neural time series data: Theory and practice',
    source: 'MIT Press',
    doi: '10.7551/mitpress/9609.001.0001',
    book: true,
  },
  cohen2019: {
    authors: 'Cohen, M. X.',
    short: 'Cohen',
    year: 2019,
    title: 'A better way to define and describe Morlet wavelets for time-frequency analysis',
    source: 'NeuroImage',
    volume: '199',
    pages: '81–86',
    doi: '10.1016/j.neuroimage.2019.05.048',
  },
  cole2017: {
    authors: 'Cole, S. R., & Voytek, B.',
    short: 'Cole & Voytek',
    year: 2017,
    title: 'Brain oscillations and the importance of waveform shape',
    source: 'Trends in Cognitive Sciences',
    volume: '21',
    issue: '2',
    pages: '137–149',
    doi: '10.1016/j.tics.2016.12.008',
  },
  donoghue2020: {
    authors: 'Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B.',
    short: 'Donoghue et al.',
    year: 2020,
    title: 'Parameterizing neural power spectra into periodic and aperiodic components',
    source: 'Nature Neuroscience',
    volume: '23',
    pages: '1655–1665',
    doi: '10.1038/s41593-020-00744-x',
  },
  goldberger2000: {
    authors: 'Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E.',
    short: 'Goldberger et al.',
    year: 2000,
    title: 'PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals',
    source: 'Circulation',
    volume: '101',
    issue: '23',
    pages: 'e215–e220',
    doi: '10.1161/01.CIR.101.23.e215',
  },
  goupillaud1984: {
    authors: 'Goupillaud, P., Grossmann, A., & Morlet, J.',
    short: 'Goupillaud et al.',
    year: 1984,
    title: 'Cycle-octave and related transforms in seismic signal analysis',
    source: 'Geoexploration',
    volume: '23',
    issue: '1',
    pages: '85–102',
    doi: '10.1016/0016-7142(84)90025-5',
  },
  gramfort2013: {
    authors: 'Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., & Hämäläinen, M.',
    short: 'Gramfort et al.',
    year: 2013,
    title: 'MEG and EEG data analysis with MNE-Python',
    source: 'Frontiers in Neuroscience',
    volume: '7',
    pages: '267',
    doi: '10.3389/fnins.2013.00267',
  },
  grandchamp2011: {
    authors: 'Grandchamp, R., & Delorme, A.',
    short: 'Grandchamp & Delorme',
    year: 2011,
    title: 'Single-trial normalization for event-related spectral decomposition reduces sensitivity to noisy trials',
    source: 'Frontiers in Psychology',
    volume: '2',
    pages: '236',
    doi: '10.3389/fpsyg.2011.00236',
  },
  herrmann2014: {
    authors: 'Herrmann, C. S., Rach, S., Vosskuhl, J., & Strüber, D.',
    short: 'Herrmann et al.',
    year: 2014,
    title: 'Time–frequency analysis of event-related potentials: A brief tutorial',
    source: 'Brain Topography',
    volume: '27',
    issue: '4',
    pages: '438–450',
    doi: '10.1007/s10548-013-0327-5',
  },
  keil2014: {
    authors: 'Keil, A., Debener, S., Gratton, G., Junghöfer, M., Kappenman, E. S., Luck, S. J., Luu, P., Miller, G. A., & Yee, C. M.',
    short: 'Keil et al.',
    year: 2014,
    title: 'Committee report: Publication guidelines and recommendations for studies using electroencephalography and magnetoencephalography',
    source: 'Psychophysiology',
    volume: '51',
    issue: '1',
    pages: '1–21',
    doi: '10.1111/psyp.12147',
  },
  pernet2020: {
    authors: 'Pernet, C., Garrido, M. I., Gramfort, A., Maurits, N., Michel, C. M., Pang, E., Salmelin, R., Schoffelen, J. M., Valdes-Sosa, P. A., & Puce, A.',
    short: 'Pernet et al.',
    year: 2020,
    title: 'Issues and recommendations from the OHBM COBIDAS MEEG committee for reproducible EEG and MEG research',
    source: 'Nature Neuroscience',
    volume: '23',
    pages: '1473–1483',
    doi: '10.1038/s41593-020-00709-0',
  },
  pfurtscheller1999: {
    authors: 'Pfurtscheller, G., & Lopes da Silva, F. H.',
    short: 'Pfurtscheller & Lopes da Silva',
    year: 1999,
    title: 'Event-related EEG/MEG synchronization and desynchronization: Basic principles',
    source: 'Clinical Neurophysiology',
    volume: '110',
    issue: '11',
    pages: '1842–1857',
    doi: '10.1016/S1388-2457(99)00141-8',
  },
  roach2008: {
    authors: 'Roach, B. J., & Mathalon, D. H.',
    short: 'Roach & Mathalon',
    year: 2008,
    title: 'Event-related EEG time-frequency analysis: An overview of measures and an analysis of early gamma band phase locking in schizophrenia',
    source: 'Schizophrenia Bulletin',
    volume: '34',
    issue: '5',
    pages: '907–926',
    doi: '10.1093/schbul/sbn093',
  },
  schalk2004: {
    authors: 'Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R.',
    short: 'Schalk et al.',
    year: 2004,
    title: 'BCI2000: A general-purpose brain-computer interface (BCI) system',
    source: 'IEEE Transactions on Biomedical Engineering',
    volume: '51',
    issue: '6',
    pages: '1034–1043',
    doi: '10.1109/TBME.2004.827072',
  },
  tallonbaudry1996: {
    authors: 'Tallon-Baudry, C., Bertrand, O., Delpuech, C., & Pernier, J.',
    short: 'Tallon-Baudry et al.',
    year: 1996,
    title: 'Stimulus specificity of phase-locked and non-phase-locked 40 Hz visual responses in human',
    source: 'Journal of Neuroscience',
    volume: '16',
    issue: '13',
    pages: '4240–4249',
    doi: '10.1523/JNEUROSCI.16-13-04240.1996',
  },
  tallonbaudry1999: {
    authors: 'Tallon-Baudry, C., & Bertrand, O.',
    short: 'Tallon-Baudry & Bertrand',
    year: 1999,
    title: 'Oscillatory gamma activity in humans and its role in object representation',
    source: 'Trends in Cognitive Sciences',
    volume: '3',
    issue: '4',
    pages: '151–162',
    doi: '10.1016/S1364-6613(99)01299-1',
  },
  torrence1998: {
    authors: 'Torrence, C., & Compo, G. P.',
    short: 'Torrence & Compo',
    year: 1998,
    title: 'A practical guide to wavelet analysis',
    source: 'Bulletin of the American Meteorological Society',
    volume: '79',
    issue: '1',
    pages: '61–78',
    doi: '10.1175/1520-0477(1998)079<0061:APGTWA>2.0.CO;2',
  },
  yuvalgreenberg2008: {
    authors: 'Yuval-Greenberg, S., Tomer, O., Keren, A. S., Nelken, I., & Deouell, L. Y.',
    short: 'Yuval-Greenberg et al.',
    year: 2008,
    title: 'Transient induced gamma-band response in EEG as a manifestation of miniature saccades',
    source: 'Neuron',
    volume: '58',
    issue: '3',
    pages: '429–441',
    doi: '10.1016/j.neuron.2008.03.027',
  },
};

export function getReference(id: string): Reference {
  const r = references[id];
  if (!r) throw new Error(`Unknown reference "${id}" (add it to src/data/references.ts)`);
  return r;
}
