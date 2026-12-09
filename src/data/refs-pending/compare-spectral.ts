/**
 * References added for the "compare-spectral" page while pages are written in parallel. Same format as
 * src/data/references.ts (two-space indent, one entry per key, closing "  },"), merged into it later.
 */
import type { Reference } from '../references';

export const refs: Record<string, Reference> = {
  allen2012: {
    authors: 'Allen, B., Anderson, W. G., Brady, P. R., Brown, D. A., & Creighton, J. D. E.',
    short: 'Allen et al.',
    year: 2012,
    title: 'FINDCHIRP: An algorithm for detection of gravitational waves from inspiraling compact binaries',
    source: 'Physical Review D',
    volume: '85',
    issue: '12',
    pages: '122006',
    doi: '10.1103/PhysRevD.85.122006',
  },
  bronez1992: {
    authors: 'Bronez, T. P.',
    short: 'Bronez',
    year: 1992,
    title: 'On the performance advantage of multitaper spectral analysis',
    source: 'IEEE Transactions on Signal Processing',
    volume: '40',
    issue: '12',
    pages: '2941–2946',
    doi: '10.1109/78.175738',
  },
  kay1981: {
    authors: 'Kay, S. M., & Marple, S. L.',
    short: 'Kay & Marple',
    year: 1981,
    title: 'Spectrum analysis—A modern perspective',
    source: 'Proceedings of the IEEE',
    volume: '69',
    issue: '11',
    pages: '1380–1419',
    doi: '10.1109/PROC.1981.12184',
  },
  bartlett1948: {
    authors: 'Bartlett, M. S.',
    short: 'Bartlett',
    year: 1948,
    title: 'Smoothing periodograms from time series with continuous spectra',
    source: 'Nature',
    volume: '161',
    issue: '4096',
    pages: '686–687',
    doi: '10.1038/161686a0',
  },
};
