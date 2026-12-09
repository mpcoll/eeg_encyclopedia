/**
 * References added for the "power-spectra" page while pages are written in parallel. Same format as
 * src/data/references.ts (two-space indent, one entry per key, closing "  },"), merged into it later.
 */
import type { Reference } from '../references';

export const refs: Record<string, Reference> = {
  adrian1934: {
    authors: 'Adrian, E. D., & Matthews, B. H. C.',
    short: 'Adrian & Matthews',
    year: 1934,
    title: 'The Berger rhythm: Potential changes from the occipital lobes in man',
    source: 'Brain',
    volume: '57',
    issue: '4',
    pages: '355–385',
    doi: '10.1093/brain/57.4.355',
  },
  babadi2014: {
    authors: 'Babadi, B., & Brown, E. N.',
    short: 'Babadi & Brown',
    year: 2014,
    title: 'A review of multitaper spectral analysis',
    source: 'IEEE Transactions on Biomedical Engineering',
    volume: '61',
    issue: '5',
    pages: '1555–1564',
    doi: '10.1109/TBME.2014.2311996',
  },
  berger1929: {
    authors: 'Berger, H.',
    short: 'Berger',
    year: 1929,
    title: 'Über das Elektrenkephalogramm des Menschen',
    source: 'Archiv für Psychiatrie und Nervenkrankheiten',
    volume: '87',
    issue: '1',
    pages: '527–570',
    doi: '10.1007/BF01797193',
  },
  percival1993: {
    authors: 'Percival, D. B., & Walden, A. T.',
    short: 'Percival & Walden',
    year: 1993,
    title: 'Spectral analysis for physical applications: Multitaper and conventional univariate techniques',
    source: 'Cambridge University Press',
    doi: '10.1017/CBO9780511622762',
    book: true,
  },
  welch1967: {
    authors: 'Welch, P. D.',
    short: 'Welch',
    year: 1967,
    title: 'The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms',
    source: 'IEEE Transactions on Audio and Electroacoustics',
    volume: '15',
    issue: '2',
    pages: '70–73',
    doi: '10.1109/TAU.1967.1161901',
  },
};
