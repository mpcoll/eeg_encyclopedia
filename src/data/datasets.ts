/** Public datasets used by real-data demos: where to get them and what to cite. */
export interface Dataset {
  name: string;
  url: string;
  /** Reference ids (src/data/references.ts) to cite with the dataset. */
  cite: string[];
}

export const DATASETS = {
  eegbci: {
    name: 'PhysioNet EEG Motor Movement/Imagery Dataset',
    url: 'https://physionet.org/content/eegmmidb/1.0.0/',
    cite: ['schalk2004', 'goldberger2000'],
  },
  erpcore: {
    name: 'ERP CORE by Emily S. Kappenman and Steven J. Luck (OSF; data CC BY-SA 4.0)',
    url: 'https://osf.io/thsqg/',
    cite: ['kappenman2021'],
  },
  fsaverage: {
    name: 'fsaverage template brain from FreeSurfer, via MNE-Python (FreeSurfer Software License; modified)',
    url: 'https://surfer.nmr.mgh.harvard.edu/fswiki/FsAverage',
    cite: ['fischl1999'],
  },
} satisfies Record<string, Dataset>;

export type DatasetId = keyof typeof DATASETS;
