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
} satisfies Record<string, Dataset>;

export type DatasetId = keyof typeof DATASETS;
