/** The measures CXEegbci shows for each recording (shared by the demo and its Web Worker). */
import { lzComplexity, multiscaleEntropy, permutationEntropy, sampleEntropy } from '../../../lib/dsp/complexity';

export const CX_SCALES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

export interface CxRec {
  sampen: number;
  pe: number;
  lzc: number;
  mse: number[];
}

export interface CxJob {
  cond: 'open' | 'closed';
  i: number;
  x: Float64Array;
  /** Seed of the phase-randomised surrogate. */
  seed: number;
}

export function cxMeasures(x: Float64Array): CxRec {
  return { sampen: sampleEntropy(x), pe: permutationEntropy(x, 3, 1), lzc: lzComplexity(x), mse: multiscaleEntropy(x, CX_SCALES) };
}
