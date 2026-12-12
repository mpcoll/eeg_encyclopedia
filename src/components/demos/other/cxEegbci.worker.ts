/**
 * Web Worker for CXEegbci: the entropy and complexity measures of each recording and of its
 * phase-randomised surrogate (seconds of computation per recording on a phone), off the main thread.
 * Receives { jobs: { cond, i, x, seed }[] } and posts { cond, i, result } for each job in order.
 */
import { cxMeasures, type CxJob, type CxRec } from './cxMeasures';
import { phaseRandomize } from '../../../lib/dsp/complexity';

self.onmessage = (e: MessageEvent<{ jobs: CxJob[] }>) => {
  for (const { cond, i, x, seed } of e.data.jobs) {
    const result: { data: CxRec; surr: CxRec } = { data: cxMeasures(x), surr: cxMeasures(phaseRandomize(x, seed)) };
    self.postMessage({ cond, i, result });
  }
};
