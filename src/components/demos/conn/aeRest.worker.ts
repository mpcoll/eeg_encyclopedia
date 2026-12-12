/** Web Worker for AERest: loads the resting-state recordings once and computes the group matrices. */
import { loadEegbciRest, type RestCondition } from '../../../lib/data/eegbciRest';
import { serve } from '../../../lib/worker/serve';
import { aeRestCompute, type AEBand } from './aeRestCompute';

serve(async ({ cond, band }: { cond: RestCondition; band: AEBand }) => {
  const data = await loadEegbciRest();
  return { ...aeRestCompute(data, cond, band), channels: data.meta.channels };
});
