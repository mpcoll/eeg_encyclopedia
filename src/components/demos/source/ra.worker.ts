/** Web Worker for the resolution-analysis demos (raCompute.ts). */
import { serve } from '../../../lib/worker/serve';
import { ra } from './raCompute';

serve(ra);
