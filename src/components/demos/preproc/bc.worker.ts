/** Web Worker for the bad-channels demos: loads the raw recordings and runs bcCompute.ts. */
import { serve } from '../../../lib/worker/serve';
import { bc } from './bcCompute';

serve(bc);
