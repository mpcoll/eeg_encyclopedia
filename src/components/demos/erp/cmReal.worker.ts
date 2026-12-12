/** Web Worker for CMRealData: loads the P3 trials once and runs the analyses (cmRealCompute.ts). */
import { serve } from '../../../lib/worker/serve';
import { cmReal } from './cmRealCompute';

serve(cmReal);
