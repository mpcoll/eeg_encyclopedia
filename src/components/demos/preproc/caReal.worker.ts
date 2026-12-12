/** Web Worker for CARealData: loads the ERP CORE excerpt once and runs the strategies (caRealCompute.ts). */
import { serve } from '../../../lib/worker/serve';
import { caReal } from './caRealCompute';

serve(caReal);
