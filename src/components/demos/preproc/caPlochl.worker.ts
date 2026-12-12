/** CAClassicPlochl's simulation, regression and ICA (caPlochl.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { caPlochl } from './caPlochl';

serve(caPlochl);
