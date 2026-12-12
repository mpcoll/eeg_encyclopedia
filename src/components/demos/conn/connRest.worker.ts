/** Web Worker for CORestData: loads the resting-state recordings and computes their connectivity (connRest.ts). */
import { serve } from '../../../lib/worker/serve';
import { loadRestConn } from './connRest';

serve(() => loadRestConn());
