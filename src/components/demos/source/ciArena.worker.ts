/** CIArena's model, scenarios and inverse methods (ciArenaCompute.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { ciArena } from './ciArenaCompute';

serve(ciArena);
