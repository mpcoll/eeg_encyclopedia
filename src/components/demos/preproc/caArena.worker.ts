/** CAArena's simulation, ICA and cleaning strategies (caStrategies.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { caArena } from './caStrategies';

serve(caArena);
