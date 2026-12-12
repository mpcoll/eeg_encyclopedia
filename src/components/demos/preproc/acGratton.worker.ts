/** ACClassicGratton's simulation and fits (acGratton.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { grattonDemo } from './acGratton';

serve(grattonDemo);
