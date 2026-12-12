/** BFRealDics's DICS maps (bfRealDics.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { bfRealDics } from './bfRealDics';

serve(bfRealDics);
