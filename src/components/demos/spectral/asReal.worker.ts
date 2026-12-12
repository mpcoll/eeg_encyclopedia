/** ASRealData's computation (asReal.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { asReal } from './asReal';

serve(asReal);
