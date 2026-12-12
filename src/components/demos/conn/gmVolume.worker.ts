/** GMVolume's simulation and graph statistics (gmVolume.ts), off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { gmVolume } from './gmVolume';

serve(gmVolume);
