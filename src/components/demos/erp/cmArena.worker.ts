/** Web Worker for CMArena: runs cmArenaRun (cmArenaCompute.ts) off the main thread. */
import { serve } from '../../../lib/worker/serve';
import { cmArenaRun, type CmpWinKey } from './cmArenaCompute';
import type { CmpSimParams } from './cmpSim';

serve(({ params, win, seed }: { params: CmpSimParams; win: CmpWinKey; seed: number }) => cmArenaRun(params, win, seed));
