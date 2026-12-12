/**
 * Web Worker for CXCosta: multiscale entropy of white and 1/f noise (16 384 samples, 20 scales; tens
 * of seconds on a phone), off the main thread. Posts { progress } after each scale and signal, then
 * { curves }.
 */
import { coarseGrain, colouredNoise, sampleEntropy, std } from '../../../lib/dsp/complexity';

type Mode = 'fixed' | 'rescaled';
export interface CxCostaCurves {
  white: Record<Mode, number[]>;
  pink: Record<Mode, number[]>;
}

const N = 16384;
const SCALES = 20;

const sig = { white: colouredNoise(N, 160, { exponent: 0 }, 11), pink: colouredNoise(N, 160, { exponent: 1 }, 12) };
const out: CxCostaCurves = { white: { fixed: [], rescaled: [] }, pink: { fixed: [], rescaled: [] } };
const jobs: { s: 'white' | 'pink'; tau: number }[] = [];
for (let tau = 1; tau <= SCALES; tau++) (['white', 'pink'] as const).forEach((s) => jobs.push({ s, tau }));
jobs.forEach(({ s, tau }, j) => {
  const x = sig[s];
  const y = coarseGrain(x, tau);
  out[s].fixed.push(sampleEntropy(y, 2, 0.15 * std(x)));
  out[s].rescaled.push(sampleEntropy(y, 2, 0.15 * std(y)));
  self.postMessage({ progress: (j + 1) / jobs.length });
});
self.postMessage({ curves: out });
