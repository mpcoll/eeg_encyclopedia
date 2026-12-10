import { it } from 'vitest';
import { simulate, DEFAULT_SIM, rms } from '../acSim';
import { asrShape, covariance, sqrtmSym, symEig } from '../../../../lib/dsp/artifactCorrection';
it('asr stats', () => {
  const sim = simulate({ ...DEFAULT_SIM });
  // calibrate on truth only (perfectly clean)
  const X = asrShape(sim.truth, 128);
  const M = sqrtmSym(covariance(X)); const { vectors: V } = symEig(M);
  const N = 64, step = 22;
  const out: string[] = [];
  for (const c of [0, 9, 18]) {
    const act = new Float64Array(X[0].length);
    for (let j = 0; j < 19; j++) for (let t = 0; t < act.length; t++) act[t] += V[j][c] * X[j][t];
    const r: number[] = [];
    for (let s = 0; s + N <= act.length; s += step) r.push(rms(act.subarray(s, s + N)));
    r.sort((a, b) => a - b);
    const med = r[r.length >> 1]; const mad = 1.4826 * r.map((v) => Math.abs(v - med)).sort((a, b) => a - b)[r.length >> 1];
    out.push(`c${c} med ${med.toFixed(2)} sig ${mad.toFixed(2)} cv ${(mad/med).toFixed(2)}`);
  }
  // blink-window shaped RMS at Fp1 vs clean
  const Xe = asrShape(sim.eeg, 128);
  console.log(out.join('\n'), '\nFp1 shaped rms truth', rms(X[0]).toFixed(2), 'eeg', rms(Xe[0]).toFixed(2));
});
