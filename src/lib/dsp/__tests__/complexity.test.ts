import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import ref from './fixtures/complexity_antropy.json';
import {
  approxEntropy,
  colouredNoise,
  lzComplexity,
  lzPhrases,
  multiscaleEntropy,
  permutationEntropy,
  phaseRandomize,
  sampleEntropy,
  std,
} from '../complexity';
import { gaussian, rng } from '../random';

// Inputs reproduced exactly as in data/scripts/make_complexity_fixtures.py
const meta = JSON.parse(readFileSync('public/data/eegbci_rest.json', 'utf8'));
const buf = readFileSync('public/data/eegbci_rest.bin');
const ints = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
const ch = meta.channels.indexOf('O1');
const nT: number = meta.n_times;
const off = ch * nT; // eyes open, participant 1
const eeg = Float64Array.from(ints.subarray(off + 1600, off + 1600 + 4096), (v) => v * meta.scale_uv.open[0][ch]);
const g = gaussian(rng(1));
const white = Float64Array.from({ length: 2000 }, () => g());

type M = typeof ref.eeg;
function check(x: Float64Array, m: M) {
  expect(sampleEntropy(x)).toBeCloseTo(m.sampen, 10);
  expect(sampleEntropy(x, 2, 0.3 * std(x))).toBeCloseTo(m.sampen_r, 10);
  expect(approxEntropy(x)).toBeCloseTo(m.apen, 10);
  expect(permutationEntropy(x, 3, 1)).toBeCloseTo(m.pe3, 10);
  expect(permutationEntropy(x, 4, 2)).toBeCloseTo(m.pe4d2, 10);
  expect(lzComplexity(x)).toBeCloseTo(m.lzc, 10);
  const mse = multiscaleEntropy(x, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  mse.forEach((v, i) => expect(v).toBeCloseTo(m.mse[i], 10));
}

describe('complexity measures vs antropy', () => {
  it('EEG (O1, eyes open)', () => check(eeg, ref.eeg));
  it('white noise from the browser PRNG', () => check(white, ref.white));
  it('MSE agrees with neurokit2 entropy_multiscale', () => {
    const mse = multiscaleEntropy(eeg, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    mse.forEach((v, i) => expect(v).toBeCloseTo(ref.neurokit2_mse[i], 8));
  });
  it('LZ phrase count of the antropy docstring example', () => {
    expect(lzPhrases('1001111011000010'.split('').map(Number))).toBe(ref.lz_example);
  });
  it('phase-randomised surrogate matches the numpy port', () => {
    const s = phaseRandomize(eeg, 7);
    s.slice(0, 8).forEach((v, i) => expect(v).toBeCloseTo(ref.surrogate.first[i], 9));
    expect(s.reduce((a, b) => a + b * b, 0)).toBeCloseTo(ref.surrogate.sum_sq, 5);
    check(s, ref.surrogate.measures);
  });
  it('coloured noise matches the numpy port', () => {
    const y = colouredNoise(4096, 160, { exponent: 1.5, alpha: 4 }, 3);
    y.slice(0, 8).forEach((v, i) => expect(v).toBeCloseTo(ref.noise.first[i], 9));
    check(y, ref.noise.measures);
  });
});
