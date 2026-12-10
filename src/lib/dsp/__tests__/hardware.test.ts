import { describe, expect, test } from 'vitest';
import {
  filteredP3, highPassResponse, interference, measureGain2, measureVar, sincFrequencyAt, sincResponse, trialCost,
} from '../hardware';

describe('common-mode interference', () => {
  test('potential divider: exact formula and the Δze/zin approximation', () => {
    const r = interference({ ze1: 5e3, ze2: 25e3, zin: 1e9, vcm: 0.01, cmrrDb: 200, leadCurrent: 0 });
    const exact = (0.01 * 1e9 * 20e3) / ((1e9 + 5e3) * (1e9 + 25e3));
    expect(r.divider).toBeCloseTo(exact, 15);
    expect(r.divider / (0.01 * 20e3 / 1e9)).toBeCloseTo(1, 4); // 0.2 µV
    expect(r.amplifier).toBeLessThan(1e-11);
  });
  test('equal impedances: no divider or lead term; CMRR term only', () => {
    const r = interference({ ze1: 50e3, ze2: 50e3, zin: 1e8, vcm: 0.05, cmrrDb: 100, leadCurrent: 1e-9 });
    expect(r.divider).toBe(0);
    expect(r.leads).toBe(0);
    expect(r.amplifier).toBeCloseTo(0.05 * 1e-5, 15);
    expect(r.systemCmrrDb).toBeCloseTo(100, 6);
  });
  test('lead currents through unequal impedances', () => {
    const r = interference({ ze1: 10e3, ze2: 110e3, zin: 1e12, vcm: 0, cmrrDb: 120, leadCurrent: 2e-9 });
    expect(r.leads).toBeCloseTo(2e-4, 12); // 200 µV
  });
});

describe('sinc anti-aliasing filter', () => {
  test('fifth order at 1024 Hz: half power at 208.7 Hz (0.204 fs; the ERP CORE paper quotes 204.8 Hz = 0.2 fs)', () => {
    const f = sincFrequencyAt(Math.SQRT1_2, 1024, 5);
    expect(f).toBeCloseTo(208.74, 1);
    expect(sincResponse(1024, 1024, 5)).toBeLessThan(1e-12); // zero at the sampling rate
    expect(sincResponse(512, 1024, 5)).toBeCloseTo((2 / Math.PI) ** 5, 10); // −19.6 dB at Nyquist
  });
});

describe('measure, filters and trial cost', () => {
  test('high-pass: half amplitude at the cut-off, −24 dB/octave far below it', () => {
    expect(highPassResponse(0.5, 0.5)).toBeCloseTo(0.5, 12);
    expect(20 * Math.log10(highPassResponse(0.01, 1) / highPassResponse(0.02, 1))).toBeCloseTo(-24.08, 1);
  });
  test('baseline-corrected measure ignores DC', () => {
    expect(measureGain2(0)).toBeCloseTo(0, 12);
  });
  test('white noise: variance S0/2 · (1/Lwin + 1/Lbase)', () => {
    const v = measureVar(() => 2, 0); // one-sided 2 µV²/Hz = two-sided 1 µV²/Hz
    expect(v).toBeCloseTo(1 / 0.3 + 1 / 0.4, 1);
  });
  test('calibration: about 2.5 and 3.2 times the trials without a filter', () => {
    expect(trialCost('highCool', 0).trialRatio).toBeCloseTo(2.5, 1);
    expect(trialCost('highWarm', 0).trialRatio).toBeCloseTo(3.2, 1);
    expect(trialCost('low', 0).trialRatio).toBeCloseTo(1, 10);
  });
  test('the P3 shape: 0.1 Hz barely changes it, 1 Hz roughly halves the peak', () => {
    const peak = (fc: number) => Math.max(...filteredP3(fc).filtered);
    expect(peak(0)).toBeCloseTo(9, 2);
    expect(peak(0.1) / 9).toBeGreaterThan(0.9);
    expect(peak(1)).toBeGreaterThan(4);
    expect(peak(1)).toBeLessThan(5);
  });
});
