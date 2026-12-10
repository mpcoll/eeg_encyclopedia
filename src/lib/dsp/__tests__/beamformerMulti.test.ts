import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { constrainedMap, mirrorPartners, multiWeights, pairEstimate, prepareMulti } from '../beamformer';
import { filterPower, makeLcmv } from '../inverse';

// Fixture from data/scripts/make_multisource_fixture.py: a direct NumPy implementation.
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/beamformer_multi.json'), 'utf8'));
const n: number = fx.n;
const p: number = fx.p;
const flat = (M: number[][]) => Float64Array.from(M.flat());
const G = flat(fx.G);
const gain = { G, nChan: n, nSrc: p };
const N = flat(fx.N);
const C = flat(fx.C);

function relErr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    num = Math.max(num, Math.abs(a[i] - b[i]));
    den = Math.max(den, Math.abs(b[i]));
  }
  return num / den;
}

describe('multiple-constraint LCMV', () => {
  const prep = prepareMulti(gain, C, N, { reg: fx.reg });

  it('matches the NumPy weights for one, two and three constraints', () => {
    expect(relErr(multiWeights(prep, [fx.s1])!, (fx.W_single as number[][]).flat())).toBeLessThan(1e-8);
    expect(relErr(multiWeights(prep, [fx.s1, fx.s2])!, (fx.W_pair as number[][]).flat())).toBeLessThan(1e-8);
    expect(relErr(multiWeights(prep, [5, fx.s1, fx.s2])!, (fx.W_triple as number[][]).flat())).toBeLessThan(1e-8);
  });

  it('passes each location with unit gain and nulls the others (W G = I)', () => {
    const idx = [5, fx.s1, fx.s2];
    const W = multiWeights(prep, idx)!;
    for (let a = 0; a < idx.length; a++)
      for (let b = 0; b < idx.length; b++) {
        // average-referenced leadfield column
        let mean = 0;
        for (let c = 0; c < n; c++) mean += G[c * p + idx[b]] / n;
        let s = 0;
        for (let c = 0; c < n; c++) s += W[a * n + c] * (G[c * p + idx[b]] - mean);
        expect(s).toBeCloseTo(a === b ? 1 : 0, 9);
      }
  });

  it('scans a map with a partner per location as NumPy does', () => {
    const m = constrainedMap(prep, (j) => [fx.partner[j]]);
    expect(relErr(m.db, fx.db_pair_map)).toBeLessThan(1e-5); // Float32 output
    expect(relErr(m.noiseGain, fx.noise_pair_map)).toBeLessThan(1e-8);
    expect(relErr(constrainedMap(prep, () => []).db, fx.db_single_map)).toBeLessThan(1e-5);
  });

  it('reduces to makeLcmv without extra constraints', () => {
    const inv = makeLcmv(gain, C, N, { reg: fx.reg });
    const pc = filterPower(inv, C);
    const pn = filterPower(inv, N);
    const ref = Array.from(pc, (x, j) => 10 * Math.log10(x / pn[j]));
    expect(relErr(constrainedMap(prep, () => []).db, ref)).toBeLessThan(1e-5);
  });

  it('estimates the pair powers and their correlation', () => {
    const e = pairEstimate(prep, fx.s1, fx.s2)!;
    expect(relErr(e.p, fx.pair.p)).toBeLessThan(1e-8);
    expect(e.rho).toBeCloseTo(fx.pair.rho, 8);
    expect(e.rhoSource).toBeCloseTo(fx.pair.rho_source, 8);
  });

  it('returns no filter when a location is paired with itself', () => {
    expect(multiWeights(prep, [fx.s1, fx.s1])).toBeNull();
    expect(Number.isNaN(constrainedMap(prep, () => [fx.s1]).db[fx.s1])).toBe(true);
  });

  it('finds the same mirror partners as NumPy', () => {
    expect(Array.from(mirrorPartners(Float64Array.from((fx.pos as number[][]).flat()), fx.nlh, p))).toEqual(fx.mirror);
  });
});
