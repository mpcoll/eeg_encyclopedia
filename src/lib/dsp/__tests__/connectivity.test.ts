import { describe, expect, it } from 'vitest';
import fix from './fixtures/connectivity_mne.json';
import { connFromPair, coherencyFromPair, connFromSamples, morletCoefs, multitaperCoefs, pairSpectra, spectralConnectivity, type ConnMethod } from '../connectivity';

const METHODS: ConnMethod[] = ['coh', 'imcoh', 'plv', 'ciplv', 'ppc', 'pli', 'pli2_unbiased', 'dpli', 'wpli', 'wpli2_debiased', 'lagged'];

type Case = (typeof fix.cases)[number] & Record<string, unknown>;

function coefsFor(c: Case) {
  const data = c.data as number[][][];
  if (c.mode === 'multitaper') {
    const kw = c.kw as { fmin: number; fmax: number; mt_bandwidth?: number };
    return multitaperCoefs(data, c.sfreq, { fmin: kw.fmin, fmax: kw.fmax, bandwidth: kw.mt_bandwidth });
  }
  const kw = c.kw as { cwt_freqs: number[]; cwt_n_cycles: number };
  return morletCoefs(data, c.sfreq, { freqs: kw.cwt_freqs, nCycles: kw.cwt_n_cycles });
}

describe('connectivity vs mne-connectivity spectral_connectivity_epochs', () => {
  for (const raw of fix.cases) {
    const c = raw as Case;
    it(`${c.name}: frequencies and all methods`, () => {
      const coefs = coefsFor(c);
      const freqs = c.freqs as number[];
      expect(coefs.freqs.length).toBe(freqs.length);
      coefs.freqs.forEach((f, i) => expect(f).toBeCloseTo(freqs[i], 9));
      const [seeds, targets] = c.indices as number[][];
      const stride = c.mode === 'multitaper' ? 1 : fix.time_stride;
      seeds.forEach((s, k) => {
        const p = pairSpectra(coefs, s, targets[k]);
        for (const m of METHODS) {
          const got = connFromPair(p, m);
          const want = (c[m] as unknown[])[k] as number[] | number[][];
          let maxErr = 0;
          for (let f = 0; f < coefs.nFreqs; f++) {
            if (c.mode === 'multitaper') maxErr = Math.max(maxErr, Math.abs(got[f] - (want as number[])[f]));
            else {
              const row = (want as number[][])[f];
              row.forEach((w, ti) => (maxErr = Math.max(maxErr, Math.abs(got[f * coefs.nTimes + ti * stride] - w))));
            }
          }
          expect(maxErr, `${c.name} ${m} pair ${k}`).toBeLessThan(1e-6);
        }
        const cohy = coherencyFromPair(p);
        const wantRe = (c.cohy_re as unknown[])[k] as number[] | number[][];
        const f0 = c.mode === 'multitaper' ? (wantRe as number[])[3] : (wantRe as number[][])[1][5];
        const g0 = c.mode === 'multitaper' ? cohy.re[3] : cohy.re[1 * coefs.nTimes + 5 * stride];
        expect(g0).toBeCloseTo(f0, 6);
      });
    });
  }

  it('spectralConnectivity agrees with the pairwise functions', () => {
    const c = fix.cases[0] as Case;
    const coefs = coefsFor(c);
    const r = spectralConnectivity(coefs, ['wpli', 'coh'], [[1, 0]]);
    const direct = connFromPair(pairSpectra(coefs, 1, 0), 'wpli');
    expect(Array.from(r.wpli.values[0])).toEqual(Array.from(direct));
  });
});

describe('connFromSamples', () => {
  it('identical phases give PLV = 1, PLI = 0; constant lag gives PLI = wPLI = 1', () => {
    const n = 20;
    const re = new Array(n).fill(0).map((_, i) => Math.cos(0.3) * (1 + i));
    const im0 = new Array(n).fill(0);
    const one = new Array(n).fill(1);
    expect(connFromSamples(one, im0, one, one, 'plv')).toBeCloseTo(1, 12);
    expect(connFromSamples(one, im0, one, one, 'pli')).toBe(0);
    const im = re.map((_, i) => Math.sin(0.3) * (1 + i));
    expect(connFromSamples(re, im, one, one, 'pli')).toBe(1);
    expect(connFromSamples(re, im, one, one, 'wpli')).toBeCloseTo(1, 12);
    expect(connFromSamples(re, im, one, one, 'ppc')).toBeCloseTo(1, 12);
  });
});
