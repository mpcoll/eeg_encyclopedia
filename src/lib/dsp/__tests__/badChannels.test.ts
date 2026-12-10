import { describe, expect, it } from 'vitest';
import fx from './fixtures/bad_channels.json';
import {
  badWindowFraction,
  bandpass,
  bridgedPairs,
  deviationZ,
  edLocalMinimum,
  electricalDistance,
  gaussianKde,
  hfNoiseZ,
  lowpass,
  matIqr,
  matQuantile,
  maxCorrelations,
} from '../badChannels';
import { splineMatrix, interpolate } from '../../../components/demos/erp/ecTopo';
import type { Vec3 } from '../sphereEEG';

const close = (a: number, b: number, tol: number) => expect(Math.abs(a - b)).toBeLessThan(tol);

describe('MATLAB-style quantiles (pyprep _mat_quantile)', () => {
  it('matches hand-computed values', () => {
    // n = 4: q_adj(0.25) = 0.1667 → index 0.5 → 1.5; q_adj(0.75) → index 2.5 → 3.5
    expect(matQuantile([4, 1, 3, 2], 0.25)).toBeCloseTo(1.5, 12);
    expect(matIqr([4, 1, 3, 2])).toBeCloseTo(2, 12);
    expect(matQuantile([5], 0.98)).toBe(5);
  });
});

describe('PREP noisy-channel metrics vs pyprep (identical inputs)', () => {
  const p = fx.prep;
  const data = p.eeg_data_uv;
  const filt = p.eeg_filtered_uv;

  it('deviation z-scores', () => {
    const { z } = deviationZ(data);
    z.forEach((v, c) => close(v, p.deviation_z[c], 1e-4 * Math.max(1, Math.abs(p.deviation_z[c]))));
  });

  it('high-frequency noise z-scores', () => {
    const { z } = hfNoiseZ(data, filt);
    z.forEach((v, c) => close(v, p.hf_noise_z[c], 1e-3 * Math.max(1, Math.abs(p.hf_noise_z[c]))));
  });

  it('windowed maximum correlations and bad-window fractions', () => {
    const mc = maxCorrelations(filt, p.sfreq);
    expect(mc[0].length).toBe(p.max_correlations[0].length);
    mc.forEach((row, c) => row.forEach((v, w) => close(v, p.max_correlations[c][w], 1e-6)));
    mc.forEach((row, c) => close(badWindowFraction(row, 0.4), p.bad_window_fractions[c], 1e-12));
  });
});

describe('spherical-spline interpolation vs MNE interpolate_bads', () => {
  it('reproduces the interpolated channels', () => {
    const { positions, data_uv, bads, interpolated_uv } = fx.interp;
    const names = fx.prep.names;
    const bad = bads.map((b) => names.indexOf(b));
    const good = names.map((_, i) => i).filter((i) => !bad.includes(i));
    const W = splineMatrix(good.map((i) => positions[i] as Vec3), bad.map((i) => positions[i] as Vec3));
    for (let t = 0; t < data_uv[0].length; t++) {
      const v = interpolate(W, good.map((i) => data_uv[i][t]));
      bad.forEach((_, k) => close(v[k], interpolated_uv[k][t], 1e-6));
    }
  });
});

describe('electrical distance vs MNE compute_bridged_electrodes', () => {
  it('matches the per-epoch electrical distance matrix', () => {
    const { data_uv, ed_uv2 } = fx.bridge;
    const nCh = data_uv[0].length;
    const n = data_uv[0][0].length;
    const cont = Array.from({ length: nCh }, (_, c) => data_uv.flatMap((ep) => ep[c]));
    const ed = electricalDistance(cont, n);
    expect(ed.length).toBe(ed_uv2.length);
    ed.forEach((m, e) =>
      m.forEach((row, a) =>
        row.forEach((v, b) => {
          const ref = ed_uv2[e][a][b];
          if (ref === null) expect(Number.isNaN(v)).toBe(true);
          else close(v, ref, 1e-4 * Math.max(1, ref));
        }),
      ),
    );
  });

  it('flags a pair that is below the cutoff in most epochs', () => {
    const x = Float64Array.from({ length: 512 }, (_, i) => Math.sin(i / 7) * 10);
    const y = Float64Array.from(x, (v, i) => v + 0.1 * Math.sin(i * 1.3));
    const z = Float64Array.from(x, (v, i) => -v + 5 * Math.cos(i / 3));
    const pairs = bridgedPairs(electricalDistance([x, y, z], 128), 5);
    expect(pairs).toEqual([[0, 1]]);
  });
});

describe('FFT filters', () => {
  it('keeps the pass band and removes the stop band', () => {
    const fs = 256;
    const n = 2048;
    const t = (i: number) => i / fs;
    const x = Float64Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 10 * t(i)) + Math.sin(2 * Math.PI * 70 * t(i)));
    const y = lowpass(x, fs);
    const mid = Array.from({ length: 1024 }, (_, k) => k + 512);
    mid.forEach((i) => close(y[i], Math.sin(2 * Math.PI * 10 * t(i)), 1e-3));
    const b = bandpass(x, fs, 0.25, 0.5, 25, 30);
    mid.forEach((i) => close(b[i], Math.sin(2 * Math.PI * 10 * t(i)), 1e-2));
  });
});

describe('Gaussian KDE and the bridging threshold (scipy / MNE)', () => {
  it('matches scipy.stats.gaussian_kde with Scott bandwidth', () => {
    const k = gaussianKde(fx.kde.values);
    fx.kde.grid.forEach((x: number, i: number) => close(k(x), fx.kde.density[i], 1e-9));
  });
  it('finds the dip between a near-zero bridge mode and the normal distances', () => {
    // 10 epochs, 4 channels: pair (0,1) near 0.2 µV², others spread between 4 and 15 µV².
    const ed = Array.from({ length: 10 }, (_, e) => {
      const m = Array.from({ length: 4 }, () => new Float64Array(4).fill(NaN));
      let k = 0;
      for (let a = 0; a < 4; a++)
        for (let b = a + 1; b < 4; b++) m[a][b] = a === 0 && b === 1 ? 0.15 + 0.01 * e : 4 + ((k++ * 7 + e * 3) % 11);
      return m;
    });
    const lm = edLocalMinimum(ed);
    expect(lm).not.toBeNull();
    expect(lm!.threshold).toBeGreaterThan(0.3);
    expect(lm!.threshold).toBeLessThan(4);
    expect(bridgedPairs(ed, lm!.threshold)).toEqual([[0, 1]]);
  });
});
