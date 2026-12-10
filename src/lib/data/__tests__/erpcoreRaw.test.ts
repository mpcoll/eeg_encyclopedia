import { describe, expect, it } from 'vitest';
import { decodeArtifacts, decodeRaw, eogBipolar, rereference, type ErpcoreArtifactsMeta, type ErpcoreRawMeta } from '../erpcoreRaw';

// Tiny synthetic files: values encode their own position so that layout errors show up.
describe('ERP CORE raw loader', () => {
  it('decodes [channel][time] with per-channel scale and offset', () => {
    const meta = {
      channels: ['P9', 'Cz', 'P10'],
      n_times: 4,
      sfreq: 256,
      scale_uv: [0.5, 2, 1],
      offset_uv: [10, -100, 0],
    } as unknown as ErpcoreRawMeta;
    const ints = Int16Array.from({ length: 12 }, (_, i) => 10 * Math.floor(i / 4) + (i % 4)); // 10*channel + time
    const raw = decodeRaw(meta, ints);
    expect(raw.data[1][3]).toBeCloseTo(13 * 2 - 100);
    expect(raw.data[0][2]).toBeCloseTo(2 * 0.5 + 10);
    expect(raw.data[2][0]).toBeCloseTo(20);
    expect(raw.times[3]).toBeCloseTo(3 / 256);
    expect(() => decodeRaw(meta, new Int16Array(11))).toThrow();
  });

  it('decodes concatenated artifact snippets with their own scales', () => {
    const meta = {
      channels: ['Fz', 'Cz'],
      sfreq: 100,
      snippets: [
        { id: 'a', n_times: 2, scale_uv: [1, 1], offset_uv: [0, 0] },
        { id: 'b', n_times: 3, scale_uv: [0.1, 10], offset_uv: [5, 0] },
      ],
    } as unknown as ErpcoreArtifactsMeta;
    const ints = Int16Array.from([1, 2, 3, 4, 10, 20, 30, 1, 2, 3]);
    const g = decodeArtifacts(meta, ints);
    expect(Array.from(g.snippets[0].data[1])).toEqual([3, 4]);
    expect(g.snippets[1].data[0][2]).toBeCloseTo(30 * 0.1 + 5);
    expect(g.snippets[1].data[1][0]).toBeCloseTo(10);
    expect(g.snippets[1].times[2]).toBeCloseTo(0.02);
    expect(() => decodeArtifacts(meta, new Int16Array(9))).toThrow();
  });

  it('re-references scalp channels and leaves EOG alone', () => {
    const ch = ['P9', 'Cz', 'P10', 'FP2', 'HEOG_left', 'HEOG_right', 'VEOG_lower'];
    const d = [[2, 4], [10, 20], [4, 8], [1, 1], [5, 5], [2, 3], [-7, 0]].map((a) => Float64Array.from(a));
    const r = rereference(d, ch, 'p9p10');
    expect(Array.from(r[1])).toEqual([7, 14]);
    expect(Array.from(r[0])).toEqual([-1, -2]);
    expect(r[4]).toBe(d[4]);
    const a = rereference(d, ch, 'average'); // mean of P9, Cz, P10, FP2
    expect(a[1][0]).toBeCloseTo(10 - (2 + 10 + 4 + 1) / 4);
    expect(rereference(d, ch, 'Cz')[1][1]).toBe(0);
    expect(() => rereference(d, ch, 'O1')).toThrow();
    const { heog, veog } = eogBipolar(d, ch);
    expect(Array.from(heog)).toEqual([3, 2]);
    expect(Array.from(veog)).toEqual([-8, -1]);
  });
});
