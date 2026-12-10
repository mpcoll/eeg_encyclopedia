import { describe, expect, it } from 'vitest';
import {
  contraIpsi,
  decodeAverages,
  decodeTrials,
  grandAverage,
  meanInWindow,
  type ErpcoreAveragesMeta,
  type ErpcoreTrialsMeta,
} from '../erpcore';

// Tiny synthetic files: values encode their own position so that layout errors show up.
function avgMeta(): ErpcoreAveragesMeta {
  return {
    subjects: [4, 7],
    channels: ['PO7', 'Pz', 'PO8'],
    conditions: ['target_left', 'target_right'],
    n_times: 3,
    sfreq: 256,
    tmin: -1 / 256,
    scale_uv: 0.5,
    contra_ipsi_pairs: [['PO7', 'PO8']],
  } as unknown as ErpcoreAveragesMeta;
}

describe('ERP CORE loader', () => {
  it('decodes averages in [condition][subject][channel][time] order', () => {
    const meta = avgMeta();
    const ints = new Int16Array(2 * 2 * 3 * 3);
    // value = 1000*cond + 100*subject + 10*channel + time
    let o = 0;
    for (let c = 0; c < 2; c++) for (let s = 0; s < 2; s++) for (let ch = 0; ch < 3; ch++) for (let t = 0; t < 3; t++) ints[o++] = 1000 * c + 100 * s + 10 * ch + t;
    const avg = decodeAverages(meta, ints);
    expect(avg.data[1][0][2][1]).toBeCloseTo((1000 + 20 + 1) * 0.5);
    expect(avg.data[0][1][1][2]).toBeCloseTo((100 + 10 + 2) * 0.5);
    expect(avg.times[0]).toBeCloseTo(-1 / 256);
    expect(avg.times[2]).toBeCloseTo(1 / 256);
    // grand average of condition 0 at Pz, time 0: mean of 10 and 110, times 0.5
    expect(grandAverage(avg, 0, 'Pz')[0]).toBeCloseTo(30);
    // contra at PO7 pair for subject 0: (left target at PO8 + right target at PO7) / 2
    const { contra, ipsi } = contraIpsi(avg, 0, 'PO7');
    expect(contra[0]).toBeCloseTo(((20) + (1000 + 0)) * 0.5 / 2);
    expect(ipsi[0]).toBeCloseTo(((0) + (1000 + 20)) * 0.5 / 2);
    expect(() => decodeAverages(meta, new Int16Array(5))).toThrow();
  });

  it('decodes single trials subject by subject, condition by condition', () => {
    const meta = {
      conditions: ['rare', 'frequent'],
      n_times: 2,
      sfreq: 128,
      tmin: 0,
      scale_uv: 2,
      subjects: [
        { subject: 1, rare: { n: 1, flagged: [1], rt_ms: [400] }, frequent: { n: 2, flagged: [0, 0], rt_ms: [350, null] } },
        { subject: 2, rare: { n: 1, flagged: [0], rt_ms: [500] }, frequent: { n: 0, flagged: [], rt_ms: [] } },
      ],
    } as unknown as ErpcoreTrialsMeta;
    const ints = Int16Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const tr = decodeTrials(meta, ints);
    expect(Array.from(tr.subjects[0].trials.rare[0])).toEqual([2, 4]);
    expect(Array.from(tr.subjects[0].trials.frequent[1])).toEqual([10, 12]);
    expect(Array.from(tr.subjects[1].trials.rare[0])).toEqual([14, 16]);
    expect(tr.subjects[0].flagged.rare).toEqual([true]);
    expect(tr.subjects[0].rt.frequent).toEqual([350, null]);
    expect(() => decodeTrials(meta, new Int16Array(6))).toThrow();
  });

  it('measures mean amplitude ERPLAB-style (nearest samples, inclusive)', () => {
    const times = Float64Array.from({ length: 11 }, (_, i) => i / 100); // 0..100 ms
    const x = Float64Array.from({ length: 11 }, (_, i) => i);
    expect(meanInWindow(x, times, [20, 40])).toBeCloseTo(3);
    expect(meanInWindow(x, times, [21, 39])).toBeCloseTo(3);
  });
});
