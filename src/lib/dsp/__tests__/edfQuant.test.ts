import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { errorStats, exportRoundTrip, roundTo8Chars, type EdfFormat, type PhysicalRange } from '../edfQuant';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/edf_export_mne.json'), 'utf8'));
const meta = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/fb_edf_segment.json'), 'utf8'));
const buf = readFileSync(resolve(__dirname, '../../../../public/data/fb_edf_segment.bin'));
const all = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const n = meta.n_times as number;
const data = (meta.channels as string[]).map((_, i) => all.subarray(i * n, (i + 1) * n));

describe('roundTo8Chars (edfio)', () => {
  it('rounds to the 8-character header field', () => {
    expect(roundTo8Chars(-23294.27734375, Math.floor)).toBe(-23294.3);
    expect(roundTo8Chars(15502.6875, Math.ceil)).toBe(15502.69);
    expect(roundTo8Chars(1.23456789, Math.ceil)).toBe(1.234568);
    expect(roundTo8Chars(3200, Math.ceil)).toBe(3200);
  });
});

describe('EDF/BDF round trip matches mne.export.export_raw + read_raw_edf', () => {
  for (const c of fx.cases) {
    it(`${c.format} ${JSON.stringify(c.physical_range)}`, () => {
      const res = exportRoundTrip(data, meta.channel_types, c.physical_range as PhysicalRange, c.format as EdfFormat);
      res.forEach((q, i) => {
        const e = errorStats(data[i], q.decoded);
        expect(e.maxAbs).toBeCloseTo(c.max_abs_error_uv[i], 6);
        expect(e.rms).toBeCloseTo(c.rms_error_uv[i], 6);
      });
      for (const [name, first] of Object.entries(c.first as Record<string, number[]>)) {
        const i = meta.channels.indexOf(name);
        first.forEach((v, k) => expect(res[i].decoded[k]).toBeCloseTo(v, 6));
      }
    });
  }
});
