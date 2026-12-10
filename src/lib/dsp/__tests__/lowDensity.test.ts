import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage } from '../../data/sourceModel';
import { labelsCovered, montageInverse, montageResolution, summarize } from '../lowDensity';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

describe('low-density resolution (template, ico-3 test sources)', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const lf = pickMontage(decodeLeadfield(...pair('src_lf_fixed')), '19');
  const { inv } = montageInverse(lf, 'sLORETA');
  const sources = mesh.ico3;

  it('noise-free sLORETA puts every peak on its source', async () => {
    const r = (await montageResolution(mesh, lf, inv, sources.subarray(0, 200)))!;
    expect(Math.max(...r.ple)).toBe(0);
    const s = summarize(mesh, sources.subarray(0, 200), r);
    expect(s.pctLabel).toBe(100);
    expect(s.pctHemi).toBe(100);
  });

  it('reproduces the numbers quoted on the page (19 electrodes, SNR 3)', async () => {
    const r = (await montageResolution(mesh, lf, inv, sources, { snr: 3, seed: 1, chunk: 2000 }))!;
    const s = summarize(mesh, sources, r);
    expect(s.medianPle * 1e3).toBeCloseTo(13.6, 1);
    expect(s.medianSd * 1e3).toBeCloseTo(49.8, 1);
    expect(Math.round(s.pctLabel)).toBe(55);
    expect(Math.round(s.pctLobe)).toBe(74);
    expect(Math.round(s.pctHemi)).toBe(93);
  }, 60000);

  it('labelsCovered returns shares of the suprathreshold area', () => {
    const est = new Float64Array(mesh.pos.length / 3);
    est[531] = 1;
    est[532] = 0.6;
    est[533] = 0.4;
    const c = labelsCovered(mesh, est);
    expect(c.reduce((a, b) => a + b.share, 0)).toBeCloseTo(1, 12);
    expect(c.length).toBeGreaterThan(0);
  });
});
