import { test } from 'vitest';
import { readFileSync, writeFileSync } from 'node:fs';
import { asymmetryScores, iaf } from './ASRealData';
import { asymmetryRealCode, asymmetryReferenceCode, asymmetryGroupsCode } from './code/asymmetry';
const OUT = '/tmp/claude-0/s/893837794733/scratchpad/forks/as/';
test('dump', () => {
  const meta = JSON.parse(readFileSync('public/data/eegbci_rest.json', 'utf8'));
  const buf = readFileSync('public/data/eegbci_rest.bin');
  const ints = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const data: any = {};
  let off = 0;
  for (const cond of meta.conditions) {
    data[cond] = meta.subjects.map((_: number, s: number) => {
      const rec: Record<string, Float64Array> = {};
      meta.channels.forEach((ch: string, c: number) => {
        const sc = meta.scale_uv[cond][s][c];
        rec[ch] = Float64Array.from(ints.subarray(off, off + meta.n_times), (v) => v * sc);
        off += meta.n_times;
      });
      return rec;
    });
  }
  const D = { meta, data };
  const iafs = data.closed.map((r: any) => iaf(r, meta.sfreq));
  const states = {
    def: { pair: 'F4F3', ref: 'average', band: 'fixed', seg: 2, cond: 'closed' },
    alt: { pair: 'F8F7', ref: 'Cz', band: 'iaf', seg: 4, cond: 'open' },
  } as const;
  const out: any = { iafs };
  for (const [k, o] of Object.entries(states)) {
    out[k] = asymmetryScores(D as any, iafs, o as any);
    writeFileSync(`${OUT}real_${k}.py`, asymmetryRealCode(o as any));
  }
  const grid: any[] = [];
  for (const pair of ['F4F3', 'F8F7']) for (const ref of ['average', 'Cz']) for (const band of ['fixed', 'iaf']) for (const seg of [1, 2, 4]) for (const cond of ['closed', 'open']) {
    const r = asymmetryScores(D as any, iafs, { pair, ref, band, seg, cond } as any);
    grid.push([pair, ref, band, seg, cond, +r.mean.toFixed(3), +r.sd.toFixed(3), +r.rStates.toFixed(2), +r.rHalf.toFixed(2), +r.sb.toFixed(2), +r.rRef.toFixed(2), r.flips]);
  }
  out.grid = grid;
  writeFileSync(`${OUT}js_real.json`, JSON.stringify(out));
  writeFileSync(`${OUT}ref_cz.py`, asymmetryReferenceCode({ useCz: true }));
  writeFileSync(`${OUT}ref_free.py`, asymmetryReferenceCode({ useCz: false }));
  writeFileSync(`${OUT}groups_def.py`, asymmetryGroupsCode({ n: 14, d: 0.2, rel: 0.7 }));
  writeFileSync(`${OUT}groups_alt.py`, asymmetryGroupsCode({ n: 100, d: 0.5, rel: 1 }));
});
import { tCrit, pTwoSided } from './ASClassicGroups';
test('t', () => {
  writeFileSync(`${OUT}t.json`, JSON.stringify({ c26: tCrit(26), c198: tCrit(198), c14: tCrit(14), p: [pTwoSided(2, 10), pTwoSided(0.5, 30), pTwoSided(3.5, 5)] }));
});
