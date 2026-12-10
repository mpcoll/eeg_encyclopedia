import { test } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeAverages } from '../../../../lib/data/erpcore';
import { refScores, REAL_REFS } from '../rfReal';
function load(p: string) {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_${p}.bin`);
  return decodeAverages(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
}
test('r', () => {
  for (const p of ['p3', 'n2pc']) {
    const avg = load(p);
    const idx = [1, 2, 3].map((s) => avg.meta.subjects.indexOf(s));
    for (const r of REAL_REFS) { const x = refScores(avg, r, idx); console.log(p, r, x.mean.toFixed(2), x.sd.toFixed(2), x.dz.toFixed(2)); }
  }
});
