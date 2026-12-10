import { test } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeRaw } from '../../../../lib/data/erpcoreRaw';
import { precomputeRaw, rawMatrix, quadDiag, rawRank, type RawRef, type BadMode, BAD } from '../rfRaw';
test('raw', () => {
  const meta = JSON.parse(readFileSync('public/data/erpcore_raw_badchan.json', 'utf8'));
  const buf = readFileSync('public/data/erpcore_raw_badchan.bin');
  const raw = decodeRaw(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const t0 = performance.now();
  const pre = precomputeRaw(raw);
  console.log('pre ms', (performance.now() - t0).toFixed(0), 'notable', JSON.stringify(meta.notable.line_noise_rms_uv_p9p10).slice(0, 300));
  for (const bad of ['keep', 'drop', 'interpolate'] as BadMode[]) for (const ref of ['none', 'p9p10', 'average', 'cz', 'csd'] as RawRef[]) {
    const M = rawMatrix(pre, ref, bad);
    const rms = Array.from(quadDiag(M, pre.S), (v) => Math.sqrt(Math.max(0, v)));
    const goodIdx = pre.names.map((_, i) => i).filter((i) => !BAD.includes(pre.names[i]) && !(ref === 'cz' && pre.names[i] === 'Cz'));
    const g = goodIdx.map((i) => rms[i]).sort((a, b) => a - b);
    const med = g[Math.floor(g.length / 2)];
    console.log(bad, ref, 'Pz', rms[pre.names.indexOf('Pz')].toFixed(3), 'F3', rms[pre.names.indexOf('F3')].toFixed(2), 'C4', rms[pre.names.indexOf('C4')].toFixed(2), 'Fz', rms[pre.names.indexOf('Fz')].toFixed(2), 'med', med.toFixed(3), 'rank', rawRank(M, pre.C));
  }
});
