import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { appendFileSync } from 'node:fs';
const log = (...a: unknown[]) => appendFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/H/num.txt', a.join(' ') + '\n');
import { decodeMesh, DEFAULT_MONTAGES } from '../../data/sourceModel';
import { coregModel, cortexError, displaceElectrodes, estimateWithError, gainColumn, meanElectrodeError, peakIndex } from '../coregError';
const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('numbers', async () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const P = (v: number) => [mesh.pos[3*v], mesh.pos[3*v+1], mesh.pos[3*v+2]].map((x) => (x*1000).toFixed(1)).join(',');
  for (const method of ['sLORETA', 'dSPM'] as const) {
    const m = coregModel(mesh, DEFAULT_MONTAGES['64'], method);
    for (const [kind, d] of [['backward', 10], ['backward', 20], ['right', 10], ['twist', 10], ['jitter', 5], ['backward', 5]] as const) {
      const u = displaceElectrodes(m.u, kind, d / 1000, m.R);
      const j = 843;
      const e0 = m.inv.apply(gainColumn(m.gain, j)); const e = estimateWithError(m, j, u);
      const p0 = peakIndex(e0), p = peakIndex(e);
      const lab = (v: number) => mesh.labelNames[mesh.label[v]];
      log(method, kind, d, 'elErr', (meanElectrodeError(m.u, u, m.R)*1e3).toFixed(2), 'j', P(j), lab(j), 'p0', P(p0), lab(p0), 'p', P(p), lab(p));
    }
  }
}, 60000);
it('cortex', async () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  for (const method of ['sLORETA', 'dSPM'] as const) {
    const m = coregModel(mesh, DEFAULT_MONTAGES['64'], method);
    const rad = Array.from(mesh.ico3, (j) => Math.hypot(mesh.pos[3*j]-m.centre[0], mesh.pos[3*j+1]-m.centre[1], mesh.pos[3*j+2]-m.centre[2]));
    const sorted = [...rad].sort((a,b)=>a-b); const q1 = sorted[Math.floor(rad.length/3)], q2 = sorted[Math.floor(2*rad.length/3)];
    for (const [kind, d] of [['backward', 5], ['backward', 10], ['backward', 15], ['backward', 20], ['right', 10], ['right', 20], ['twist', 10], ['twist', 20], ['jitter', 5], ['jitter', 10]] as const) {
      const u = displaceElectrodes(m.u, kind, d / 1000, m.R);
      const r = (await cortexError(m, u, mesh.ico3, { chunk: 5000 }))!;
      const n = r.shift.length; let mv = 0, s = 0, ple0 = 0; const tiers = [[0,0],[0,0],[0,0]];
      for (let k = 0; k < n; k++) { if (r.shift[k] > 0) mv++; s += r.shift[k]; ple0 += r.ple0[k]; const t = rad[k] < q1 ? 0 : rad[k] < q2 ? 1 : 2; tiers[t][0] += r.shift[k]; tiers[t][1]++; }
      const ss = Float64Array.from(r.shift).sort();
      log(method, kind, d, 'moved%', (100*mv/n).toFixed(1), 'mean', (1e3*s/n).toFixed(2), 'p90', (1e3*ss[Math.floor(0.9*(n-1))]).toFixed(2), 'ple0', (1e3*ple0/n).toFixed(2), 'deep/mid/sup mean', tiers.map(t => (1e3*t[0]/t[1]).toFixed(2)).join('/'), 'radii', (q1*1e3).toFixed(0), (q2*1e3).toFixed(0));
    }
  }
}, 120000);
