import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources } from '../../data/sourceModel';
import { makeMinNorm, psf } from '../inverse';
import { adHocCov, absArgmax } from '../../../components/demos/source/mnShared';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore9', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf0 = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));
  let mw = 0; for (let j = 0; j < 5124; j++) if (mesh.label[j] < 0) mw++;
  let mw3 = 0; for (const j of mesh.ico3) if (mesh.label[j] < 0) mw3++;
  console.log('medial wall vertices', mw, 'of 5124; ico3', mw3);
  for (const mont of ['64', 'erpcore'] as const) {
    const lf = pickSources(pickMontage(lf0, mont), mesh.ico3); const g = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
    for (const [m, d] of [['MNE', 0], ['MNE', 0.8], ['dSPM', 0.8]] as const) {
      const inv = makeMinNorm(g, adHocCov(lf.nChan), m, { depth: d || null });
      let toMW = 0, deeper = 0; const gn = new Float64Array(lf.nSrc); for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < lf.nSrc; j++) gn[j] += lf.G[c * lf.nSrc + j] ** 2;
      for (let j = 0; j < lf.nSrc; j++) { const p = absArgmax(psf(inv, g, j)); if (mesh.label[mesh.ico3[p]] < 0) toMW++; if (p !== j && gn[p] < gn[j]) deeper++; }
      console.log(mont, m, d, 'peaks on medial wall', (100 * toMW / lf.nSrc).toFixed(1), '% ; peak at weaker-gain source', (100 * deeper / lf.nSrc).toFixed(1), '%');
    }
  }
});
