import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, labelVertices, vertexPlace } from '../../data/sourceModel';
import { parseEegbciCsd } from '../../data/eegbciCsd';
import { labelCentre } from '../../../components/demos/source/bfShared';
import { backgroundNoiseCov, twoSourceCov, dicsContrast } from '../beamformer';
import { filterPower, makeLcmv, makeMinNorm } from '../inverse';
import { correlationCode, settingsCode, realDicsCode } from '../../../components/demos/source/code/beamformers';
import { sparseCode } from '../../../components/demos/source/code/sparseBayesian';
import { makeTruth, simulate } from '../../../components/demos/source/sbSim';
import { gammaMap, mxne } from '../sparse';
import { pickSources, vertexDistance } from '../../data/sourceModel';
const root = resolve(__dirname, '../../../..');
const OUT = '/tmp/claude-0/s/893837794733/scratchpad/src/E/py/';
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
it('codegen', () => {
  const lf0 = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
  const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
  const lf = pickMontage(lf0, '64');
  const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
  const n = lf.nChan;
  const col = (j: number) => Float64Array.from({ length: n }, (_, c) => lf.G[c * lf.nSrc + j]);
  const a = labelCentre(mesh, 'transversetemporal', 'lh'), b = labelCentre(mesh, 'transversetemporal', 'rh');
  const N = backgroundNoiseCov(gain);
  const lines: string[] = [];
  for (const method of ['lcmv', 'dspm'] as const) {
    const C = twoSourceCov(col(a), col(b), 20, 20, 0.5, N);
    const inv = method === 'lcmv' ? makeLcmv(gain, C, N, { reg: 0.05 }) : makeMinNorm(gain, N, 'dSPM');
    const p = filterPower(inv, C), pn = filterPower(inv, N);
    const db = Array.from(p, (x, j) => 10 * Math.log10(x / pn[j]));
    let k = 0; db.forEach((x, j) => { if (x > db[k]) k = j; });
    lines.push(`corr_${method}: left ${db[a].toFixed(2)} right ${db[b].toFixed(2)} peak ${db[k].toFixed(2)} at ${k}`);
    writeFileSync(OUT + `cg_corr_${method}.py`, correlationCode(0.5, method, [a, b]));
  }
  const v = labelCentre(mesh, 'precentral', 'lh');
  for (const [ns, reg, wn] of [[0, 0.05, 'unit-noise-gain'], [0, 0.05, 'unit-gain'], [120, 0.05, 'unit-noise-gain']] as const) {
    const C = twoSourceCov(col(v), new Float64Array(n), 20, 0, 0, N, ns || undefined, 5);
    const inv = makeLcmv(gain, C, N, { reg, weightNorm: wn });
    const p = filterPower(inv, C), pn = filterPower(inv, N);
    const vals = wn === 'unit-gain' ? Array.from(p) : Array.from(p, (x, j) => 10 * Math.log10(x / pn[j]));
    let k = 0; vals.forEach((x, j) => { if (x > vals[k]) k = j; });
    lines.push(`set_${ns}_${wn}: peak ${vals[k].toFixed(3)} at ${k} src ${vals[v].toFixed(3)}`);
    writeFileSync(OUT + `cg_set_${ns}_${wn}.py`, settingsCode(v, ns, reg, wn));
  }
  const csd = parseEegbciCsd(JSON.parse(readFileSync(resolve(root, 'public/data/bf_eegbci_csd.json'), 'utf8')), new Int16Array(rd('public/data/bf_eegbci_csd.bin')));
  const lfc = pickMontage(lf0, csd.meta.channels);
  const g2 = { G: lfc.G, nChan: lfc.nChan, nSrc: lfc.nSrc };
  for (const subj of [1, 0]) {
    const subs = subj ? [subj] : csd.meta.subjects;
    const acc = new Float64Array(g2.nSrc);
    for (const s of subs) { const lr = dicsContrast(g2, csd.get(s, 'execution', 'right', 'alpha'), csd.get(s, 'execution', 'rest', 'alpha')).logRatio; lr.forEach((x, j) => (acc[j] += x / subs.length)); }
    const pct = Array.from(acc, (x) => 100 * (10 ** x - 1));
    let k = 0; pct.forEach((x, j) => { if (x < pct[k]) k = j; });
    const mean = (vs: number[]) => vs.reduce((s, q) => s + pct[q], 0) / vs.length;
    lines.push(`dics_${subj}: min ${pct[k].toFixed(2)} at ${k} ${vertexPlace(mesh, k)} preL ${mean(labelVertices(mesh, 'precentral', 'lh')).toFixed(2)} preR ${mean(labelVertices(mesh, 'precentral', 'rh')).toFixed(2)}`);
    writeFileSync(OUT + `cg_dics2_${subj}.py`, realDicsCode(subj, 'execution', 'right', 'alpha'));
  }
  {
    const l3 = pickSources(pickMontage(lf0, '64'), mesh.ico3);
    const g3 = { G: l3.G, nChan: l3.nChan, nSrc: l3.nSrc };
    const N3 = backgroundNoiseCov(g3);
    const seeds: [number, number] = [labelCentre(mesh, 'superiortemporal', 'lh'), labelCentre(mesh, 'inferiorparietal', 'rh')];
    for (const [sc, method] of [['two', 'mxne'], ['patch', 'gamma'], ['two', 'dspm']] as const) {
      const truth = makeTruth(mesh, sc, seeds);
      const { data } = simulate(g3, truth, N3, 2);
      let act: number[] = []; let rms: Float64Array;
      if (method === 'mxne') { const r = mxne(g3, N3, data, { alpha: 50 }); act = r.active; rms = r.rms; }
      else if (method === 'gamma') { const r = gammaMap(g3, N3, data, { alpha: 2, maxIter: 600 }); rms = r.rms; const pk = Math.max(...r.rms); act = r.active.filter((j) => r.rms[j] > 1e-3 * pk); }
      else { const st = makeMinNorm(g3, N3, 'dSPM').applyTimes(data); rms = Float64Array.from(st, (r) => Math.sqrt(r.reduce((a, x) => a + x * x, 0) / r.length)); let k = 0; rms.forEach((x, j) => { if (x > rms[k]) k = j; }); act = [k]; }
      const d = truth.centres.map((c) => Math.min(...act.map((a) => vertexDistance(mesh, mesh.ico3[a], mesh.ico3[c]))) * 100);
      lines.push(`sparse_${sc}_${method}: n ${act.length} dist ${d.map((x) => x.toFixed(1)).join(',')} srcs ${truth.sources.length}`);
      writeFileSync(OUT + `cg_sp_${sc}_${method}.py`, sparseCode(sc, method, 2, 50, 2, truth.sources.map((x) => x.idx), truth.centres));
    }
  }
  writeFileSync(OUT + 'cg_browser.txt', lines.join('\n') + '\n');
}, 120000);
