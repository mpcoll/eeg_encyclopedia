import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources, labelVertices, vertexPlace, vertexDistance } from '../../data/sourceModel';
import { parseEegbciCsd } from '../../data/eegbciCsd';
import { labelCentre } from '../../../components/demos/source/bfShared';
import { makeTruth, simulate } from '../../../components/demos/source/sbSim';
import { backgroundNoiseCov, twoSourceCov, dicsContrast } from '../beamformer';
import { filterPower, makeLcmv, makeMinNorm } from '../inverse';
import { gammaMap, mxne } from '../sparse';
const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
it('numbers', () => {
  const L: string[] = [];
  const lf0 = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
  const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
  const lf = pickMontage(lf0, '64');
  const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
  const n = lf.nChan;
  const col = (j: number) => Float64Array.from({ length: n }, (_, c) => lf.G[c * lf.nSrc + j]);
  const N = backgroundNoiseCov(gain);
  const a = labelCentre(mesh, 'transversetemporal', 'lh'), b = labelCentre(mesh, 'transversetemporal', 'rh');
  L.push(`dist a-b ${(vertexDistance(mesh, a, b) * 100).toFixed(1)} cm`);
  const dspm = makeMinNorm(gain, N, 'dSPM');
  for (const rho of [0, 0.5, 0.8, 0.9, 0.95, 1]) for (const m of ['lcmv', 'dspm']) {
    const C = twoSourceCov(col(a), col(b), 20, 20, rho, N);
    const inv = m === 'lcmv' ? makeLcmv(gain, C, N, { reg: 0.05 }) : dspm;
    const p = filterPower(inv, C), pn = filterPower(inv, N);
    const db = Array.from(p, (x, j) => 10 * Math.log10(x / pn[j]));
    let k = 0; db.forEach((x, j) => { if (x > db[k]) k = j; });
    L.push(`corr ${m} rho ${rho}: L ${db[a].toFixed(2)} R ${db[b].toFixed(2)} peak ${db[k].toFixed(2)} ${vertexPlace(mesh, k)} ${(Math.min(vertexDistance(mesh, k, a), vertexDistance(mesh, k, b)) * 100).toFixed(2)}cm`);
  }
  const v = labelCentre(mesh, 'precentral', 'lh');
  const SAMPLES = [0, 5000, 1000, 300, 120, 80], REGS = [0, 0.001, 0.01, 0.05, 0.1, 0.5, 1];
  for (const ns of SAMPLES) for (const reg of REGS) for (const wn of ['unit-noise-gain', 'unit-gain'] as const) {
    if (wn === 'unit-gain' && reg !== 0.05) continue;
    const C = twoSourceCov(col(v), new Float64Array(n), 20, 0, 0, N, ns || undefined, 5);
    const inv = makeLcmv(gain, C, N, { reg, weightNorm: wn });
    const p = filterPower(inv, C), pn = filterPower(inv, N);
    const vals = wn === 'unit-gain' ? Array.from(p) : Array.from(p, (x, j) => 10 * Math.log10(x / pn[j]));
    let k = 0; vals.forEach((x, j) => { if (x > vals[k]) k = j; });
    L.push(`set ${ns} reg ${reg} ${wn}: peak ${vals[k].toFixed(2)} ${vertexPlace(mesh, k)} err ${(vertexDistance(mesh, k, v) * 100).toFixed(2)}cm src ${vals[v].toFixed(2)}`);
  }
  const csd = parseEegbciCsd(JSON.parse(readFileSync(resolve(root, 'public/data/bf_eegbci_csd.json'), 'utf8')), new Int16Array(rd('public/data/bf_eegbci_csd.bin')));
  L.push(`csd trials ${JSON.stringify(csd.meta.n_trials).slice(0, 300)}`);
  const lfc = pickMontage(lf0, csd.meta.channels); const g2 = { G: lfc.G, nChan: lfc.nChan, nSrc: lfc.nSrc };
  for (const task of ['execution', 'imagery'] as const) for (const hand of ['left', 'right'] as const) for (const band of ['alpha', 'beta'] as const) for (const subj of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) {
    if (subj && !(task === 'execution' && band === 'alpha' && hand === 'right')) continue;
    const subs = subj ? [subj] : csd.meta.subjects;
    const acc = new Float64Array(g2.nSrc);
    for (const s of subs) { const lr = dicsContrast(g2, csd.get(s, task, hand, band), csd.get(s, task, 'rest', band)).logRatio; lr.forEach((x, j) => (acc[j] += x / subs.length)); }
    const pct = Array.from(acc, (x) => 100 * (10 ** x - 1));
    let k = 0; pct.forEach((x, j) => { if (x < pct[k]) k = j; });
    const mean = (vs: number[]) => vs.reduce((s, q) => s + pct[q], 0) / vs.length;
    L.push(`dics ${task} ${hand} ${band} s${subj}: min ${pct[k].toFixed(1)} ${vertexPlace(mesh, k)} preL ${mean(labelVertices(mesh, 'precentral', 'lh')).toFixed(1)} preR ${mean(labelVertices(mesh, 'precentral', 'rh')).toFixed(1)}`);
  }
  const l3 = pickSources(pickMontage(lf0, '64'), mesh.ico3); const g3 = { G: l3.G, nChan: l3.nChan, nSrc: l3.nSrc };
  const N3 = backgroundNoiseCov(g3);
  const seeds: [number, number] = [labelCentre(mesh, 'superiortemporal', 'lh'), labelCentre(mesh, 'inferiorparietal', 'rh')];
  const d3 = makeMinNorm(g3, N3, 'dSPM');
  for (const sc of ['two', 'patch'] as const) for (const snr of [0.5, 1, 2, 5]) {
    const truth = makeTruth(mesh, sc, seeds);
    const { data } = simulate(g3, truth, N3, snr);
    const dist = (act: number[]) => truth.centres.map((c) => (act.length ? Math.min(...act.map((q) => vertexDistance(mesh, mesh.ico3[q], mesh.ico3[c]))) * 100 : NaN).toFixed(2)).join(',');
    L.push(`sp ${sc} snr ${snr}: truth ${truth.sources.length} ${truth.centres.map((c) => vertexPlace(mesh, mesh.ico3[c])).join('/')}`);
    for (const al of [10, 30, 50, 70, 90]) { const r = mxne(g3, N3, data, { alpha: al }); L.push(`  mxne ${al}: n ${r.active.length} dist ${dist(r.active)} ev ${(100 * r.explained).toFixed(1)} it ${r.iterations}`); }
    for (const ga of [0.5, 1, 2, 4, 8]) { const r = gammaMap(g3, N3, data, { alpha: ga, maxIter: 600 }); const pk = Math.max(...r.rms); const act = r.active.filter((j) => r.rms[j] > 1e-3 * pk); L.push(`  gamma ${ga}: n ${act.length} dist ${dist(act)} ev ${(100 * r.explained).toFixed(1)} it ${r.iterations} conv ${r.converged}`); }
    const st = d3.applyTimes(data); const rms = Array.from(st, (r) => Math.sqrt(r.reduce((s2, x) => s2 + x * x, 0) / r.length));
    let k = 0; rms.forEach((x, j) => { if (x > rms[k]) k = j; });
    L.push(`  dspm peak ${vertexPlace(mesh, mesh.ico3[k])} dist ${dist([k])}`);
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/E/numbers.txt', L.join('\n') + '\n');
}, 600000);
