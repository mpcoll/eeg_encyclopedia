import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeVolume, pickVolumeMontage } from '../../data/sourceVolume';
import { decodeLeadfield, decodeMesh, pickMontage, simulateScalp } from '../../data/sourceModel';
import { dist, fitMulti, fitSingle, momentNorm, toMatrix } from '../dipoleFit';
import { musicScan, prepareMusic, rapMusic } from '../music';
import { labelVertex, patchVertices, patchSummary } from '../../../components/demos/source/dfShared';
import { pickPeaks, sourceTimeCourses, threeTimeCourses } from '../../../components/demos/source/muShared';
import { singleFitCode, twoFitCode } from '../../../components/demos/source/code/dipoleFitting';
import { musicScanCode, rapMusicCode } from '../../../components/demos/source/code/music';
const root = resolve(__dirname, '../../../..');
function rp(name: string) { const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8')); const b = readFileSync(resolve(root, `public/data/${name}.bin`)); return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const; }
const mesh = decodeMesh(...(rp('src_mesh') as any));
const fixed = decodeLeadfield(...(rp('src_lf_fixed') as any));
const free = decodeLeadfield(...(rp('src_lf_free') as any));
const vol0 = decodeVolume(...(rp('src_vol_lf') as any));
it('snips', () => {
  const out: string[] = [];
  const fs = mesh.meta.fs_vertno as [number[], number[]];
  // single: crown r=10, 64, no noise
  const c = labelVertex(mesh, 'superiorfrontal', 'lh', 'crown');
  for (const r of [0, 10]) {
    const lf = pickMontage(fixed, '64', { mesh }); const vol = pickVolumeMontage(vol0, '64', { mesh });
    const verts = patchVertices(mesh, c, r / 1000); const per = 20 / verts.length;
    const sim = simulateScalp(lf, verts.map((v) => ({ index: v, amplitude: per })), {});
    const { Y, nT } = toMatrix(sim.data.map((x) => x[0])); const fit = fitSingle(vol, Y, nT); const s = patchSummary(mesh, verts, per);
    out.push(`#BROWSER single r=${r}: n=${verts.length} gof ${(fit.gof*100).toFixed(2)} Q ${momentNorm(fit.moments[0],1).toFixed(1)} net ${s.netNorm.toFixed(1)} err ${(dist(fit.pos[0], s.centroid)*1000).toFixed(1)}`);
    out.push('#FILE single' + r + '\n' + singleFitCode({ centreVertex: c, fsVertno: fs, nLh: mesh.nLh, radiusMm: r, total: 20, montage: mesh.montages['64'], snr: Infinity }));
  }
  const src2 = [labelVertex(mesh, 'transversetemporal', 'lh'), labelVertex(mesh, 'transversetemporal', 'rh')];
  { const lf = pickMontage(fixed, 'erpcore', { mesh }); const vol = pickVolumeMontage(vol0, 'erpcore', { mesh });
    const sim = simulateScalp(lf, src2.map((v) => ({ index: v, amplitude: 20 })), {});
    const { Y, nT } = toMatrix(sim.data.map((x) => x[0])); const one = fitSingle(vol, Y, nT); const two = fitMulti(vol, Y, nT, 2, { refine: false });
    out.push(`#BROWSER two: one gof ${(one.gof*100).toFixed(2)} at ${one.pos[0].map((v) => (v*1000).toFixed(1))} two-grid gof ${(two.gof*100).toFixed(2)} at ${two.pos.map((p) => p.map((v) => (v*1000).toFixed(0)).join(','))}`);
    out.push('#FILE two\n' + twoFitCode({ montage: mesh.montages['erpcore'], vertices: src2, fsVertno: fs, nLh: mesh.nLh, snr: Infinity, nDipoles: 2 })); }
  const srcM = [labelVertex(mesh, 'superiortemporal', 'lh'), labelVertex(mesh, 'inferiorparietal', 'rh', 'crown')];
  { const lf = pickMontage(fixed, '64', { mesh }); const lfF = pickMontage(free, '64', { mesh });
    const tc = sourceTimeCourses(0.9, 200);
    const sig = simulateScalp(lf, [{ index: srcM[0], amplitude: tc[0] }, { index: srcM[1], amplitude: tc[1] }], {});
    const { Y } = toMatrix(sig.data); const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, 200);
    const sc = musicScan(prep, 2); const pk = pickPeaks(mesh, sc.corr, 2);
    const tot = Array.from(prep.eig).reduce((a, b) => a + b, 0);
    out.push(`#BROWSER music (no noise): eig ${Array.from(prep.eig.slice(0, 4)).map((e) => (e/tot).toFixed(4))} peaks ${pk.map((j) => sc.corr[j].toFixed(3))}`);
    out.push('#FILE music\n' + musicScanCode({ vertices: srcM, fsVertno: fs, nLh: mesh.nLh, rho: 0.9, snr: 1e9, rank: 2, montage: mesh.montages['64'] })); }
  const src3 = [labelVertex(mesh, 'precentral', 'lh', 'crown'), labelVertex(mesh, 'postcentral', 'lh', 'crown'), labelVertex(mesh, 'lateraloccipital', 'rh', 'crown')];
  { const lf = pickMontage(fixed, '64', { mesh }); const lfF = pickMontage(free, '64', { mesh });
    const tc = threeTimeCourses(200);
    const sig = simulateScalp(lf, src3.map((v, i) => ({ index: v, amplitude: tc[i] })), {});
    const { Y } = toMatrix(sig.data); const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, 200);
    const rap = rapMusic(prep, 3);
    out.push(`#BROWSER rap (no noise): ${rap.steps.map((s) => s.source + ':' + mesh.ico3[s.source])} gof ${(rap.gof*100).toFixed(1)}`);
    out.push('#FILE rap\n' + rapMusicCode({ vertices: src3, fsVertno: fs, nLh: mesh.nLh, snr: 1e9, montage: mesh.montages['64'] })); }
  console.log(out.join('\n'));
});
