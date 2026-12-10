import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeVolume, pickVolumeMontage } from '../../data/sourceVolume';
import { decodeLeadfield, decodeMesh, pickMontage, simulateScalp } from '../../data/sourceModel';
import { prepareMusic, musicScan, rapMusic } from '../music';
import { dist, fitMulti, fitSingle, momentNorm, multiStart, toMatrix, scanSymmetric } from '../dipoleFit';
import { labelVertex, patchVertices, patchMap, patchSummary, depthBelowScalp, nearestLabel } from '../../../components/demos/source/dfShared';
const root = resolve(__dirname, '../../../..');
function rp(name: string) { const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8')); const b = readFileSync(resolve(root, `public/data/${name}.bin`)); return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const; }
const mesh = decodeMesh(...(rp('src_mesh') as any));
const fixed = decodeLeadfield(...(rp('src_lf_fixed') as any));
const vol0 = decodeVolume(...(rp('src_vol_lf') as any));
const f = (x: number) => (x * 1000).toFixed(1);
it.skip('explore single', () => {
  const presets: [string, number][] = [
    ['sf crown', labelVertex(mesh, 'superiorfrontal', 'lh', 'crown')],
    ['precentral sulcus', labelVertex(mesh, 'precentral', 'lh', 'sulcus')],
    ['transversetemporal', labelVertex(mesh, 'transversetemporal', 'lh')],
    ['post cingulate', labelVertex(mesh, 'posteriorcingulate', 'lh')],
    ['lat occ crown', labelVertex(mesh, 'lateraloccipital', 'rh', 'crown')],
  ];
  for (const mont of ['64', '19'] as const) {
    const lf = pickMontage(fixed, mont, { mesh });
    const vol = pickVolumeMontage(vol0, mont, { mesh });
    for (const [name, v] of presets) for (const r of [0, 0.01, 0.02, 0.03]) {
      const verts = patchVertices(mesh, v, r);
      const per = 20 / verts.length;
      const y = patchMap(lf, verts, per);
      const sum = patchSummary(mesh, verts, per);
      const { Y, nT } = toMatrix(y);
      const t0 = performance.now();
      const fit = fitSingle(vol, Y, nT);
      const t1 = performance.now();
      console.log(mont, name, 'r', r, 'n', verts.length, 'gof', fit.gof.toFixed(4), 'err', f(dist(fit.pos[0], sum.centroid)), 'depth true', f(depthBelowScalp(mesh, sum.centroid)), 'fit', f(depthBelowScalp(mesh, fit.pos[0])), 'Q', momentNorm(fit.moments[0], 1).toFixed(1), 'net', sum.netNorm.toFixed(1), 'ms', (t1 - t0).toFixed(0), nearestLabel(mesh, fit.pos[0]));
    }
  }
});

it.skip('explore two', () => {
  const L = labelVertex(mesh, 'transversetemporal', 'lh'), R = labelVertex(mesh, 'transversetemporal', 'rh');
  for (const mont of ['erpcore', '64', 'all'] as const) {
    const lf = pickMontage(fixed, mont, { mesh });
    const vol = pickVolumeMontage(vol0, mont, { mesh });
    for (const snr of [Infinity, 10]) {
      const { data } = simulateScalp(lf, [{ index: L, amplitude: 20 }, { index: R, amplitude: 20 }], { snr, seed: 3 });
      const { Y, nT } = toMatrix(data.map((r) => r[0]));
      const one = fitSingle(vol, Y, nT);
      const t0 = performance.now();
      const two = fitMulti(vol, Y, nT, 2);
      const t1 = performance.now();
      const sym = scanSymmetric(vol, Y, nT);
      const three = fitMulti(vol, Y, nT, 3);
      console.log(mont, snr, 'one', one.gof.toFixed(4), one.pos[0].map(f).join(','), nearestLabel(mesh, one.pos[0]), '| two', two.gof.toFixed(4), two.pos.map((p) => p.map(f).join(',')).join(' / '), 'err', f(Math.min(dist(two.pos[0], [mesh.pos[3*L],mesh.pos[3*L+1],mesh.pos[3*L+2]]), dist(two.pos[1], [mesh.pos[3*L],mesh.pos[3*L+1],mesh.pos[3*L+2]]))), 'ms', (t1-t0).toFixed(0), '| sym', sym.gof[sym.best].toFixed(4), '| three', three.gof.toFixed(4));
    }
    const { data } = simulateScalp(lf, [{ index: L, amplitude: 20 }, { index: R, amplitude: 20 }], { snr: 10, seed: 3 });
    const { Y, nT } = toMatrix(data.map((r) => r[0]));
    const t0 = performance.now();
    const ms = multiStart(vol, Y, nT, 2, 12, 5);
    console.log(mont, 'multistart ms', (performance.now()-t0).toFixed(0), ms.map((m) => m.gof.toFixed(3) + '@' + m.pos.map((p) => p.map(f).join(',')).join('/')).join(' ; '));
  }
});

it.skip('explore mmn', () => {
  const meta = JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_mmn.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/erpcore_mmn.bin'));
  const raw = new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const nc = meta.channels.length, ns = meta.subjects.length, nt = meta.n_times;
  const at = (c: number, s: number, ch: number, t: number) => raw[((c * ns + s) * nc + ch) * nt + t] * meta.scale_uv;
  const times = Array.from({ length: nt }, (_, i) => meta.tmin + i / meta.sfreq);
  const vol = pickVolumeMontage(vol0, meta.channels_mne);
  const map = (subs: number[], lo: number, hi: number) => {
    const y = new Float64Array(nc);
    const w = times.map((t, i) => (t >= lo && t <= hi ? i : -1)).filter((i) => i >= 0);
    for (const s of subs) for (let ch = 0; ch < nc; ch++) for (const t of w) y[ch] += (at(0, s, ch, t) - at(1, s, ch, t)) / (subs.length * w.length);
    const m = y.reduce((a, b) => a + b, 0) / nc; return y.map((v) => v - m);
  };
  const all = Array.from({ length: ns }, (_, i) => i);
  for (const [lo, hi] of [[0.125, 0.225], [0.17, 0.21]]) {
    const { Y, nT } = toMatrix(map(all, lo, hi));
    const one = fitSingle(vol, Y, nT);
    const two = fitMulti(vol, Y, nT, 2);
    const sym = scanSymmetric(vol, Y, nT);
    console.log('MMN', lo, hi, 'one', one.gof.toFixed(4), one.pos[0].map(f).join(','), nearestLabel(mesh, one.pos[0]), momentNorm(one.moments[0], 1).toFixed(1), '| two', two.gof.toFixed(4), two.pos.map((p) => p.map(f).join(',') + ' ' + nearestLabel(mesh, p)).join(' / '), '| sym', sym.gof[sym.best].toFixed(4), [...sym.pairs[sym.best]].map((p) => [0,1,2].map((k) => f(vol.pos[3*p+k])).join(',')).join(' / '));
    // noise: baseline map RMS vs signal RMS
  }
  // noise floor: baseline (-200..0) mean map RMS per sample vs window
  const yb = map(all, -0.2, 0); console.log('baseline map rms', Math.sqrt(yb.reduce((a, v) => a + v * v, 0) / nc).toFixed(3), 'signal rms', Math.sqrt(map(all, 0.125, 0.225).reduce((a, v) => a + v * v, 0) / nc).toFixed(3));
  // bootstrap
  let seed = 11; const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const t0 = performance.now(); const pts: string[] = []; const xs: number[] = [];
  for (let k = 0; k < 40; k++) {
    const subs = all.map(() => Math.floor(r() * ns));
    const { Y, nT } = toMatrix(map(subs, 0.125, 0.225));
    const one = fitSingle(vol, Y, nT);
    pts.push(one.pos[0].map(f).join(',')); xs.push(one.pos[0][0]);
  }
  console.log('boot ms', (performance.now() - t0).toFixed(0), pts.slice(0, 12).join(' ; '));
});

it.skip('explore music', () => {
  const free = decodeLeadfield(...(rp('src_lf_free') as any));
  const ico3 = mesh.ico3;
  const A = labelVertex(mesh, 'superiortemporal', 'lh'), B = labelVertex(mesh, 'inferiorparietal', 'rh', 'crown'), C = labelVertex(mesh, 'precentral', 'lh', 'crown');
  for (const mont of ['64'] as const) {
    const lf = pickMontage(fixed, mont, { mesh });
    const lfF = pickMontage(free, mont, { mesh });
    const nT = 200;
    const t = Array.from({ length: nT }, (_, i) => i / 200);
    for (const rho of [0, 0.5, 0.9, 0.99, 1]) {
      const s1 = t.map((x) => Math.sin(2 * Math.PI * 7 * x));
      const so = t.map((x) => Math.cos(2 * Math.PI * 7 * x));
      const s2 = s1.map((v, i) => rho * v + Math.sqrt(1 - rho * rho) * so[i]);
      const { data } = simulateScalp(lf, [{ index: A, amplitude: s1.map((v) => 20 * v) }, { index: B, amplitude: s2.map((v) => 20 * v) }], { snr: 5, seed: 2 });
      const { Y } = toMatrix(data);
      const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, nT);
      const sc = musicScan(prep, 2);
      // top two separated peaks
      const order = Array.from(sc.corr.keys()).sort((a, b) => sc.corr[b] - sc.corr[a]);
      const p1 = order[0]; const p2 = order.find((j) => dist([mesh.pos[3*ico3[j]],mesh.pos[3*ico3[j]+1],mesh.pos[3*ico3[j]+2]], [mesh.pos[3*ico3[p1]],mesh.pos[3*ico3[p1]+1],mesh.pos[3*ico3[p1]+2]]) > 0.03)!;
      const d = (j: number, v: number) => f(dist([mesh.pos[3*ico3[j]],mesh.pos[3*ico3[j]+1],mesh.pos[3*ico3[j]+2]], [mesh.pos[3*v],mesh.pos[3*v+1],mesh.pos[3*v+2]]));
      const rap = rapMusic(prep, 2);
      const r1 = rap.steps[0].source, r2 = rap.steps[1].source;
      console.log('MUSIC rho', rho, 'eig', Array.from(prep.eig.slice(0, 4)).map((e) => e.toExponential(2)).join(','), 'peaks', sc.corr[p1].toFixed(3), sc.corr[p2].toFixed(3), 'p1->A', d(p1, A), 'p1->B', d(p1, B), 'p2->A', d(p2, A), 'p2->B', d(p2, B), nearestLabel(mesh, [mesh.pos[3*ico3[p1]],mesh.pos[3*ico3[p1]+1],mesh.pos[3*ico3[p1]+2]]), '| rap', rap.steps.map((s) => s.peak.toFixed(3)).join(','), 'r->A', Math.min(+d(r1, A), +d(r2, A)), 'r->B', Math.min(+d(r1, B), +d(r2, B)));
    }
  }
});

it.skip('explore music real', () => {
  const free = decodeLeadfield(...(rp('src_lf_free') as any));
  const ico3 = mesh.ico3;
  for (const [par, lo, hi, c0, c1] of [['n170', 0.11, 0.15, 0, 1], ['mmn', 0.125, 0.225, 0, 1], ['n170', 0.08, 0.2, 0, 1], ['p3', 0.3, 0.6, 0, 1], ['n400', 0.3, 0.5, 0, 1]] as const) {
    const meta = JSON.parse(readFileSync(resolve(root, `public/data/erpcore_${par}.json`), 'utf8'));
    const b = readFileSync(resolve(root, `public/data/erpcore_${par}.bin`));
    const raw = new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    const nc = meta.channels.length, ns = meta.subjects.length, nt = meta.n_times;
    const at = (c: number, s: number, ch: number, t: number) => raw[((c * ns + s) * nc + ch) * nt + t] * meta.scale_uv;
    const idx = Array.from({ length: nt }, (_, i) => i).filter((i) => { const tt = meta.tmin + i / meta.sfreq; return tt >= lo && tt <= hi; });
    const Yr = Array.from({ length: nc }, (_, ch) => idx.map((t) => { let s = 0; for (let k = 0; k < ns; k++) s += at(c0, k, ch, t) - at(c1, k, ch, t); return s / ns; }));
    const lfF = pickMontage(free, meta.channels_mne);
    const { Y, nT } = toMatrix(Yr);
    const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, nT);
    for (const trap of [false]) {
      const rap = rapMusic(prep, 2, { trap });
      console.log('REAL', par, meta.conditions.join('-'), lo, hi, 'eig', Array.from(prep.eig.slice(0, 4)).map((e) => (e / prep.eig[0]).toFixed(3)).join(','), 'rap', rap.steps.map((s) => s.peak.toFixed(3) + ' ' + nearestLabel(mesh, [mesh.pos[3*ico3[s.source]],mesh.pos[3*ico3[s.source]+1],mesh.pos[3*ico3[s.source]+2]])).join(' | '), 'gof', rap.gof.toFixed(3));
    }
  }
});

it('explore rap', () => {
  const free = decodeLeadfield(...(rp('src_lf_free') as any));
  const ico3 = mesh.ico3;
  const P = (j: number) => [mesh.pos[3*ico3[j]],mesh.pos[3*ico3[j]+1],mesh.pos[3*ico3[j]+2]];
  const V = (v: number) => [mesh.pos[3*v],mesh.pos[3*v+1],mesh.pos[3*v+2]];
  const cfgs: Record<string, number[]> = {
    a: [labelVertex(mesh, 'precentral', 'lh', 'crown'), labelVertex(mesh, 'supramarginal', 'lh', 'crown'), labelVertex(mesh, 'superiortemporal', 'rh')],
    b: [labelVertex(mesh, 'precentral', 'lh', 'crown'), labelVertex(mesh, 'postcentral', 'lh', 'crown'), labelVertex(mesh, 'lateraloccipital', 'rh', 'crown')],
    c: [labelVertex(mesh, 'caudalmiddlefrontal', 'lh', 'crown'), labelVertex(mesh, 'superiorparietal', 'lh', 'crown'), labelVertex(mesh, 'precuneus', 'rh')],
  };
  for (const [name, src] of Object.entries(cfgs)) {
    console.log('CFG', name, 'pair dist', f(dist(V(src[0]), V(src[1]))));
    const lf = pickMontage(fixed, '64', { mesh });
    const lfF = pickMontage(free, '64', { mesh });
    const nT = 200; const t = Array.from({ length: nT }, (_, i) => i / 200);
    const amps = [t.map((x) => 20*Math.sin(2*Math.PI*7*x)), t.map((x) => 20*Math.sin(2*Math.PI*11*x + 1)), t.map((x) => 15*Math.sin(2*Math.PI*4*x + 2))];
    for (const snr of [5, 2]) {
      const { data } = simulateScalp(lf, src.map((v, i) => ({ index: v, amplitude: amps[i] })), { snr, seed: 2 });
      const { Y } = toMatrix(data);
      const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, nT);
      const sc = musicScan(prep, 3);
      const order = Array.from(sc.corr.keys()).sort((a, b) => sc.corr[b] - sc.corr[a]);
      const peaks: number[] = [];
      for (const j of order) { if (peaks.every((p) => dist(P(p), P(j)) > 0.025)) peaks.push(j); if (peaks.length === 3) break; }
      const err = (list: number[]) => src.map((v) => f(Math.min(...list.map((j) => dist(P(j), V(v)))))).join(',');
      const rap = rapMusic(prep, 3); const trap = rapMusic(prep, 3, { trap: true });
      console.log('  snr', snr, 'music peaks', peaks.map((j) => sc.corr[j].toFixed(3)).join(','), 'err', err(peaks), '| rap', rap.steps.map((s) => s.peak.toFixed(3)).join(','), 'err', err(rap.steps.map((s) => s.source)), '| trap', trap.steps.map((s) => s.peak.toFixed(3)).join(','), 'err', err(trap.steps.map((s) => s.source)));
    }
  }
});
