import { test } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeAverages, meanInWindow } from '../../../../lib/data/erpcore';
import { refScores, REAL_REFS, realRefMatrix, rerefChannel, rerefSample } from '../rfReal';
import { arenaRows } from '../RFArena';
import { capElectrodes, potentials, scalpOf, scenarioDipoles, schemeMatrix, relError, SCENARIO_TARGET, type Scenario, type ChannelSet, type Scheme } from '../rfSim';
import { applyVec } from '../../../../lib/dsp/reference';
function load(p: string) {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_${p}.bin`);
  return decodeAverages(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
}
const f = (x: number, d = 2) => x.toFixed(d);
test('numbers', () => {
  const avg = load('n170');
  const nS = avg.meta.subjects.length;
  const diff = avg.meta.channels.map((_, c) => { const o = new Float64Array(avg.meta.n_times); for (let s = 0; s < nS; s++) for (let t = 0; t < o.length; t++) o[t] += (avg.data[0][s][c][t] - avg.data[1][s][c][t]) / nS; return o; });
  const iP = avg.meta.channels.indexOf('PO8'), iC = avg.meta.channels.indexOf('Cz');
  const tms = Array.from(avg.times, (t) => t * 1000); let k = 0; tms.forEach((t, i) => { if (Math.abs(t - 130) < Math.abs(tms[k] - 130)) k = i; });
  console.log('map at', tms[k], 'subjects', nS);
  for (const r of REAL_REFS) {
    const M = realRefMatrix(avg, r);
    const p = meanInWindow(rerefChannel(M, diff, iP), avg.times, [110, 150]);
    const c = meanInWindow(rerefChannel(M, diff, iC), avg.times, [110, 150]);
    const ch = rerefSample(M, diff, k);
    const sc = refScores(avg, r);
    // dz at PO8 per participant
    const s2: number[] = []; for (let s = 0; s < nS; s++) { const a = rerefChannel(M, avg.data[0][s], iP), b = rerefChannel(M, avg.data[1][s], iP); s2.push(meanInWindow(a.map((v, i) => v - b[i]), avg.times, [110, 150])); }
    const m = s2.reduce((a, b) => a + b, 0) / nS; const sd = Math.sqrt(s2.reduce((a, b) => a + (b - m) ** 2, 0) / (nS - 1));
    console.log('EXPL', r, 'PO8', f(p, 3), 'Cz', f(c, 3), 'diff', f(p - c, 3), 'dz', f(m / sd), 'range', f(Math.min(...ch), 3), f(Math.max(...ch), 3), 'arenaN170', f(sc.mean, 3), f(sc.dz));
  }
  for (const p of ['n170', 'mmn', 'n2pc', 'n400', 'p3', 'lrp', 'ern']) {
    const a = load(p);
    console.log('REAL', p, a.meta.subjects.length, REAL_REFS.map((r) => { const x = refScores(a, r); return `${r}:${f(x.mean, r === 'csd' ? 3 : 2)}/${f(x.sd, r === 'csd' ? 3 : 2)}/${f(x.dz)}`; }).join(' '));
  }
  for (const sc of ['posterior', 'temporal', 'n170', 'vertex'] as Scenario[]) for (const set of ['19', '32', '64'] as ChannelSet[]) {
    const rows = arenaRows(sc, set);
    console.log('ARENA', sc, set, rows.map((r) => `${r.s}:${f(r.amp, r.s === 'csd' ? 3 : 2)}|snr${f(r.snr)}|err${Math.round(100 * r.err)}|sh${f(r.shape, 3)}|far${f(r.far)}`).join(' '));
    const names = capElectrodes(set), scalp = scalpOf(set), idx = scalp.map((n) => names.indexOf(n));
    const truth = potentials(scenarioDipoles(sc), names);
    const yw = applyVec(schemeMatrix('rest', names, scalp, 'wrong'), truth);
    console.log('  restWrong', sc, set, f(yw[names.indexOf(SCENARIO_TARGET[sc])]), Math.round(100 * relError(yw, truth, idx)));
  }
  const names = capElectrodes('64'), scalp = scalpOf('64');
  const v = potentials(scenarioDipoles('n170'), names);
  for (const r of ['nose', 'mastoids', 'average', 'infinity'] as Scheme[]) { const y = applyVec(schemeMatrix(r, names, scalp), v); console.log('N170C', r, f(y[names.indexOf('PO8')]), f(y[names.indexOf('Cz')])); }
});
