import { it } from 'vitest';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { decodeTrials, meanInWindow } from '../../data/erpcore';
import { powerGrid, rtSplit } from '../designPower';
import { tTestRel } from '../stats';

it('probe', () => {
  const meta = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/erpcore_p3_trials.json'), 'utf8'));
  const buf = readFileSync(resolve(__dirname, '../../../../public/data/erpcore_p3_trials.bin'));
  const data = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const scores = data.subjects.map((s) => s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]).map((x) => meanInWindow(x, data.times, [300, 600])));
  const v = scores.map((y) => { const m = y.reduce((a, b) => a + b, 0) / y.length; return y.reduce((a, b) => a + (b - m) ** 2, 0) / (y.length - 1); });
  const sdTrial = Math.sqrt(v.reduce((a, b) => a + b, 0) / v.length);
  const out: string[] = [`sdTrial ${sdTrial.toFixed(3)} nMin ${Math.min(...scores.map((y) => y.length))}`];
  const pt = (d: number, sb: number, nP: number, nT: number) => powerGrid(scores, { delta: d, sdEffect: sb, nParticipants: [nP], nTrials: [nT], nSims: 2000, seed: 13 })[0][0];
  for (const [d, sb, nP, nT] of [[1, 1, 24, 20], [1, 1, 24, 40], [1, 1, 24, 60], [1, 1, 48, 20], [1, 1, 48, 10], [1, 0, 24, 20], [1, 0, 24, 40], [1, 0, 24, 60], [1, 2, 24, 20], [1, 2, 24, 60], [1, 2, 48, 20], [0, 0, 24, 20], [2, 1, 24, 20], [1, 1, 12, 60], [1, 1, 24, 10],[1,0,24,10]])
    out.push(`d=${d} sb=${sb} nP=${nP} nT=${nT}: ${pt(d, sb, nP, nT)} sdDiff=${Math.sqrt(sdTrial ** 2 * 2 / nT + sb ** 2).toFixed(2)} noise=${(sdTrial * Math.sqrt(2 / nT)).toFixed(2)}`);
  const sp = data.subjects.map((s) => rtSplit({ trials: s.trials.rare, rt: s.rt.rare, exclude: s.flagged.rare }, data.times, [-400, 50]));
  const fs = meta.sfreq;
  const tr = Float64Array.from({ length: sp[0].fastResp.length }, (_, i) => -0.4 + i / fs);
  const mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length;
  out.push(`rt fast ${mean(sp.map((r) => r.rtFast))} slow ${mean(sp.map((r) => r.rtSlow))} nHalf ${mean(sp.map((r) => r.nPerHalf))} min ${Math.min(...sp.map((r) => r.nPerHalf))}`);
  const ga = (xs: Float64Array[]) => { const o = new Float64Array(xs[0].length); for (const x of xs) for (let t = 0; t < o.length; t++) o[t] += x[t] / xs.length; return o; };
  for (const [lock, w] of [['s', [300, 600]], ['s', [250, 350]], ['s', [200, 300]], ['s', [400, 600]], ['s', [450, 650]], ['r', [-200, 0]], ['r', [-100, 50]], ['r', [-300, -100]]] as [string, [number, number]][]) {
    const times = lock === 's' ? data.times : tr;
    const a = sp.map((r) => meanInWindow(lock === 's' ? r.fastStim : r.fastResp, times, w));
    const b = sp.map((r) => meanInWindow(lock === 's' ? r.slowStim : r.slowResp, times, w));
    const t = tTestRel(a, b);
    out.push(`${lock} ${w}: fast ${mean(a).toFixed(3)} slow ${mean(b).toFixed(3)} t=${t.t.toFixed(3)} p=${t.p.toFixed(4)}`);
  }
  for (const lock of ['s', 'r']) {
    const times = lock === 's' ? data.times : tr;
    for (const k of ['fast', 'slow']) {
      const g = ga(sp.map((r) => (lock === 's' ? (k === 'fast' ? r.fastStim : r.slowStim) : k === 'fast' ? r.fastResp : r.slowResp)));
      let bi = -1; for (let i = 0; i < g.length; i++) if ((lock === 'r' || times[i] >= 0.2 - 1e-9) && (bi < 0 || g[i] > g[bi])) bi = i;
      out.push(`${lock} ${k} peak ${g[bi].toFixed(3)} at ${Math.round(times[bi] * 1000)}`);
    }
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/dr/I/probe.txt', out.join('\n'));
});
