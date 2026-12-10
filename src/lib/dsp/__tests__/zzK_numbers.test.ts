import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { NearestGrid } from '../digitization';
import { checkSim, fiducialSim, type DigHead } from '../digSim';
import { errorStats, exportRoundTrip } from '../edfQuant';
const head: DigHead = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/src_dig_head.json'), 'utf8'));
const grid = new NearestGrid(head.scalp, 8);
it('numbers', () => {
  for (const dir of ['down', 'back'] as const) for (const ears of ['both', 'left'] as const) for (const fit of ['fid', 'icp', 'icpNoFid'] as const) for (const d of [5, 10, 20]) {
    const r = fiducialSim(head, grid, { d, dir, ears, fit, hspNoise: 1, seed: 1 });
    console.log(dir, ears, fit, d, 'angle', r.angle.toFixed(2), 'shift', r.shift.toFixed(2), 'mean', r.mean.toFixed(2), 'max', r.max.toFixed(2), head.names[r.worst]);
  }
  for (const s of ['clean', 'skip', 'double', 'swap', 'lifted', 'moved'] as const) {
    const r = checkSim(head, grid, { scenario: s, threshold: 12, seed: 2 });
    const res = r.residual.filter((v) => v !== null) as number[];
    console.log(s, 'flag', r.flagged.length, r.flagged.slice(0, 4).map((f) => head.names[f.index] + ':' + f.reason).join(' | '), 'dups', r.duplicates.map((d) => d.join(',')), 'scale', r.T.s.toFixed(3), 'inl', r.nInliers, 'median', [...res].sort((a, b) => a - b)[res.length >> 1].toFixed(2), 'max', Math.max(...res).toFixed(1));
  }
  const meta = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/fb_edf_segment.json'), 'utf8'));
  const buf = readFileSync(resolve(__dirname, '../../../../public/data/fb_edf_segment.bin'));
  const all = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const n = meta.n_times;
  const raw = meta.channels.map((_: string, i: number) => all.subarray(i * n, (i + 1) * n));
  const dc = raw.map((x: Float32Array) => { const m = x.reduce((a, b) => a + b, 0) / n; return Float64Array.from(x, (v) => v - m); });
  const fp = meta.channels.indexOf('FP1');
  for (const [nm, data] of [['rec', raw], ['dc', dc]] as const)
    for (const fmt of ['EDF', 'BDF'] as const)
      for (const pr of ['auto', 'channelwise', [-3200, 3200], [-25000, 25000], [-200, 200]] as const) {
        const q = exportRoundTrip(data as any, meta.channel_types, pr as any, fmt);
        const e = errorStats(data[fp], q[fp].decoded);
        const clippedCh = q.filter((x) => x.nClipped > 0).length;
        const worst = Math.max(...q.map((x, i) => errorStats(data[i], x.decoded).maxAbs));
        console.log(nm, fmt, JSON.stringify(pr), 'FP1 range', q[fp].pmin, q[fp].pmax, 'step', q[fp].step.toPrecision(3), 'rms', e.rms.toPrecision(3), 'max', e.maxAbs.toPrecision(3), 'clip%', (100 * q[fp].nClipped / n).toFixed(1), 'clippedCh', clippedCh, 'worst', worst.toPrecision(3));
      }
  // channel offsets and blink sizes
  meta.channels.forEach((c: string, i: number) => { const x = raw[i]; const m = x.reduce((a: number, b: number) => a + b, 0) / n; let lo = Infinity, hi = -Infinity; for (const v of x) { lo = Math.min(lo, v - m); hi = Math.max(hi, v - m); } if (['FP1','FP2','Cz','Oz','HEOG_left','VEOG_lower','P9'].includes(c)) console.log(c, 'mean', m.toFixed(0), 'ptp', (hi - lo).toFixed(0)); });
});
