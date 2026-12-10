import { it } from 'vitest';
import { readFileSync, writeFileSync } from 'fs';
import { decodeRaw, rereference } from '../../../../lib/data/erpcoreRaw';
import { mneFilter } from '../../../../lib/dsp/pipelineFilter';
import { cutEpochs, baselineCorrect, averageOf, windowMean } from '../../../../lib/dsp/epochBaseline';
const load = (l: string) => { const meta = JSON.parse(readFileSync(`public/data/erpcore_raw_${l}.json`, 'utf8')); const buf = readFileSync(`public/data/erpcore_raw_${l}.bin`); return decodeRaw(meta, new Int16Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))); };
function rms60(x: ArrayLike<number>, fs: number) { const y = mneFilter(x, fs, 55, 65); let ss = 0; for (const v of y) ss += v * v; return Math.sqrt(ss / y.length); }
function rms60old(x: ArrayLike<number>, fs: number) { let c = 0, s = 0; for (let i = 0; i < x.length; i++) { c += x[i] * Math.cos(2 * Math.PI * 60 * i / fs); s += x[i] * Math.sin(2 * Math.PI * 60 * i / fs); } const a = 2 * Math.hypot(c, s) / x.length; return a / Math.SQRT2; }
it('pairs', () => {
  const out: string[] = [];
  const raw = load('typical'); const ch = raw.meta.channels; const fs = 256;
  const ref = rereference(raw.data, ch, 'p9p10');
  const stim = raw.meta.events.filter((e) => e.type === 'rare' || e.type === 'frequent');
  const samp = stim.map((e) => e.sample + 7);
  for (const hp of [0.1, 0.5, 1]) {
    const x = ref[ch.indexOf('Pz')];
    const before = cutEpochs(mneFilter(x, fs, hp, 30), fs, samp, -0.2, 0.8);
    const raw_ep = cutEpochs(x, fs, samp, -0.2, 0.8);
    const after = raw_ep.epochs.map((e) => mneFilter(e, fs, hp, 30));
    const p3 = (eps: Float64Array[]) => { const b = eps.map((e) => baselineCorrect(e, before.times, -0.2, 0)); const r = averageOf(b.filter((_, j) => stim[before.kept[j]].type === 'rare')); const f = averageOf(b.filter((_, j) => stim[before.kept[j]].type === 'frequent')); return windowMean(r.map((v, i) => v - f[i]), before.times, 0.3, 0.6); };
    out.push(`hp ${hp}: before ${p3(before.epochs).toFixed(3)} after ${p3(after).toFixed(3)}`);
  }
  const bad = load('badchan'); const bch = bad.meta.channels;
  const scalp = bch.slice(0, 30);
  const good = scalp.filter((c) => c !== 'F3' && c !== 'C4');
  const avgAll = rereference(bad.data, bch, 'average');
  const avgGood = rereference(bad.data, bch, 'average', good);
  const p910 = rereference(bad.data, bch, 'p9p10');
  for (const c of ['Pz', 'O1', 'Fz', 'Cz', 'P9', 'F3', 'C4']) out.push(`${c}: p9p10 ${rms60(p910[bch.indexOf(c)], fs).toFixed(2)} avgAll ${rms60(avgAll[bch.indexOf(c)], fs).toFixed(2)} avgGood ${rms60(avgGood[bch.indexOf(c)], fs).toFixed(2)}`);
  const med = (r: Float64Array[]) => { const v = good.map((c) => rms60(r[bch.indexOf(c)], fs)).sort((a, b) => a - b); return v[Math.floor(v.length / 2)].toFixed(2); };
  out.push(`median good: p9p10 ${med(p910)} avgAll ${med(avgAll)} avgGood ${med(avgGood)}`);
  // rejection before/after high-pass, typical, scalp channels, ptp > thr
  for (const thr of [100, 150, 200]) {
    const count = (data: Float64Array[]) => { let n = 0; const ep = data.slice(0, 30).map((x) => cutEpochs(x, fs, samp, -0.2, 0.8).epochs); for (let k = 0; k < samp.length; k++) { let badk = false; for (let c = 0; c < 30; c++) { const e = ep[c][k]; let lo = Infinity, hi = -Infinity; for (const v of e) { lo = Math.min(lo, v); hi = Math.max(hi, v); } if (hi - lo > thr) badk = true; } if (badk) n++; } return n; };
    out.push(`thr ${thr}: unfiltered ${count(ref)} hp0.1 ${count(ref.map((x, c) => c < 30 ? mneFilter(x, fs, 0.1, null) : x))}`);
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_pairs.txt', out.join('\n'));
});
