import { it } from 'vitest';
import { writeFileSync } from 'node:fs';
import { averageWithDelays, detectOnsets, matchOnsets, meanSd, peakIn, percentile, simulateDelays, simulatePhotodiode, visualErp, type ChainParams } from '../displayTiming';
import { findEvents, sampleStim, type CodeSpec } from '../triggers';

it('probe2', () => {
  const out: string[] = [];
  const P: Record<string, ChainParams> = {
    lab: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
    before: { refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
    mac: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: true, dropProb: 0 },
    slow: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 26, position: 0.5, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
    busy: { refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 4, position: 0, triggerJitterMs: 2, extraFrame: false, dropProb: 0.1 },
    before144: { refreshHz: 144, trigger: 'beforeFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
    labBottom: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 4, position: 1, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
  };
  const t = Array.from({ length: 351 }, (_, i) => i - 50);
  const truth = t.map(visualErp);
  out.push(`true P1 ${JSON.stringify(peakIn(t, truth, 30, 200))} N1 ${JSON.stringify(peakIn(t, truth, 100, 280, -1))}`);
  for (const [k, p] of Object.entries(P)) {
    const d = simulateDelays(p, 500, 1);
    const st = meanSd(d);
    let lo = Infinity, hi = -Infinity; for (const x of d) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
    for (const corr of ['none', 'mean']) {
      const avg = averageWithDelays(t, d, corr === 'mean' ? st.mean : 0);
      out.push(`${k} ${corr}: mean ${st.mean.toFixed(3)} sd ${st.sd.toFixed(3)} range ${lo.toFixed(2)}-${hi.toFixed(2)} P1 ${JSON.stringify(peakIn(t, avg, 30, 200))} N1 ${JSON.stringify(peakIn(t, avg, 100, 280, -1))}`);
    }
  }
  // photodiode default and variants
  const delays = simulateDelays({ refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 10, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 }, 40, 5);
  const trueSt = meanSd(delays);
  out.push(`pd true ${trueSt.mean.toFixed(3)} ± ${trueSt.sd.toFixed(3)}`);
  const triggers = Array.from({ length: 40 }, (_, i) => 250 + i * 500);
  const run = (name: string, fs: number, rise: number, pwm: number, depth: number, noise: number, mode: string, thr: number, refr: number) => {
    const pd = simulatePhotodiode({ fs, triggers, delays, durationMs: 100, riseMs: rise, pwmHz: pwm, pwmDepth: depth, noise, lengthMs: 250 + 40 * 500, seed: 9 });
    const lo = percentile(pd.x, 5), hi = percentile(pd.x, 95);
    const level = mode === 'relative' ? lo + thr * (hi - lo) : thr;
    const on = detectOnsets(pd.x, level, Math.round((refr / 1000) * fs));
    const m = matchOnsets(triggers.map((x) => Math.round((x / 1000) * fs)), on, Math.round(0.1 * fs));
    const meas = m.lags.map((l) => (l === null ? null : (l / fs) * 1000));
    const ok = meas.filter((v): v is number => v !== null);
    const err = meas.map((v, i) => (v === null ? null : v - delays[i])).filter((v): v is number => v !== null);
    const st = ok.length > 1 ? meanSd(ok) : { mean: NaN, sd: NaN };
    out.push(`${name}: lo ${lo.toFixed(3)} hi ${hi.toFixed(3)} level ${level.toFixed(3)} onsets ${on.length} missed ${meas.filter((v) => v === null).length} extra ${m.extra} meas ${st.mean.toFixed(3)} ± ${st.sd.toFixed(3)} maxErr ${Math.max(...err.map(Math.abs)).toFixed(3)} meanErr ${(err.reduce((a, b) => a + b, 0) / err.length).toFixed(3)}`);
  };
  run('default', 1024, 2, 0, 0.8, 0.02, 'relative', 0.5, 0);
  run('pwm240', 1024, 2, 240, 0.8, 0.02, 'relative', 0.5, 0);
  run('pwm240 refr50', 1024, 2, 240, 0.8, 0.02, 'relative', 0.5, 50);
  run('pwm240 refr150', 1024, 2, 240, 0.8, 0.02, 'relative', 0.5, 150);
  run('pwm1k', 1024, 2, 1000, 0.8, 0.02, 'relative', 0.5, 0);
  run('rise8', 1024, 8, 0, 0.8, 0.02, 'relative', 0.5, 0);
  run('rise8 thr0.2', 1024, 8, 0, 0.8, 0.02, 'relative', 0.2, 0);
  run('rise8 thr0.9', 1024, 8, 0, 0.8, 0.02, 'relative', 0.9, 0);
  run('noise0.15', 1024, 2, 0, 0.8, 0.15, 'relative', 0.5, 0);
  run('noise0.15 refr150', 1024, 2, 0, 0.8, 0.15, 'relative', 0.5, 150);
  run('fixed0.5', 1024, 2, 0, 0.8, 0.02, 'fixed', 0.5, 0);
  run('fixed0.9 pwm240', 1024, 2, 240, 0.5, 0.02, 'fixed', 0.9, 0);
  run('fs512', 512, 2, 0, 0.8, 0.02, 'relative', 0.5, 0);
  // stim channel default + variants
  const sc = (name: string, fs: number, w: number, gap: number, a: number, b: number, src: 'port' | 'or', phase: number, cons: 'increasing' | boolean, minDur: number, sh: number) => {
    const codes: CodeSpec[] = [{ t: 10, code: a, width: w }, { t: 10 + gap, code: b, width: w, source: src }];
    const { stim } = sampleStim(codes, fs, Math.round(fs * 0.08), phase);
    const r = findEvents(stim, fs, { consecutive: cons, minDuration: minDur / 1000, shortestEvent: sh });
    out.push(`${name}: ${r.error ? 'ERROR ' + r.nShort : JSON.stringify(r.events)}`);
  };
  sc('default', 512, 5, 20, 12, 4, 'port', 0, 'increasing', 0, 2);
  sc('gap3', 512, 5, 3, 12, 4, 'port', 0, 'increasing', 0, 2);
  sc('gap3 true', 512, 5, 3, 12, 4, 'port', 0, true, 0, 2);
  sc('gap3 true sh1', 512, 5, 3, 12, 4, 'port', 0, true, 0, 1);
  sc('gap3 4->12', 512, 5, 3, 4, 12, 'port', 0, 'increasing', 0, 2);
  sc('w1 fs128', 128, 1, 20, 12, 4, 'port', 0, 'increasing', 0, 2);
  sc('w1 fs128 ph0.5', 128, 1, 20, 12, 4, 'port', 0.5, 'increasing', 0, 2);
  sc('w1 fs256 ph0', 256, 1, 20, 12, 4, 'port', 0, 'increasing', 0, 2);
  sc('w1 fs1024', 1024, 1, 20, 12, 4, 'port', 0, 'increasing', 0, 2);
  sc('w1 fs1024 sh1', 1024, 1, 20, 12, 4, 'port', 0, 'increasing', 0, 1);
  sc('or gap3', 512, 5, 3, 12, 4, 'or', 0, 'increasing', 0, 2);
  sc('or gap3 8,1', 512, 5, 3, 8, 1, 'or', 0, 'increasing', 0, 2);
  sc('or 8,1 gap3 w20', 512, 20, 3, 8, 1, 'or', 0, 'increasing', 0, 2);
  sc('or 8,1 gap3 w20 false', 512, 20, 3, 8, 1, 'or', 0, false, 0, 2);
  sc('or 12,4 w20 gap5', 512, 20, 5, 12, 4, 'or', 0, 'increasing', 0, 2);
  sc('gap3 mindur4', 512, 5, 3, 12, 4, 'port', 0, true, 4, 2);
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/dr/I/probe2.txt', out.join('\n'));
});
