/**
 * A simulated photodiode recording: detect the light onsets, match them to the triggers, and see what
 * flicker, slow pixels, noise and the threshold do to the measured delays.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { detectOnsets, matchOnsets, meanSd, percentile, simulateDelays, simulatePhotodiode } from '../../../lib/dsp/displayTiming';
import { Histogram, WrapSeg } from './designPlots';
import { photodiodeCode } from './code/triggersTiming';

type Fs = '512' | '1024' | '2048';
type Thr = 'relative' | 'fixed';
type Pwm = '0' | '240' | '1000';
const N_STIM = 40;
const SOA = 500;
const FIRST = 250;
const MAX_LAG = 100;

export default function TTPhotodiode() {
  const [fsS, setFs] = useState<Fs>('1024');
  const [rise, setRise] = useState(2);
  const [pwm, setPwm] = useState<Pwm>('0');
  const [depth, setDepth] = useState(0.8);
  const [noise, setNoise] = useState(0.02);
  const [thrMode, setThrMode] = useState<Thr>('relative');
  const [thr, setThr] = useState(0.5);
  const [refr, setRefr] = useState(0);
  const [trial, setTrial] = useState(0);
  const fs = Number(fsS);

  const sim = useMemo(() => {
    // True delays: trigger sent when drawing (before the flip) on a 60 Hz display with 10 ms of lag
    const delays = simulateDelays(
      { refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 10, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
      N_STIM,
      5,
    );
    const triggers = Array.from({ length: N_STIM }, (_, i) => FIRST + i * SOA);
    const pd = simulatePhotodiode({
      fs,
      triggers,
      delays,
      durationMs: 100,
      riseMs: rise,
      pwmHz: Number(pwm),
      pwmDepth: depth,
      noise,
      lengthMs: FIRST + N_STIM * SOA,
      seed: 9,
    });
    const lo = percentile(pd.x, 5);
    const hi = percentile(pd.x, 95);
    const level = thrMode === 'relative' ? lo + thr * (hi - lo) : thr;
    const refrS = Math.round((refr / 1000) * fs);
    const onsets = detectOnsets(pd.x, level, refrS);
    const trigS = triggers.map((t) => Math.round((t / 1000) * fs));
    const m = matchOnsets(trigS, onsets, Math.round((MAX_LAG / 1000) * fs));
    const measured = m.lags.map((l) => (l === null ? null : (l / fs) * 1000));
    const ok = measured.filter((v): v is number => v !== null);
    const err = measured.map((v, i) => (v === null ? null : v - delays[i])).filter((v): v is number => v !== null);
    return { delays, pd, level, onsets, trigS, measured, ok, err, extra: m.extra, lo, hi };
  }, [fs, rise, pwm, depth, noise, thrMode, thr, refr]);

  // Zoom on one trial
  const zoom = useMemo(() => {
    const t0 = FIRST + trial * SOA - 20;
    const i0 = Math.max(0, Math.round((t0 / 1000) * fs));
    const i1 = Math.min(sim.pd.x.length, Math.round(((t0 + 160) / 1000) * fs));
    const t = Array.from({ length: i1 - i0 }, (_, k) => ((i0 + k) / fs) * 1000 - (FIRST + trial * SOA));
    const y = Array.from(sim.pd.x.slice(i0, i1));
    const det = sim.onsets.filter((o) => o >= i0 && o < i1).map((o) => ({ x: (o / fs) * 1000 - (FIRST + trial * SOA), y: sim.pd.x[o] }));
    return { t, y, det };
  }, [sim, trial, fs]);

  // LinePlot writes each line's label to its right: 'trigger' (at 0) is left out when the light comes too
  // soon after it for both to fit (the 160 ms window spans ~330 drawing units; 'trigger' needs ~52).
  const triggerLabel = sim.delays[trial] * (330 / 160) > 54 ? 'trigger' : undefined;
  const tr = meanSd(sim.delays);
  const ms = sim.ok.length > 1 ? meanSd(sim.ok) : { mean: NaN, sd: NaN };
  const maxErr = sim.err.length ? Math.max(...sim.err.map(Math.abs)) : NaN;
  const missed = sim.measured.filter((v) => v === null).length;
  const controls = (
    <div className="demo-controls">
      <WrapSeg<Fs> label="Sampling rate (Hz)" options={(['512', '1024', '2048'] as Fs[]).map((v) => ({ value: v, label: v }))} value={fsS} onChange={setFs} />
      <Slider label="Pixel response time constant (ms)" value={rise} min={0} max={10} step={0.5} onChange={setRise} />
      <WrapSeg<Pwm>
        label="Backlight"
        options={[
          { value: '0', label: 'Steady' },
          { value: '240', label: 'PWM 240 Hz' },
          { value: '1000', label: 'PWM 1 kHz' },
        ]}
        value={pwm}
        onChange={setPwm}
      />
      {pwm !== '0' && <Slider label="PWM depth" value={depth} min={0.1} max={1} step={0.05} onChange={setDepth} />}
      <Slider label="Noise (fraction of white)" value={noise} min={0} max={0.2} step={0.01} onChange={setNoise} />
      <WrapSeg<Thr>
        label="Threshold"
        options={[
          { value: 'relative', label: 'Fraction of the step' },
          { value: 'fixed', label: 'Fixed level' },
        ]}
        value={thrMode}
        onChange={setThrMode}
      />
      <Slider label={thrMode === 'relative' ? 'Threshold (fraction from dark to white)' : 'Threshold (fraction of white)'} value={thr} min={0.05} max={0.95} step={0.05} onChange={setThr} />
      <Slider label="Refractory period (ms)" value={refr} min={0} max={200} step={10} onChange={setRefr} />
      <Slider label="Trial shown" value={trial} min={0} max={N_STIM - 1} step={1} format={(v) => `${v + 1}`} onChange={setTrial} />
    </div>
  );
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Trial {trial + 1}: photodiode around the trigger</div>
          <LinePlot
            x={zoom.t}
            width={400}
            height={210}
            xLabel="Time from the trigger (ms)"
            yLabel="light (white = 1)"
            yDomain={[-0.1, 1.15]}
            vlines={[{ x: 0, label: triggerLabel }, { x: sim.delays[trial], label: 'light', color: 'var(--c-decide)' }]}
            dots={zoom.det.map((d) => ({ ...d, color: 'var(--c-pitfall)' }))}
            series={[
              { y: zoom.y, color: 'var(--accent)' },
              { y: zoom.t.map(() => sim.level), color: 'var(--text-muted)', dashed: true },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>photodiode</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>threshold (dashed)</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>detected onsets (dots)</span>
            {!triggerLabel && <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>trigger (dotted line at 0)</span>}
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Measured trigger-to-light delays, {N_STIM} trials</div>
          <Histogram values={sim.ok} binWidth={1} xDomain={[0, MAX_LAG / 2]} xLabel="Delay (ms)" ariaLabel="Histogram of measured delays" />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          {sim.onsets.length} onsets detected for {N_STIM} triggers: <b>{N_STIM - missed}</b> matched, <b>{missed}</b> missed, <b>{sim.extra}</b> extra
        </span>
        <span>
          measured delay <b>{fmt(ms.mean, 3)}</b> ± <b>{fmt(ms.sd, 2)}</b> ms; true <b>{fmt(tr.mean, 3)}</b> ± <b>{fmt(tr.sd, 2)}</b> ms
        </span>
        <span>
          largest error of a matched onset <b>{fmt(maxErr, 2)}</b> ms
        </span>
      </div>
      <p className="demo-note">
        Simulated: a white patch under the photodiode for 100 ms at each of {N_STIM} stimuli, {SOA} ms apart, on a 60 Hz display with 10 ms of lag; the
        trigger is sent when drawing, so the true delay varies over one frame. The pixels approach their new level exponentially; a pulse-width-modulated
        (PWM) backlight switches off for half of each cycle by the depth set above. The threshold is either a fraction of the way from the dark level
        (5th percentile of the trace) to the white level (95th percentile) or a fixed level; an onset is a rising crossing at least one refractory
        period after the previous one, matched to the first trigger it follows by at most {MAX_LAG} ms.
      </p>
      <CodeBlock
        title="Photodiode onsets in your own recording (MNE-Python)"
        note="Written for MNE-Python 1.13; adapt the file and channel names."
        code={photodiodeCode({ relative: thrMode === 'relative', threshold: thr, refractoryMs: refr, maxLagMs: MAX_LAG })}
      />
    </div>
  );
}
