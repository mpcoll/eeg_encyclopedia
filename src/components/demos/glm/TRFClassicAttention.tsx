/**
 * Simulated data, classic result: decoding which of two talkers a listener attends from single
 * trials (after O'Sullivan et al., 2015). A decoder trained on the attended envelope reconstructs
 * an envelope that correlates more with the attended talker; accuracy grows with window length.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { fitFromCovs, pearson, predict, trfCovs, type TrfTrial } from '../../../lib/dsp/trf';
import { simulateMulti } from '../../../lib/dsp/trfSim';
import { useDebounced } from './trfShared';
import { attentionCode } from './code/temporalResponseFunctions';

const FS = 32;
const MINUTES = 12;
const LAMBDA = 1;
const SEGS = [1, 2, 5, 10, 20, 30, 60];

export default function TRFClassicAttention() {
  const [snr, setSnr] = useState(-30);
  const [gain, setGain] = useState(0.5);
  const dSnr = useDebounced(snr);
  const dGain = useDebounced(gain);

  const res = useMemo(() => {
    const sim = simulateMulti({ nTrials: MINUTES, trialSec: 60, fs: FS, snrDb: dSnr, interfDb: 20, seed: 3, ignoredGain: dGain });
    const att: TrfTrial[] = sim.trials.map((t) => ({ stimulus: [t.stimulus[0]], response: t.response }));
    const c = trfCovs(att, 0, 0.25, FS, -1);
    const hits = SEGS.map(() => 0);
    const counts = SEGS.map(() => 0);
    let rAtt = 0;
    let rIgn = 0;
    for (let i = 0; i < MINUTES; i++) {
      const W = fitFromCovs(
        c,
        att.map((_, j) => j).filter((j) => j !== i),
        LAMBDA,
      );
      const rec = predict(att[i].response, c.lags, W, 1, FS)[0];
      rAtt += pearson(rec, sim.trials[i].stimulus[0]) / MINUTES;
      rIgn += pearson(rec, sim.trials[i].stimulus[1]) / MINUTES;
      SEGS.forEach((L, k) => {
        const n = L * FS;
        for (let s = 0; s + n <= rec.length; s += n) {
          const a = pearson(rec.subarray(s, s + n), sim.trials[i].stimulus[0].subarray(s, s + n));
          const b = pearson(rec.subarray(s, s + n), sim.trials[i].stimulus[1].subarray(s, s + n));
          if (a > b) hits[k]++;
          counts[k]++;
        }
      });
    }
    return { acc: hits.map((h, k) => h / counts[k]), counts, rAtt, rIgn };
  }, [dSnr, dGain]);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio per channel" value={snr} min={-40} max={-10} step={1} unit="dB" onChange={setSnr} />
        <Slider label="Tracking of the ignored talker" value={gain} min={0} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={setGain} />
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Attended talker identified correctly, by decision window
      </div>
      <LinePlot
        x={SEGS}
        xLog
        series={[
          { y: res.acc.map((a) => a * 100), color: 'var(--accent)' },
          { y: SEGS.map(() => 50), color: 'var(--text-muted)', dashed: true },
        ]}
        dots={res.acc.map((a, k) => ({ x: SEGS[k], y: a * 100, color: 'var(--accent)' }))}
        yDomain={[40, 100]}
        xLabel="Decision window (s, log scale)"
        yLabel="% correct"
        height={230}
      />
      <div className="demo-readout">
        <span>
          whole minutes: reconstruction r with the attended envelope <b>{fmt(res.rAtt, 3)}</b>, with the ignored one <b>{fmt(res.rIgn, 3)}</b>
        </span>
        <span>
          {SEGS.map((L, k) => `${L} s: ${Math.round(res.acc[k] * 100)}% (${res.counts[k]})`).join(' · ')}
        </span>
      </div>
      <p className="demo-note">
        Simulated, not recorded: two talkers’ envelopes drive the same frontocentral source, the ignored one scaled by the tracking slider (cortical
        tracking of ignored speech is weaker, not absent), with eye-movement-like interference and pink noise as in the decoder demo. {MINUTES} one-minute
        trials at {FS} Hz; for each minute a decoder (EEG 0–250 ms after the envelope, λ = {LAMBDA}) trained on the attended envelope of the other
        minutes reconstructs an envelope, and each window is labelled by the talker whose envelope correlates more with it. Chance is 50%; counts of
        windows in brackets, so the long windows are few.
      </p>
      <CodeBlock title="mTRFpy equivalent (same simulation)" code={attentionCode({ snrDb: dSnr, ignoredGain: dGain, lambda: LAMBDA, seed: 3, minutes: MINUTES, segs: SEGS })} />
    </div>
  );
}
