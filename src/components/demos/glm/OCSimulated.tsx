/**
 * Simulated: a sequence of identical responses at short SOAs. Averaging smears the neighbours into
 * every epoch; time-expanded regression recovers the response if the SOAs vary.
 */
import { useMemo, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { SIM_WIN, simulateOverlap, trueResponse } from './overlapData';
import { Legend } from './glmShared';
import { overlapSimCode } from './code/glm';

export default function OCSimulated() {
  const [soaMs, setSoa] = useState(500);
  const [jitterMs, setJitter] = useState(400);
  const [noiseUv, setNoise] = useState(2);
  const [nEvents, setN] = useState(300);
  const [baseline, setBaseline] = useState(true);
  const [seed, setSeed] = useState(3);
  const jitMax = Math.min(600, 2 * soaMs - 100);
  const jit = Math.min(jitterMs, jitMax);
  const s = useMemo(() => simulateOverlap({ soaMs, jitterMs: jit, noiseUv, nEvents, seed }, baseline), [soaMs, jit, noiseUv, nEvents, seed, baseline]);
  const strip = useMemo(() => {
    const n = Math.min(s.y.length, 6 * s.sfreq);
    const t0 = 0.5;
    const i0 = Math.round(t0 * s.sfreq);
    const x = Array.from({ length: n }, (_, i) => (i0 + i) / s.sfreq);
    const yy = Array.from(s.y.slice(i0, i0 + n));
    const clean = new Array(n).fill(0);
    for (const o of s.onsets)
      for (let k = Math.round(SIM_WIN[0] * s.sfreq); k <= Math.round(SIM_WIN[1] * s.sfreq); k++) {
        const j = o + k - i0;
        if (j >= 0 && j < n) clean[j] += trueResponse(k / s.sfreq);
      }
    const ev = s.onsets.filter((o) => o >= i0 && o < i0 + n).map((o) => ({ x: o / s.sfreq }));
    return { x, yy, clean, ev };
  }, [s]);
  const tMs = Array.from(s.times, (t) => Math.round(t * 1000));
  const minSoa = soaMs - jit / 2;
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Mean SOA" value={soaMs} min={250} max={1500} step={50} unit="ms" onChange={setSoa} />
        <Slider label="SOA jitter (range)" value={jit} min={0} max={jitMax} step={25} unit="ms" onChange={setJitter} />
        <Slider label="Noise" value={noiseUv} min={0} max={6} step={0.5} unit="µV" onChange={setNoise} />
        <Slider label="Events" value={nEvents} min={50} max={600} step={25} onChange={setN} />
        <Checkbox label="Baseline −200 to 0 ms" checked={baseline} onChange={setBaseline} />
        <div>
          <div className="demo-sub">Noise</div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            New sample
          </button>
        </div>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Six seconds of the continuous signal (grey) and the sum of the responses without noise (blue); dashed lines mark the events
      </div>
      <LinePlot
        x={strip.x}
        height={150}
        xLabel="Time (s)"
        yLabel="µV"
        vlines={strip.ev}
        series={[
          { y: strip.yy, color: 'var(--text-muted)' },
          { y: strip.clean, color: 'var(--accent)' },
        ]}
      />
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        The response to one event: true, averaged and deconvolved
      </div>
      <LinePlot
        x={tMs}
        height={230}
        xLabel="Time from the event (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        series={[
          { y: Array.from(s.truth), color: 'var(--text-muted)', dashed: true },
          { y: Array.from(s.avg), color: 'var(--c-pitfall)' },
          ...(s.singular ? [] : [{ y: Array.from(s.dec), color: 'var(--accent)' }]),
        ]}
      />
      <Legend
        items={[
          { label: 'true response', color: 'var(--text-muted)', dashed: true },
          { label: 'average', color: 'var(--c-pitfall)' },
          { label: 'deconvolved (time-expanded regression)', color: 'var(--accent)' },
        ]}
      />
      <div className="demo-readout">
        <span>
          RMS error: average <b>{fmt(s.rmsAvg, 2)}</b> µV, deconvolved <b>{s.singular ? 'not identifiable' : `${fmt(s.rmsDec, 2)} µV`}</b>
        </span>
        <span>
          noise variance of the deconvolved response: <b>×{fmt(s.varianceInflation, 2)}</b> that of an average of {nEvents} non-overlapping epochs
        </span>
        <span>
          SOAs {Math.round(minSoa)}–{Math.round(soaMs + jit / 2)} ms; the window is {Math.round((SIM_WIN[1] - SIM_WIN[0]) * 1000)} ms long
        </span>
      </div>
      <p className="demo-note">
        Simulated at 100 Hz: the same response (P1, N1 and a broad positivity, 0–800 ms) after every event, SOAs drawn uniformly from the range shown,
        plus white and slow (AR(1)) noise. The deconvolution models the window −200 to 800 ms around each event with one beta per sample (101
        betas), fitted to the whole recording at once, as mne.stats.linear_regression_raw does. The variance factor is the mean of diag((XᵀX)⁻¹)
        times the number of events: 1 means no cost, compared with averaging the same number of epochs that do not overlap.
      </p>
      <CodeBlock title="MNE-Python equivalent of the current settings" code={overlapSimCode({ soaMs, jitterMs: jit, noiseUv, nEvents, seed, baseline })} />
    </div>
  );
}
