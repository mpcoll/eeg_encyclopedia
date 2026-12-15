/**
 * Classic result, simulated: Gratton, Coles & Donchin (1983). Propagation factors estimated from the
 * trials of an experiment (A) from the raw trials, (B) after subtracting the average ERP from every
 * trial, and (C) as B with separate factors for blinks and for eye movements. The simulation knows
 * the true factors (blinks fall off faster from the eyes than vertical saccades) and the true ERP.
 */
import { useEffect, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import CodeBlock from '../CodeBlock';
import { LinePlot, Slider, fmt } from '../ui';
import { AC_CHANNELS, AC_TMIN, PATTERNS, rms } from './acSim';
import type { GrattonDemo, GrattonDemoRequest } from './acGratton';
import { Legend } from './acTraces';
import { grattonCode } from './code/artifactCorrection';

const LABELS = {
  raw: 'A. One factor, raw trials',
  erpRemoved: 'B. One factor, ERP removed',
  separate: 'C. Blink and saccade factors, ERP removed',
} as const;
const COLORS = { raw: 'var(--c-pitfall)', erpRemoved: 'var(--c-choose)', separate: 'var(--accent)' } as const;

export default function ACClassicGratton() {
  const [ready, setReady] = useState(false);
  const [leak, setLeak] = useState(0.5);
  const [blinkRate, setBlinkRate] = useState(2);
  const [stimBlinks, setStimBlinks] = useState(0.1);
  const [saccadeRate, setSaccadeRate] = useState(6);
  useEffect(() => setReady(true), []);

  // The 120 s simulation and the three fits take seconds on a phone: computed in a Web Worker; the
  // previous result stays (dimmed) while new settings are computed.
  const { result: res, busy } = useWorkerResult<GrattonDemoRequest, GrattonDemo>(
    () => new Worker(new URL('./acGratton.worker.ts', import.meta.url), { type: 'module' }),
    ready ? { leak, blinkRate, stimBlinks, saccadeRate } : null,
  );

  const iFz = AC_CHANNELS.indexOf('Fz');
  const iPz = AC_CHANNELS.indexOf('Pz');
  const times = res ? Array.from(res.truthErp[0], (_, j) => 1000 * (AC_TMIN + j / res.sfreq)) : [];
  const rawErr = res ? rms(res.raw[iFz].map((v, j) => v - res.truthErp[iFz][j])) : 0;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Brain signal in VEOG" value={leak} min={0} max={1} step={0.05} format={(v) => `${Math.round(100 * v)}% of Fp1/Fp2`} onChange={setLeak} />
        <Slider label="Spontaneous blinks" value={blinkRate} min={0} max={20} step={1} unit=" /min" onChange={setBlinkRate} />
        <Slider label="Blinks after a stimulus" value={stimBlinks} min={0} max={0.8} step={0.05} format={(v) => `${Math.round(100 * v)}% of trials`} onChange={setStimBlinks} />
        <Slider label="Vertical saccades" value={saccadeRate} min={0} max={15} step={1} unit=" /min" onChange={setSaccadeRate} />
      </div>
      {!res ? (
        <p className="demo-readout">Simulating…</p>
      ) : (
        <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Fz factor (blink / saccade)</th>
                  <th>Pz factor (blink / saccade)</th>
                  <th>ERP error at Fz</th>
                  <th>at Pz</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>True (simulation)</td>
                  <td>
                    {fmt(PATTERNS.blink[iFz], 2)} / {fmt(PATTERNS.vsac[iFz], 2)}
                  </td>
                  <td>
                    {fmt(PATTERNS.blink[iPz], 2)} / {fmt(PATTERNS.vsac[iPz], 2)}
                  </td>
                  <td>—</td>
                  <td>—</td>
                </tr>
                <tr>
                  <td>Uncorrected</td>
                  <td>—</td>
                  <td>—</td>
                  <td>{fmt(rawErr, 2)} µV</td>
                  <td>{fmt(rms(res.raw[iPz].map((v, j) => v - res.truthErp[iPz][j])), 2)} µV</td>
                </tr>
                {res.fits.map((f) => (
                  <tr key={f.method}>
                    <td>{LABELS[f.method]}</td>
                    <td>{f.method === 'separate' ? `${fmt(f.bBlink[iFz], 2)} / ${fmt(f.bSacc[iFz], 2)}` : fmt(f.bBlink[iFz], 2)}</td>
                    <td>{f.method === 'separate' ? `${fmt(f.bBlink[iPz], 2)} / ${fmt(f.bSacc[iPz], 2)}` : fmt(f.bBlink[iPz], 2)}</td>
                    <td>{fmt(f.erpErr.Fz, 2)} µV</td>
                    <td>{fmt(f.erpErr.Pz, 2)} µV</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-readout">
            {res.nEvents} trials · {fmt((100 * res.nBlinkSamples) / (res.nEvents * res.truthErp[0].length), 2)}% of trial samples
            classed as blink (VEOG above 80 µV, ±250 ms) · ERP error = RMS difference from the true ERP, −200 to 800 ms
          </p>
          <LinePlot
            x={times}
            height={240}
            title="ERP at Fz after correction"
            xLabel="Time (ms)"
            yLabel="µV"
            series={[
              { y: Array.from(res.raw[iFz]), label: 'Uncorrected', color: 'var(--text-muted)' },
              ...res.fits.map((f) => ({ y: Array.from(f.erp[iFz]), label: LABELS[f.method], color: COLORS[f.method] })),
              { y: Array.from(res.truthErp[iFz]), label: 'True ERP', color: 'var(--text)', dashed: true },
            ]}
          />
          <Legend
            items={[
              { label: 'Uncorrected', color: 'var(--text-muted)' },
              ...res.fits.map((f) => ({ label: LABELS[f.method], color: COLORS[f.method] })),
              { label: 'True ERP', color: 'var(--text)', dashed: true },
            ]}
          />
        </div>
      )}
      <CodeBlock
        code={grattonCode({ leak, blinkRate, stimBlinks, saccadeRate, muscleRate: 0 })}
        note="A NumPy version of the simulation (its random numbers, and so the exact values, differ from the demo's). B uses Epochs.subtract_evoked(); C is written out, since EOGRegression fits one factor per EOG channel."
      />
    </div>
  );
}
