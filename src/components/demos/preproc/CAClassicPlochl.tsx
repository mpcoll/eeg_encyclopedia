/**
 * Classic result, simulated: Plöchl, Ossandón & König (2012). Blinks (eyelid) and vertical saccades
 * (corneo-retinal dipole) are independent sources with different scalp patterns, but both appear in
 * the VEOG. Regression fits one factor per channel and EOG channel, so it over-corrects one and
 * under-corrects the other; ICA can give each source its own component.
 */
import { useEffect, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { PATTERNS } from './acSim';
import { Legend } from './acTraces';
import type { PlochlReg as Reg, PlochlRequest, PlochlResult } from './caPlochl';
import { plochlCode } from './code/artifactCorrection';

export default function CAClassicPlochl() {
  const [ready, setReady] = useState(false);
  const [blinkRate, setBlinkRate] = useState(12);
  const [saccadeRate, setSaccadeRate] = useState(6);
  const [reg, setReg] = useState<Reg>('veog');
  const [chName, setChName] = useState<'Fz' | 'Cz'>('Fz');
  const [icaThresh, setIcaThresh] = useState(0.2);
  useEffect(() => setReady(true), []);

  // The simulation and ICA (refitted only when the data change) take seconds on a phone: computed in
  // a Web Worker (caPlochl.ts); the previous result stays (dimmed) while new settings are computed.
  const { result: res, busy } = useWorkerResult<PlochlRequest, PlochlResult>(
    () => new Worker(new URL('./caPlochl.worker.ts', import.meta.url), { type: 'module' }),
    ready ? { blinkRate, saccadeRate, reg, chName, icaThresh } : null,
  );

  const xs = [-80, 200];
  const pct = (v: number) => (Number.isFinite(v) ? `${v > 0 ? '+' : ''}${Math.round(100 * v)}%` : '—');

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Blinks" value={blinkRate} min={0} max={30} step={1} unit=" /min" onChange={setBlinkRate} />
        <Slider label="Vertical saccades" value={saccadeRate} min={1} max={15} step={1} unit=" /min" onChange={setSaccadeRate} />
        <Segmented
          label="Regression on"
          value={reg}
          onChange={setReg}
          options={[
            { value: 'veog', label: 'VEOG' },
            { value: 'both', label: 'VEOG + HEOG' },
          ]}
        />
        <Slider label="ICA: remove components with |r| with VEOG or HEOG above" value={icaThresh} min={0.1} max={0.9} step={0.05} onChange={setIcaThresh} />
        <Segmented
          label="Channel"
          value={chName}
          onChange={setChName}
          options={[
            { value: 'Fz', label: 'Fz' },
            { value: 'Cz', label: 'Cz' },
          ]}
        />
      </div>
      {!res ? (
        <p className="demo-readout">Simulating and fitting ICA…</p>
      ) : (
        <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
          <LinePlot
            x={xs}
            height={260}
            title={`Artifact at ${res.q.chName} against VEOG`}
            xLabel="VEOG (µV)"
            yLabel={`Artifact at ${res.q.chName} (µV)`}
            series={[
              { y: xs.map((x) => PATTERNS.blink[res.c] * x), label: 'True blink factor', color: 'var(--accent)', dashed: true },
              { y: xs.map((x) => PATTERNS.vsac[res.c] * x), label: 'True saccade factor', color: 'var(--c-choose)', dashed: true },
              { y: xs.map((x) => res.coef * x), label: 'Regression factor', color: 'var(--c-pitfall)' },
            ]}
            dots={[
              ...res.blinkDots.map((d) => ({ ...d, color: 'var(--accent)' })),
              ...res.saccDots.map((d) => ({ ...d, color: 'var(--c-choose)' })),
            ]}
          />
          <Legend
            items={[
              { label: `Blink samples (true factor ${fmt(PATTERNS.blink[res.c], 2)})`, color: 'var(--accent)' },
              { label: `Saccade samples (true factor ${fmt(PATTERNS.vsac[res.c], 2)})`, color: 'var(--c-choose)' },
              { label: `Regression factor ${fmt(res.coef, 2)}`, color: 'var(--c-pitfall)' },
            ]}
          />
          <table className="demo-table">
            <thead>
              <tr>
                <th>Share of the artifact left at {res.q.chName}</th>
                <th>Blinks</th>
                <th>Vertical saccades</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Regression ({res.q.reg === 'veog' ? 'VEOG' : 'VEOG + HEOG'})</td>
                <td>{pct(res.reg.blink)}</td>
                <td>{pct(res.reg.sacc)}</td>
              </tr>
              <tr>
                <td>ICA ({res.exclude.length} components removed)</td>
                <td>{pct(res.ica.blink)}</td>
                <td>{pct(res.ica.sacc)}</td>
              </tr>
            </tbody>
          </table>
          <p className="demo-readout">0% = removed exactly; +100% = untouched; negative = over-corrected (the opposite of the artifact subtracted).</p>
        </div>
      )}
      <CodeBlock
        code={plochlCode({ blinkRate, saccadeRate, stimBlinks: 0, muscleRate: 0, leak: 0, withHeog: reg === 'both', icaThresh })}
        note="MNE's EOGRegression and ICA on a NumPy version of the simulation (its random numbers, and so the exact values, differ from the demo's; the script prints the values for Fz). The demo's ICA is a FastICA fitted on every fourth sample."
      />
    </div>
  );
}
