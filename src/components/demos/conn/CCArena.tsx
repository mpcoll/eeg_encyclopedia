/**
 * compare-connectivity: every measure on the same simulated pair of sensors, in seven scenarios.
 * Cells: mean value over 20 simulated recordings, shaded by how often the measure exceeds the 95th
 * percentile of the no-coupling scenario (the null) at the same number of epochs.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { MEASURES, SCENARIOS, allMeasures, p95, simulateRecording, type MeasureId, type ScenarioId } from './ccSim';
import { arenaCode } from './code/compareConnectivity';

export const CC_REPS = 20;
type NE = '10' | '30' | '100';

export default function CCArena() {
  const [nE, setNE] = useState<NE>('30');
  const [mix, setMix] = useState(0.5);
  const [coupling, setCoupling] = useState(0.3);
  const [lagMs, setLagMs] = useState(25);
  const [vals, setVals] = useState<Partial<Record<ScenarioId, Record<MeasureId, number[]>>>>({});
  const job = useRef(0);

  useEffect(() => {
    const id = ++job.current;
    setVals({});
    const u = { mix, coupling, lagMs };
    let si = 0;
    const acc: Partial<Record<ScenarioId, Record<MeasureId, number[]>>> = {};
    const step = () => {
      if (job.current !== id || si >= SCENARIOS.length) return;
      const sc = SCENARIOS[si];
      const out = {} as Record<MeasureId, number[]>;
      for (const m of MEASURES) out[m.id] = [];
      for (let k = 0; k < CC_REPS; k++) {
        const r = allMeasures(simulateRecording(sc.params(u), Number(nE), 1000 * (k + 1)));
        for (const m of MEASURES) out[m.id].push(r[m.id]);
      }
      acc[sc.id] = out;
      setVals({ ...acc });
      si++;
      setTimeout(step, 0);
    };
    const t = setTimeout(step, 30);
    return () => clearTimeout(t);
  }, [nE, mix, coupling, lagMs]);

  const thr = useMemo(() => {
    const none = vals.none;
    if (!none) return null;
    const t = {} as Record<MeasureId, number>;
    for (const m of MEASURES) t[m.id] = p95(none[m.id]);
    return t;
  }, [vals]);

  const done = Object.keys(vals).length;
  return (
    <div>
      <div className="demo-controls">
        <Segmented<NE>
          label="Epochs (2 s each)"
          value={nE}
          options={[{ value: '10', label: '10' }, { value: '30', label: '30' }, { value: '100', label: '100' }]}
          onChange={setNE}
        />
        <Slider label="Volume conduction (mixing)" value={mix} min={0} max={0.9} step={0.05} format={(v) => v.toFixed(2)} onChange={setMix} />
        <Slider label="Coupling strength" value={coupling} min={0.1} max={0.9} step={0.05} format={(v) => v.toFixed(2)} onChange={setCoupling} />
        <Slider label="Lag of Y behind X" value={lagMs} min={0} max={50} step={5} format={(v) => `${v} ms`} onChange={setLagMs} />
      </div>
      <div style={{ overflowX: 'auto', marginTop: '0.6rem' }} tabIndex={0} role="region" aria-label="Connectivity measures for the current settings">
        <table className="demo-table cc-table" style={{ borderCollapse: 'collapse', fontVariantNumeric: 'tabular-nums' }}>
          <thead>
            <tr>
              <th style={{ textAlign: 'left' }}>Scenario</th>
              <th style={{ textAlign: 'left' }}>True interaction</th>
              {MEASURES.map((m) => (
                <th key={m.id} title={m.long} style={{ whiteSpace: 'nowrap' }}>
                  {m.short}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {SCENARIOS.map((sc) => {
              const v = vals[sc.id];
              return (
                <tr key={sc.id}>
                  <td style={{ textAlign: 'left', minWidth: '11rem' }}>{sc.label}</td>
                  <td style={{ textAlign: 'left', whiteSpace: 'nowrap' }}>{sc.truth}</td>
                  {MEASURES.map((m) => {
                    if (!v || !thr) return <td key={m.id} style={{ color: 'var(--text-muted)' }}>…</td>;
                    const xs = v[m.id];
                    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
                    const det = xs.filter((x) => x > thr[m.id]).length / xs.length;
                    const pct = Math.round(det * 55);
                    return (
                      <td
                        key={m.id}
                        title={`${m.long}: mean ${fmt(mean, 3)}; above the null's 95th percentile in ${Math.round(det * 100)}% of ${CC_REPS} recordings`}
                        style={{ background: `color-mix(in srgb, var(--accent) ${pct}%, transparent)`, fontWeight: det >= 0.8 ? 700 : 400, textAlign: 'right', border: '1px solid var(--border)' }}
                      >
                        {mean.toFixed(m.id.startsWith('gc') ? 3 : 2)}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="demo-readout" aria-live="polite">
        {done < SCENARIOS.length ? `Simulating… ${done} of ${SCENARIOS.length} scenarios` : `${SCENARIOS.length} scenarios × ${CC_REPS} recordings of ${nE} epochs`}
        {thr && (
          <>
            {' '}
            · null 95th percentiles: coherence <b>{thr.coh.toFixed(2)}</b>, wPLI <b>{thr.wpli.toFixed(2)}</b>, debiased wPLI² <b>{thr.wpli2_debiased.toFixed(3)}</b>, Granger x→y <b>{thr.gcXY.toFixed(4)}</b>
          </>
        )}
      </div>
      <p className="demo-note">
        Cells show the mean over {CC_REPS} simulated recordings; shading and bold mark how often the measure exceeds the 95th percentile of the first row (no
        coupling, no mixing) at the same number of epochs: white = never, dark = always (bold: 80% or more). The first row therefore fires 5% of the time by
        construction. Spectral measures: multitaper, 3 tapers, averaged over 8–12 Hz; envelopes: 8–12 Hz FIR band-pass and Hilbert transform over the whole
        recording; Granger causality: VAR(10) model (100 ms), time domain. Hover over a column title for the measure’s full name.
      </p>
      <CodeBlock title="NumPy, MNE-Python and mne-connectivity" code={arenaCode({ nEpochs: Number(nE), mix, coupling, lagMs })} />
    </div>
  );
}
