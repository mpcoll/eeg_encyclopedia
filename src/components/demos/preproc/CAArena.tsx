/**
 * Simulated data with ground truth: the same 120 s recording cleaned by trial rejection, EOG
 * regression, ICA and ASR. Because the true brain signal is known, every strategy can be scored on
 * trials kept, ERP error, artifact left and brain signal changed.
 */
import { useEffect, useMemo, useState } from 'react';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { AC_CHANNELS, AC_TMIN, DEFAULT_SIM, simulate, type Sim } from './acSim';
import { Legend } from './acTraces';
import { STRATEGIES, fitIca, metrics, runStrategies, truthN2, type IcaResult, type Metrics, type StrategyOutput } from './caStrategies';
import { arenaCode } from './code/artifactCorrection';

const KS = [3, 5, 10, 20];
type Ch = 'Fp1' | 'Fz' | 'Pz';

interface Out {
  outputs: StrategyOutput[];
  metrics: Metrics[];
  truthErp: Float64Array[];
  exclude: number[];
  asrSeconds: number;
}

export default function CAArena() {
  const [ready, setReady] = useState(false);
  const [leak, setLeak] = useState(0.3);
  const [blinkRate, setBlinkRate] = useState(12);
  const [muscleRate, setMuscleRate] = useState(3);
  const [rejectUv, setRejectUv] = useState(100);
  const [icaThresh, setIcaThresh] = useState(0.2);
  const [kIdx, setKIdx] = useState(1);
  const [seed, setSeed] = useState(1);
  const [ch, setCh] = useState<Ch>('Fp1');
  const [ica, setIca] = useState<{ sim: Sim; fit: IcaResult } | null>(null);
  const [out, setOut] = useState<Out | null>(null);
  const [busy, setBusy] = useState(true);
  useEffect(() => setReady(true), []);

  const sim = useMemo(() => (ready ? simulate({ ...DEFAULT_SIM, seed, leak, blinkRate, muscleRate }) : null), [ready, seed, leak, blinkRate, muscleRate]);

  // ICA is the slow step (about 2 s): refit only when the data change
  useEffect(() => {
    if (!sim) return;
    setBusy(true);
    const id = setTimeout(() => setIca({ sim, fit: fitIca(sim, 0.5, 1) }), 30);
    return () => clearTimeout(id);
  }, [sim]);

  useEffect(() => {
    if (!sim || !ica || ica.sim !== sim) return;
    setBusy(true);
    const id = setTimeout(() => {
      const exclude = ica.fit.rV.map((_, k) => k).filter((k) => ica.fit.rV[k] > icaThresh || ica.fit.rH[k] > icaThresh);
      const r = runStrategies(sim, { ...ica.fit, exclude }, { rejectUv, icaThresh, asrCutoff: KS[kIdx] });
      setOut({ ...r, metrics: r.outputs.map((o) => metrics(sim, o, r.truthErp)), exclude });
      setBusy(false);
    }, 30);
    return () => clearTimeout(id);
  }, [sim, ica, rejectUv, icaThresh, kIdx]);

  const c = AC_CHANNELS.indexOf(ch);
  const times = out && sim ? Array.from(out.truthErp[0], (_, j) => 1000 * (AC_TMIN + j / sim.sfreq)) : [];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Brain signal in the EOG channels" value={leak} min={0} max={1} step={0.05} format={(v) => `${Math.round(100 * v)}%`} onChange={setLeak} />
        <Slider label="Spontaneous blinks" value={blinkRate} min={0} max={30} step={1} unit=" /min" onChange={setBlinkRate} />
        <Slider label="Muscle bursts" value={muscleRate} min={0} max={12} step={1} unit=" /min" onChange={setMuscleRate} />
        <Slider label="Rejection threshold (peak-to-peak)" value={rejectUv} min={50} max={300} step={10} unit=" µV" onChange={setRejectUv} />
        <Slider label="ICA: remove components with |r| with an EOG channel above" value={icaThresh} min={0.1} max={0.9} step={0.05} onChange={setIcaThresh} />
        <Slider label="ASR cutoff k" value={kIdx} min={0} max={KS.length - 1} step={1} format={(i) => String(KS[i])} onChange={setKIdx} />
        <Slider label="Random seed" value={seed} min={1} max={10} step={1} onChange={setSeed} />
      </div>
      {!out || !sim ? (
        <p className="demo-readout">Simulating and cleaning (ICA takes a few seconds)…</p>
      ) : (
        <div style={{ opacity: busy ? 0.55 : 1 }} aria-busy={busy}>
          <div style={{ overflowX: 'auto' }}>
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Trials kept</th>
                  <th>ERP error Fp1 / Fz / Pz (µV)</th>
                  <th>N2 at Fp1 (µV)</th>
                  <th>Artifact left (µV)</th>
                  <th>Brain signal changed (µV)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>True brain signal</td>
                  <td>{sim.events.length}</td>
                  <td>0 / 0 / 0</td>
                  <td>{fmt(truthN2(sim, out.truthErp), 2)}</td>
                  <td>0</td>
                  <td>0</td>
                </tr>
                {STRATEGIES.map((s, i) => {
                  const m = out.metrics[i];
                  return (
                    <tr key={s.id}>
                      <td style={{ color: s.color, fontWeight: 600 }}>{s.label}</td>
                      <td>{m.kept}</td>
                      <td style={{ whiteSpace: 'nowrap' }}>
                        {fmt(m.erpErr.Fp1, 2)} / {fmt(m.erpErr.Fz, 2)} / {fmt(m.erpErr.Pz, 2)}
                      </td>
                      <td>{fmt(m.n2, 2)}</td>
                      <td>{fmt(m.residual, 2)}</td>
                      <td>{fmt(m.distortion, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="demo-readout">
            ICA removed {out.exclude.length} component{out.exclude.length === 1 ? '' : 's'} · ASR calibrated on {out.asrSeconds} automatically chosen
            clean seconds · artifact left and brain signal changed: RMS of cleaned − true signal on samples with and without artifacts (rejection:
            inside kept trials only), mean over the 19 channels
          </p>
          <Segmented
            label="ERP at"
            value={ch}
            onChange={setCh}
            options={[
              { value: 'Fp1', label: 'Fp1' },
              { value: 'Fz', label: 'Fz' },
              { value: 'Pz', label: 'Pz' },
            ]}
          />
          <LinePlot
            x={times}
            height={250}
            title={`ERP at ${ch}`}
            xLabel="Time (ms)"
            yLabel="µV"
            series={[
              ...STRATEGIES.map((s, i) => ({ y: Array.from(out.outputs[i].erp[c]), label: s.label, color: s.color })),
              { y: Array.from(out.truthErp[c]), label: 'True ERP', color: 'var(--text)', dashed: true },
            ]}
          />
          <Legend items={[...STRATEGIES.map((s) => ({ label: s.label, color: s.color })), { label: 'True ERP', color: 'var(--text)', dashed: true }]} />
        </div>
      )}
      <CodeBlock
        code={arenaCode({ seed, leak, blinkRate, muscleRate, rejectUv, icaThresh, asrCutoff: KS[kIdx] })}
        note="The same comparison with MNE (EOGRegression, ICA) and meegkit (ASR) on a NumPy version of the simulation; its random numbers, and so the exact values, differ from the demo's. The demo's ICA is a FastICA fitted on every fourth sample."
      />
    </div>
  );
}
