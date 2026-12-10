/**
 * Spurious Granger causality between two sensors: measurement noise, mixing (volume conduction),
 * a hidden common driver and band-pass filtering, with the time-reversal test.
 */
import { useMemo, useState } from 'react';
import { Checkbox, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import DCGraph from './DCGraph';
import { DC_MAXP, DC_MAXP_FILTERED, analyzePair, bandpass, simulatePitfall, type DCScenario } from './dcSim';
import { dcPitfallCode } from './code/directedConnectivity';

const SCENARIOS: { value: DCScenario; label: string }[] = [
  { value: 'true', label: 'X drives Y' },
  { value: 'none', label: 'No coupling' },
  { value: 'single', label: 'One source, two sensors' },
  { value: 'common', label: 'Hidden common driver' },
];
const DURATION = 20;

export default function DCPitfalls() {
  const [scenario, setScenario] = useState<DCScenario>('true');
  const [mix, setMix] = useState(0);
  const [noiseA, setNoiseA] = useState(0.5);
  const [noiseB, setNoiseB] = useState(0.5);
  const [filtered, setFiltered] = useState(false);
  const [withZ, setWithZ] = useState(false);
  const [seed, setSeed] = useState(1);
  const useZ = withZ && scenario === 'common';
  const maxP = filtered ? DC_MAXP_FILTERED : DC_MAXP;

  const sim = useMemo(() => simulatePitfall({ scenario, mix, noiseA, noiseB, duration: DURATION, seed }), [scenario, mix, noiseA, noiseB, seed]);
  const res = useMemo(() => {
    let sig = [sim.a, sim.b, ...(useZ ? [sim.z] : [])];
    if (filtered) sig = sig.map((x) => bandpass(x, 8, 12));
    return analyzePair(sig, maxP);
  }, [sim, filtered, useZ, maxP]);
  const net = res.ab - res.ba;
  const netRev = res.abRev - res.baRev;
  const consistent = Math.sign(net) !== Math.sign(netRev);
  const sigAny = res.ab > res.chance || res.ba > res.chance;
  const dir = net > 0 ? 'A → B' : 'B → A';
  const truth: [number, number][] = scenario === 'true' ? [[1, 0]] : [];

  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">Granger causality between the two sensors{useZ ? ', given Z' : ''}</div>
          <DCGraph names={['A', 'B']} values={[0, res.ba, res.ab, 0]} chance={res.chance} title="Granger causality between sensors A and B" max={0.4} truth={truth} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>above chance (95%)</span>
            <span>grey halo: true direction</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Time-reversal test</div>
          <table className="demo-table">
            <thead>
              <tr>
                <th></th>
                <th>A → B</th>
                <th>B → A</th>
                <th>net</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>original</td>
                <td>{fmt(res.ab, 3)}</td>
                <td>{fmt(res.ba, 3)}</td>
                <td><b>{net >= 0 ? '+' : ''}{fmt(net, 3)}</b></td>
              </tr>
              <tr>
                <td>time-reversed</td>
                <td>{fmt(res.abRev, 3)}</td>
                <td>{fmt(res.baRev, 3)}</td>
                <td><b>{netRev >= 0 ? '+' : ''}{fmt(netRev, 3)}</b></td>
              </tr>
            </tbody>
          </table>
          <p className="demo-readout" style={{ marginTop: '0.6rem' }}>
            {!sigAny
              ? 'Neither direction is above chance.'
              : consistent
                ? `The net direction (${dir}) flips when time is reversed: consistent with a real time-lagged influence.`
                : `The net direction (${dir}) survives time reversal: it can come from noise, mixing or filtering, not from a lagged influence.`}
          </p>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented label="Sources" options={SCENARIOS} value={scenario} onChange={setScenario} />
        <Slider label="Mixing (volume conduction)" value={mix} min={0} max={0.6} step={0.05} format={(v) => v.toFixed(2)} onChange={setMix} />
        <Slider label="Noise at sensor A" value={noiseA} min={0.1} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setNoiseA} />
        <Slider label="Noise at sensor B" value={noiseB} min={0.1} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setNoiseB} />
        <Checkbox label="Band-pass both sensors at 8–12 Hz first" checked={filtered} onChange={setFiltered} />
        {scenario === 'common' && <Checkbox label="Driver Z recorded too (condition on it)" checked={withZ} onChange={setWithZ} />}
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New simulation</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>model order (BIC, up to {maxP}) <b>{res.p}</b></span>
        <span>chance level (95%) <b>{fmt(res.chance, 3)}</b></span>
      </div>
      <CodeBlock
        code={dcPitfallCode({ scenario, mix, noiseA, noiseB, duration: DURATION, seed, filtered, withZ: useZ, maxP })}
        title="Python: the same simulation (the browser’s random numbers), GC by least squares, order by statsmodels"
      />
    </div>
  );
}
