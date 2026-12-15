/**
 * Compare page arena, simulated: one source (as on the referencing page) plus 400 independent background
 * sources and sensor noise. For every scheme: the amplitude at the usual measurement site, its size
 * relative to the background there, the error of the map against the truth, the map's shape, and the
 * correlation the scheme leaves between distant channels when nothing is connected.
 */
import { useEffect, useMemo, useState } from 'react';
import { HEAD_RADIUS } from '../../../lib/dsp/sphereEEG';
import { applyVec } from '../../../lib/dsp/reference';
import { Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { arenaCode } from './code/referencing';
import { CN_SENSOR2, CN_SIGMA2, FAR_CM } from './rfConstants';
import {
  backgroundLeadField,
  capElectrodes,
  pearsonIdx,
  potentials,
  relError,
  scalpOf,
  scenarioDipoles,
  schemeMatrix,
  transformedCov,
  unitOf,
  SCENARIO_LABEL,
  SCENARIO_TARGET,
  SCHEME_LABEL,
  SET_LABEL,
  type ChannelSet,
  type Scenario,
  type Scheme,
} from './rfSim';

const SCHEMES: Scheme[] = ['infinity', 'cz', 'mastoids', 'nose', 'average', 'rest', 'csd'];

export interface ArenaRow {
  s: Scheme;
  amp: number;
  snr: number;
  err: number;
  shape: number;
  far: number;
}

export function arenaRows(scenario: Scenario, set: ChannelSet): ArenaRow[] {
  const names = capElectrodes(set);
  const scalp = scalpOf(set);
  const idx = scalp.map((n) => names.indexOf(n));
  const truth = potentials(scenarioDipoles(scenario), names);
  const t = names.indexOf(SCENARIO_TARGET[scenario]);
  const L = backgroundLeadField(names);
  const u = names.map(unitOf);
  return SCHEMES.map((s) => {
    const M = schemeMatrix(s, names, scalp);
    const y = applyVec(M, truth);
    const C = transformedCov(M, L, CN_SIGMA2, CN_SENSOR2);
    const ok = (i: number) => C[i][i] > 1e-9;
    let far = 0;
    let nFar = 0;
    for (const i of idx)
      for (const j of idx) {
        if (j <= i || !ok(i) || !ok(j)) continue;
        const d = 100 * HEAD_RADIUS * Math.hypot(u[i][0] - u[j][0], u[i][1] - u[j][1], u[i][2] - u[j][2]);
        if (d < FAR_CM) continue;
        far += Math.abs(C[i][j] / Math.sqrt(C[i][i] * C[j][j]));
        nFar++;
      }
    return {
      s,
      amp: s === 'csd' ? y[t] * 1e-4 : y[t],
      snr: ok(t) ? Math.abs(y[t]) / Math.sqrt(C[t][t]) : NaN,
      err: s === 'csd' ? NaN : relError(y, truth, idx),
      shape: pearsonIdx(y, truth, idx),
      far: far / nFar,
    };
  });
}

export default function RFArena() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [scenario, setScenario] = useState<Scenario>('posterior');
  const [set, setSet] = useState<ChannelSet>('64');
  const rows = useMemo(() => (ready ? arenaRows(scenario, set) : null), [ready, scenario, set]);
  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Source"
        options={(Object.keys(SCENARIO_LABEL) as Scenario[]).map((s) => ({ value: s, label: SCENARIO_LABEL[s] }))}
        value={scenario}
        onChange={setScenario}
      />
      <Segmented label="Cap" options={(['19', '32', '64'] as ChannelSet[]).map((s) => ({ value: s, label: SET_LABEL[s] }))} value={set} onChange={setSet} />
    </div>
  );
  const code = <CodeBlock code={arenaCode({ scenario, set })} title="MNE-Python: the same simulation" />;
  if (!rows)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  const target = SCENARIO_TARGET[scenario];
  const inf = rows[0];
  const best = (key: 'snr' | 'far' | 'err') => {
    const vals = rows.filter((r) => r.s !== 'infinity' && Number.isFinite(r[key]));
    return vals.reduce((a, b) => (key === 'snr' ? (b.snr > a.snr ? b : a) : b[key] < a[key] ? b : a)).s;
  };
  const bSnr = best('snr');
  const bErr = best('err');
  const bFar = best('far');
  const sgn = (x: number, d = 2) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
  const strong = (on: boolean, text: string) => (on ? <b>{text}</b> : text);
  return (
    <div>
      {controls}
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Scheme</th>
              <th>At {target}</th>
              <th>Signal / background at {target}</th>
              <th>Map error</th>
              <th>Map shape r</th>
              <th>
                Distant pairs, mean |r|
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.s}>
                <td>{r.s === 'infinity' ? 'Infinity (truth)' : SCHEME_LABEL[r.s]}</td>
                <td>{r.s === 'csd' ? `${sgn(r.amp, 3)} µV/cm²` : `${sgn(r.amp)} µV`}</td>
                <td>{Number.isFinite(r.snr) ? strong(r.s === bSnr, r.snr.toFixed(2)) : 'n/a (reference site)'}</td>
                <td>{r.s === 'csd' ? 'n/a' : strong(r.s === bErr, `${Math.round(100 * r.err)}%`)}</td>
                <td>{r.shape.toFixed(3)}</td>
                <td>{strong(r.s === bFar, r.far.toFixed(2))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          truth at {target}: <b>{sgn(inf.amp)} µV</b>, signal/background <b>{inf.snr.toFixed(2)}</b>
        </span>
        <span>
          bold: best re-referenced value in the column (signal/background {SCHEME_LABEL[bSnr]}, map error {SCHEME_LABEL[bErr]}, distant |r| {SCHEME_LABEL[bFar]})
        </span>
      </div>
      <p className="demo-note">
        Simulated data, four-shell sphere. Signal / background: the source’s amplitude at {target} divided by the standard deviation of the background there (one
        trial; averaging N trials multiplies every row by √N alike). Map error: size of the difference from the truth over the {scalpOf(set).length} cap electrodes, as a
        percentage of the truth. Map shape r: correlation of the map with the truth across electrodes (1 means the same shape up to a constant). Distant pairs: mean
        absolute correlation of the background between electrodes at least {FAR_CM} cm apart, with no connected sources (400 independent background sources 1.5 cm
        below the scalp, plus sensor noise).
      </p>
      {code}
    </div>
  );
}
