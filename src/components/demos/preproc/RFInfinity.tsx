/**
 * Simulated: dipoles in a four-shell sphere give the potential relative to infinity (the truth). The same
 * data are then shown under each reference. A reference site that sits in the field of the source shifts
 * the whole map; the average reference and REST bring it back, by how much depending on the cap.
 */
import { useEffect, useMemo, useState } from 'react';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { applyVec } from '../../../lib/dsp/reference';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { infinityCode } from './code/referencing';
import {
  capElectrodes,
  potentials,
  relError,
  scalpOf,
  scenarioDipoles,
  schemeMatrix,
  unitOf,
  SCENARIO_LABEL,
  SCENARIO_TARGET,
  SCHEME_LABEL,
  SET_LABEL,
  type ChannelSet,
  type Scenario,
  type Scheme,
} from './rfSim';

const GRID = gridPoints();
const SCHEMES: Scheme[] = ['cz', 'mastoids', 'nose', 'average', 'rest', 'csd'];
const REF_SITES: Partial<Record<Scheme, string[]>> = { cz: ['Cz'], mastoids: ['TP9', 'TP10'], nose: ['Nose'] };

function maskedSpline(names: string[]) {
  const u = names.map(unitOf);
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2])));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (8 * Math.PI) / 180));
  return splineMatrix(u, GRID.map((g) => (g && g[2] >= lim ? g : null)));
}
const splineCache = new Map<string, (Float64Array | null)[]>();
function splineFor(names: string[]) {
  const key = names.join(',');
  let W = splineCache.get(key);
  if (!W) splineCache.set(key, (W = maskedSpline(names)));
  return W;
}

export default function RFInfinity() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [scenario, setScenario] = useState<Scenario>('temporal');
  const [set, setSet] = useState<ChannelSet>('64');
  const [scheme, setScheme] = useState<Scheme>('mastoids');
  const [restModel, setRestModel] = useState<'right' | 'wrong'>('right');

  const sim = useMemo(() => {
    if (!ready) return null;
    const names = capElectrodes(set);
    const scalp = scalpOf(set);
    const idx = scalp.map((n) => names.indexOf(n));
    const truth = potentials(scenarioDipoles(scenario), names);
    const t = names.indexOf(SCENARIO_TARGET[scenario]);
    const rows = SCHEMES.map((s) => {
      const y = applyVec(schemeMatrix(s, names, scalp, restModel), truth);
      return { s, y, at: s === 'csd' ? y[t] * 1e-4 : y[t], err: s === 'csd' ? NaN : relError(y, truth, idx) };
    });
    return { names, scalp, truth, t, rows };
  }, [ready, scenario, set, restModel]);

  const maps = useMemo(() => {
    if (!sim) return null;
    const row = sim.rows.find((r) => r.s === scheme)!;
    // CSD is defined on the scalp channels only; the voltage maps also use the mastoid and nose sites
    const used = scheme === 'csd' ? sim.scalp : sim.names;
    const ui = used.map((n) => sim.names.indexOf(n));
    const truthMap = interpolate(splineFor(sim.names), sim.truth);
    const vals = ui.map((i) => (scheme === 'csd' ? row.y[i] * 1e-4 : row.y[i]));
    const schemeMap = interpolate(splineFor(used), vals);
    let vT = 0;
    for (const x of sim.truth) vT = Math.max(vT, Math.abs(x));
    let vS = 0;
    for (const x of vals) vS = Math.max(vS, Math.abs(x));
    return { truthMap, schemeMap, vmaxTruth: scheme === 'csd' ? vT : Math.max(vT, vS), vmaxScheme: scheme === 'csd' ? vS : Math.max(vT, vS), used };
  }, [sim, scheme]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented
          label="Source"
          options={(Object.keys(SCENARIO_LABEL) as Scenario[]).map((s) => ({ value: s, label: SCENARIO_LABEL[s] }))}
          value={scenario}
          onChange={setScenario}
        />
      </div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Reference</div>
          <div className="demo-seg" role="group" aria-label="Reference" style={{ fontSize: '0.8rem' }}>
            {SCHEMES.map((s) => (
              <button key={s} type="button" aria-pressed={s === scheme} onClick={() => setScheme(s)} style={{ padding: '0.3rem 0.5rem' }}>
                {SCHEME_LABEL[s]}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented label="Cap" options={(['19', '32', '64'] as ChannelSet[]).map((s) => ({ value: s, label: SET_LABEL[s] }))} value={set} onChange={setSet} />
        <Segmented
          label="Head model given to REST"
          options={[
            { value: 'right', label: 'Right (four shells)' },
            { value: 'wrong', label: 'Wrong (no skull)' },
          ]}
          value={restModel}
          onChange={setRestModel}
        />
      </div>
    </>
  );
  const code = <CodeBlock code={infinityCode({ scenario, set, scheme, restModel })} title="MNE-Python: the same simulation" />;
  if (!sim || !maps)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  const target = SCENARIO_TARGET[scenario];
  const refSites = new Set(REF_SITES[scheme] ?? []);
  const electrodes = (names: string[]) =>
    names.map((name) => ({ u: unitOf(name) as Vec3, name, highlight: name === target || refSites.has(name) }));
  const row = sim.rows.find((r) => r.s === scheme)!;
  const truthAt = sim.truth[sim.t];
  const sgn = (x: number, d = 2) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Relative to infinity (the truth)</div>
          <HeadMap values={maps.truthMap} vmax={maps.vmaxTruth} unit="µV" electrodes={electrodes(sim.names)} />
        </div>
        <div>
          <div className="demo-panel-title">{scheme === 'csd' ? 'CSD (reference-free)' : `Referenced to ${SCHEME_LABEL[scheme].toLowerCase()}`}</div>
          <HeadMap values={maps.schemeMap} vmax={maps.vmaxScheme} unit={scheme === 'csd' ? 'µV/cm²' : 'µV'} electrodes={electrodes(maps.used)} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          at {target}: truth <b>{sgn(truthAt)} µV</b>, {SCHEME_LABEL[scheme].toLowerCase()}{' '}
          <b>{scheme === 'csd' ? `${sgn(row.at, 3)} µV/cm²` : `${sgn(row.at)} µV`}</b>
        </span>
        {scheme !== 'csd' && (
          <span>
            error over the cap <b>{Math.round(100 * row.err)}%</b> (shape unchanged: only a constant is added)
          </span>
        )}
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Reference</th>
              {sim.rows.map((r) => (
                <th key={r.s} style={r.s === scheme ? { color: 'var(--accent)' } : undefined}>
                  {SCHEME_LABEL[r.s]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>at {target}</td>
              {sim.rows.map((r) => (
                <td key={r.s}>{r.s === 'csd' ? `${sgn(r.at, 3)}*` : sgn(r.at)}</td>
              ))}
            </tr>
            <tr>
              <td>error over the cap</td>
              {sim.rows.map((r) => (
                <td key={r.s}>{r.s === 'csd' ? 'n/a' : `${Math.round(100 * r.err)}%`}</td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Simulated data: {scenario === 'posterior' ? 'one radial dipole' : scenario === 'vertex' ? 'one radial dipole' : 'two dipoles, one per hemisphere,'} in a
        four-shell sphere (brain, CSF, skull, scalp), potentials in µV (CSD in µV/cm², marked *). Error over the cap: the size of the difference from the truth across
        the {sim.scalp.length} cap electrodes, as a percentage of the truth. Highlighted: {target}
        {refSites.size ? ` and the reference ${refSites.size > 1 ? 'sites' : 'site'}` : ''}. The mastoids (TP9/TP10) and the nose are extra channels, not part of the
        average reference. REST uses a lead field computed on a 1.5 cm grid of sources inside the brain.
      </p>
      {code}
    </div>
  );
}
