/**
 * Classic result (Joyce & Rossion, 2005), simulated: one bilateral occipito-temporal dipole pair produces
 * both the N170 (lateral occipito-temporal sites) and the vertex positive potential (VPP, Cz). Changing
 * the reference trades one for the other, while their difference and the map's shape stay the same.
 */
import { useEffect, useMemo, useState } from 'react';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { applyVec } from '../../../lib/dsp/reference';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { n170ClassicCode } from './code/referencing';
import { capElectrodes, potentials, scalpOf, scenarioDipoles, schemeMatrix, unitOf, type Scheme } from './rfSim';

const GRID = gridPoints();
const REFS: Scheme[] = ['nose', 'mastoids', 'average', 'infinity'];
const LABEL: Record<string, string> = { nose: 'Nose', mastoids: 'Linked mastoids', average: 'Average', infinity: 'Infinity' };
const TIMES = Array.from({ length: 251 }, (_, i) => -100 + 2 * i);
const COURSE = TIMES.map((t) => Math.exp(-0.5 * ((t - 170) / 25) ** 2));

function derive() {
  const names = capElectrodes('64');
  const scalp = scalpOf('64');
  const v = potentials(scenarioDipoles('n170'), names);
  const iPO8 = names.indexOf('PO8');
  const iCz = names.indexOf('Cz');
  const byRef = Object.fromEntries(
    REFS.map((r) => {
      const y = applyVec(schemeMatrix(r, names, scalp), v);
      return [r, { y, po8: y[iPO8], cz: y[iCz] }];
    }),
  );
  let vmax = 0;
  for (const r of REFS) for (const x of byRef[r].y) vmax = Math.max(vmax, Math.abs(x));
  const u = names.map(unitOf);
  const W = splineMatrix(u, GRID.map((g) => (g && g[2] >= Math.cos((118 * Math.PI) / 180) ? g : null)));
  return { names, byRef, vmax, W };
}

export default function RFClassicN170() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [ref, setRef] = useState<Scheme>('nose');
  const d = useMemo(() => (ready ? derive() : null), [ready]);
  const controls = (
    <div className="demo-controls">
      <Segmented label="Reference" options={REFS.map((r) => ({ value: r, label: LABEL[r] }))} value={ref} onChange={setRef} />
    </div>
  );
  const code = <CodeBlock code={n170ClassicCode()} title="MNE-Python: the same simulation" />;
  if (!d)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  const cur = d.byRef[ref];
  const inf = d.byRef.infinity;
  const map = interpolate(d.W, cur.y);
  const electrodes = d.names.map((name) => ({
    u: unitOf(name) as Vec3,
    name,
    highlight: name === 'PO8' || name === 'Cz' || (ref === 'nose' && name === 'Nose') || (ref === 'mastoids' && (name === 'TP9' || name === 'TP10')),
  }));
  const sgn = (x: number) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(2);
  const lim = Math.max(...REFS.flatMap((r) => [Math.abs(d.byRef[r].po8), Math.abs(d.byRef[r].cz)])) * 1.1;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">N170 at PO8 and VPP at Cz</div>
          <LinePlot
            x={TIMES}
            width={400}
            height={250}
            xDomain={[-100, 400]}
            yDomain={[-lim, lim]}
            xLabel="Time (ms)"
            yLabel="µV, positive up"
            series={[
              { y: COURSE.map((c) => c * cur.po8), color: 'var(--accent)', label: 'PO8' },
              { y: COURSE.map((c) => c * cur.cz), color: 'var(--c-pitfall)', label: 'Cz' },
              ...(ref === 'infinity'
                ? []
                : [
                    { y: COURSE.map((c) => c * inf.po8), color: 'var(--accent)', dashed: true },
                    { y: COURSE.map((c) => c * inf.cz), color: 'var(--c-pitfall)', dashed: true },
                  ]),
            ]}
          />
          <p className="demo-note">Solid: under the chosen reference. Dashed: relative to infinity.</p>
        </div>
        <div>
          <div className="demo-panel-title">Map at 170 ms, {LABEL[ref].toLowerCase()}</div>
          <HeadMap values={map} vmax={d.vmax} unit="µV" electrodes={electrodes} />
        </div>
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>At 170 ms</th>
              {REFS.map((r) => (
                <th key={r} style={r === ref ? { color: 'var(--accent)' } : undefined}>
                  {LABEL[r]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>N170 at PO8 (µV)</td>
              {REFS.map((r) => (
                <td key={r}>{sgn(d.byRef[r].po8)}</td>
              ))}
            </tr>
            <tr>
              <td>VPP at Cz (µV)</td>
              {REFS.map((r) => (
                <td key={r}>{sgn(d.byRef[r].cz)}</td>
              ))}
            </tr>
            <tr>
              <td>PO8 − Cz (µV)</td>
              {REFS.map((r) => (
                <td key={r}>{sgn(d.byRef[r].po8 - d.byRef[r].cz)}</td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Simulated data: two occipito-temporal dipoles (12 nA·m each, one per hemisphere) in a four-shell sphere, their negative ends toward the lower lateral
        occipito-temporal scalp and their positive ends toward the vertex; the moment follows a Gaussian time course peaking at 170 ms. Average: the 66 scalp
        channels of the cap.
      </p>
      {code}
    </div>
  );
}
