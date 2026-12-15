/**
 * Common montages side by side: where the electrodes sit (top view of all 10-5 positions, and the
 * 3D template head for layouts within the 86 10-10 positions), how far apart they are, the largest
 * hole inside the 10-20 ring and how far down the head they reach.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import { WrapSeg } from './designPlots';
import { HeadView } from '../../source/BrainView';
import { loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import { loadMontage1005, montageNames, montageStats, type Montage1005 } from '../../../lib/dsp/montageSampling';
import { TopFrame, topProject } from './mtTopView';

type Layout = '19' | '32' | 'erpcore' | '64' | 'all' | 'e128' | 'e256';
const LAYOUTS: { value: Layout; label: string; long: string }[] = [
  { value: '19', label: '19', long: '19 (10-20)' },
  { value: 'erpcore', label: '30 (ERP CORE)', long: '30 (ERP CORE)' },
  { value: '32', label: '32', long: '32 (a common 10-10 cap)' },
  { value: '64', label: '64', long: '64 (EEGBCI, 10-10)' },
  { value: 'all', label: '86 (all 10-10)', long: '86 (all 10-10)' },
  { value: 'e128', label: '128', long: '128 (evenly spread 10-5)' },
  { value: 'e256', label: '256', long: '256 (evenly spread 10-5)' },
];
const W = 400;
const R = 180;

export default function MTMontages() {
  const [m, setM] = useState<Montage1005 | null>(null);
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [layout, setLayout] = useState<Layout>('erpcore');
  useEffect(() => {
    loadMontage1005().then(setM, (e) => setErr(String(e)));
    loadSourceMesh().then(setMesh, () => undefined);
  }, []);

  const rows = useMemo(() => (m ? LAYOUTS.map((l) => ({ ...l, s: montageStats(m, montageNames(m, l.value)) })) : null), [m]);
  const names = useMemo(() => (m ? montageNames(m, layout) : []), [m, layout]);
  const inTenTen = layout !== 'e128' && layout !== 'e256';
  const headElectrodes = useMemo(() => (inTenTen ? { names } : undefined), [inTenTen, names]);

  if (err) return <p className="demo-readout">Could not load the electrode positions: {err}</p>;
  if (!m || !rows) return <p className="demo-readout">Loading electrode positions…</p>;
  const set = new Set(names);
  const c = W / 2;

  return (
    <div>
      <WrapSeg label="Layout" options={LAYOUTS.map(({ value, label }) => ({ value, label }))} value={layout} onChange={setLayout} />
      <div className="demo-row" style={{ alignItems: 'start' }}>
        <div>
          <p className="demo-sub">Top view: the layout (filled) among the 343 positions of the 10-5 system</p>
          <TopFrame W={W} R={R} ariaLabel={`Top view of the ${names.length}-electrode layout`}>
            {m.names.map((n, i) => {
              const [x, y] = topProject(m.u[i]);
              const on = set.has(n);
              return on ? null : <circle key={n} cx={c + x * R} cy={c - y * R} r={1.8} fill="var(--text-muted)" opacity={0.45} />;
            })}
            {names.map((n) => {
              const [x, y] = topProject(m.u[m.names.indexOf(n)]);
              return (
                <circle key={n} cx={c + x * R} cy={c - y * R} r={names.length > 100 ? 3.6 : 5} fill="var(--accent)" stroke="var(--bg-elev)" strokeWidth={1.2}>
                  <title>{n}</title>
                </circle>
              );
            })}
          </TopFrame>
        </div>
        <div>
          <p className="demo-sub">{inTenTen ? 'On the template head (drag to rotate)' : 'The template head carries only the 86 10-10 positions; this layout is shown in the top view'}</p>
          {inTenTen ? (
            <HeadView mesh={mesh} views={['lateral-left', 'anterior']} columns={1} viewAspect={1.15} electrodes={headElectrodes} showBrain={false} scalpAlpha={0.9} ariaLabel={`The ${names.length}-electrode layout on the template head`} />
          ) : (
            <p className="demo-readout">
              <span>
                The 128 and 256 sets add 10-5 positions one at a time, each the farthest from those already chosen.
                They are evenly spread like geodesic nets, but they are not any manufacturer’s layout.
              </span>
            </p>
          )}
        </div>
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th scope="col" style={{ textAlign: 'left' }}>Layout</th>
              <th scope="col">Nearest neighbour (median, mm)</th>
              <th scope="col">Largest hole inside the 10-20 ring (mm)</th>
              <th scope="col">Lowest electrode (° from Cz)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const on = r.value === layout;
              const st = { fontFamily: 'var(--font-mono)', background: on ? 'var(--accent-soft)' : undefined, fontWeight: on ? 700 : 400 };
              return (
                <tr key={r.value}>
                  <th scope="row" style={{ textAlign: 'left', background: st.background }}>{r.long}</th>
                  <td style={st}>{fmt(r.s.medianNeighbourMm, 1)}</td>
                  <td style={st}>{fmt(r.s.largestGapMm, 1)}</td>
                  <td style={st}>{fmt(r.s.lowestThetaDeg, 2)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
