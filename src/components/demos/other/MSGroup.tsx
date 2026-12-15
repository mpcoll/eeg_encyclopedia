/**
 * Group-level microstates of 20 EEGBCI participants (precomputed with pycrostates by
 * data/scripts/make_microstates_data.py): group maps A-D, how well each participant's own maps
 * match them, and the temporal parameters with eyes open and closed.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadMsEegbci, type MsData } from '../../../lib/data/msEegbci';
import { loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import CodeBlock from '../CodeBlock';
import { Segmented, niceTicks } from '../ui';

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
import { MSMap, MS_COLORS } from './msShared';
import { msGroupCode } from './code/microstates';

type Metric = 'meandurs_ms' | 'occurrences' | 'timecov' | 'match';
const METRICS: { value: Metric; label: string; unit: string; scale: number }[] = [
  { value: 'meandurs_ms', label: 'Mean duration', unit: 'ms', scale: 1 },
  { value: 'occurrences', label: 'Occurrence', unit: 'per s', scale: 1 },
  { value: 'timecov', label: 'Coverage', unit: '%', scale: 100 },
  { value: 'match', label: 'Match of own maps', unit: '|r|', scale: 1 },
];

const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
const sd = (a: number[]) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1));
};

function Paired(props: { open: number[][]; closed: number[][]; names: string[]; unit: string; title: string }) {
  const W = 860;
  const H = 260;
  const m = { l: 52, r: 10, t: 24, b: 40 };
  const all = [...props.open.flat(), ...props.closed.flat()];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  const y = (v: number) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  const groupW = (W - m.l - m.r) / props.names.length;
  const xo = (c: number) => m.l + groupW * c + groupW * 0.3;
  const xc = (c: number) => m.l + groupW * c + groupW * 0.7;
  const ticks = niceTicks(lo, hi, 5);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title}>
      <text x={m.l} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
        {props.title}
      </text>
      {ticks.map((v) => (
        <g key={v}>
          <line className="grid" x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} opacity={0.4} />
          <text className="tick" x={m.l - 6} y={y(v) + 4} textAnchor="end">
            {fmt(v, Math.abs(hi - lo) < 2 ? 2 : 0)}
          </text>
        </g>
      ))}
      <text className="label" x={12} y={(H - m.b + m.t) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(H - m.b + m.t) / 2})`}>
        {props.unit}
      </text>
      {props.names.map((n, c) => {
        const o = props.open[c];
        const cl = props.closed[c];
        return (
          <g key={n}>
            {o.map((v, s) => (
              <line key={s} x1={xo(c)} x2={xc(c)} y1={y(v)} y2={y(cl[s])} stroke="var(--text-muted)" strokeWidth={0.8} opacity={0.45} />
            ))}
            {o.map((v, s) => (
              <circle key={`o${s}`} cx={xo(c)} cy={y(v)} r={2.3} fill="var(--text-muted)" opacity={0.7} />
            ))}
            {cl.map((v, s) => (
              <circle key={`c${s}`} cx={xc(c)} cy={y(v)} r={2.3} fill="var(--text-muted)" opacity={0.7} />
            ))}
            <line x1={xo(c)} x2={xc(c)} y1={y(mean(o))} y2={y(mean(cl))} stroke={MS_COLORS[c]} strokeWidth={3.5} />
            <text className="tick" x={xo(c)} y={H - m.b + 14} textAnchor="middle">
              open
            </text>
            <text className="tick" x={xc(c)} y={H - m.b + 14} textAnchor="middle">
              closed
            </text>
            <text x={(xo(c) + xc(c)) / 2} y={H - 6} textAnchor="middle" style={{ fontSize: 12, fontWeight: 700, fill: MS_COLORS[c], fontFamily: 'var(--font-sans)' }}>
              {n}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function MSGroup() {
  const [d, setD] = useState<MsData | null>(null);
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [err, setErr] = useState('');
  const [metric, setMetric] = useState<Metric>('timecov');
  useEffect(() => {
    Promise.all([loadMsEegbci(), loadSourceMesh()])
      .then(([a, b]) => {
        setD(a);
        setMesh(b);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const tab = useMemo(() => {
    if (!d) return null;
    const g = d.meta.group;
    const spec = METRICS.find((x) => x.value === metric)!;
    const get = (cond: 'open' | 'closed') =>
      g.class_names.map((_, c) =>
        metric === 'match'
          ? g.individual_match[cond].map((M) => Math.max(...M.map((row) => row[c])))
          : g.params[cond].map((p) => p[metric][c] * spec.scale),
      );
    const gev = (cond: 'open' | 'closed') => g.params[cond].map((p) => p.gev * 100);
    const exc = (cond: 'open' | 'closed') => g.params[cond].map((p) => p.excluded * 100);
    return { spec, open: get('open'), closed: get('closed'), gev, exc };
  }, [d, metric]);

  if (err) return <p className="demo-note">Could not load the demo data: {err}</p>;
  if (!d || !mesh || !tab) return <p className="demo-note">Loading…</p>;
  const g = d.meta.group;
  const nCls = g.class_names.length;
  const dec = metric === 'match' ? 2 : metric === 'occurrences' ? 2 : metric === 'timecov' ? 1 : 0;

  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
        {g.maps.map((m, c) => (
          <MSMap key={c} mesh={mesh} channels={d.meta.channels} values={m} label={g.class_names[c]} color={MS_COLORS[c]} />
        ))}
      </div>
      <div className="demo-controls">
        <Segmented label="Show" options={METRICS.map((x) => ({ value: x.value, label: x.label }))} value={metric} onChange={setMetric} />
      </div>
      <Paired
        title={`${tab.spec.label} per participant (grey) and the mean (colour), 20 participants`}
        open={tab.open}
        closed={tab.closed}
        names={g.class_names}
        unit={tab.spec.unit}
      />
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th style={{ textAlign: 'left' }}>
                {tab.spec.label} ({tab.spec.unit}), mean ± SD
              </th>
              {g.class_names.map((n) => (
                <th key={n}>{n}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(['open', 'closed'] as const).map((cond) => (
              <tr key={cond}>
                <td>{cond === 'open' ? 'Eyes open' : 'Eyes closed'}</td>
                {Array.from({ length: nCls }, (_, c) => {
                  const v = (cond === 'open' ? tab.open : tab.closed)[c];
                  return (
                    <td key={c} style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>
                      {fmt(mean(v), dec)} ± {fmt(sd(v), dec)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          GEV of the group maps (all labelled samples): <b>{fmt(mean(tab.gev('open')), 1)}%</b> eyes open, <b>{fmt(mean(tab.gev('closed')), 1)}%</b> eyes closed
        </span>
        <span>
          excluded as high-GFP stretches: <b>{fmt(mean(tab.exc('open')), 1)}%</b> and <b>{fmt(mean(tab.exc('closed')), 1)}%</b> of the minute
        </span>
      </div>
      <CodeBlock code={msGroupCode()} title="Python (MNE + pycrostates): how the group results were computed" note="This is the pipeline of data/scripts/make_microstates_data.py, which produced the values shown." />
    </div>
  );
}
