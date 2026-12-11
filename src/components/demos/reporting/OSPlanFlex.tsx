/**
 * Real data, null effect: how much a vague analysis plan inflates false positives. The N170 multiverse
 * scores of every participant are centred on zero (no effect anywhere) and their signs flipped at
 * random; a plan fixes some of the six choices and leaves the others open, and an analyst who reports
 * any significant open path finds an effect in the share of null studies shown.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { AUTHORS_SPEC, MV_CHOICES, MV_KEYS, MV_LABELS, runMultiverse, type MvChoiceKey } from '../../../lib/dsp/multiverse';
import { allowedPaths, centerScores, flexFpr, signFlips, type FlexResult } from '../../../lib/dsp/planFlex';
import { linearScale } from '../ui';
import CodeBlock from '../CodeBlock';
import { planFlexCode } from './code/openScience';

const N_SIM = 2000;
/** The order in which the cumulative curve opens the choices: analysis choices first. */
const OPEN_ORDER: MvChoiceKey[] = ['window', 'site', 'measure', 'baseline', 'lowpass', 'ref'];
const PRESETS: { id: string; label: string; open: MvChoiceKey[] }[] = [
  { id: 'full', label: 'Fully specified', open: [] },
  { id: 'vague', label: 'Typical vague plan', open: ['site', 'window', 'measure'] },
  { id: 'prep', label: 'Only preprocessing open', open: ['ref', 'lowpass', 'baseline'] },
  { id: 'none', label: 'No plan', open: [...MV_KEYS] },
];
const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

function Curve({ points, current }: { points: { k: number; label: string; r: FlexResult }[]; current: FlexResult }) {
  const W = 600;
  const H = 280;
  const m = { l: 46, r: 40, t: 14, b: 58 };
  const sx = linearScale([0, points.length - 1], [m.l, W - m.r]);
  const yMax = 1;
  const sy = linearScale([0, yMax], [H - m.b, m.t]);
  const line = (f: (p: (typeof points)[number]) => number) => points.map((p, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)},${sy(Math.min(f(p), yMax)).toFixed(1)}`).join(' ');
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="demo-plot" role="img" aria-label="False-positive rate as the choices of the plan are left open one after another: the measured rate on null data and the rate if the paths were independent tests. The current plan is marked.">
      {[0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => (
        <g key={v}>
          <line className="grid" x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} />
          <text className="tick" x={m.l - 6} y={sy(v) + 4} textAnchor="end">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      <line x1={m.l} x2={W - m.r} y1={sy(0.05)} y2={sy(0.05)} stroke="var(--text-muted)" strokeDasharray="2 3" />
      <text className="tick" x={W - m.r} y={sy(0.05) - 4} textAnchor="end">
        nominal 5%
      </text>
      <path d={line((p) => p.r.fprIndependent)} fill="none" stroke="var(--text-muted)" strokeWidth={1.5} strokeDasharray="5 4" />
      <path d={line((p) => p.r.fpr)} fill="none" stroke="var(--c-pitfall)" strokeWidth={2.2} />
      {points.map((p, i) => (
        <g key={p.label}>
          <circle cx={sx(i)} cy={sy(p.r.fpr)} r={3.5} fill="var(--c-pitfall)" />
          <text className="tick" x={sx(i)} y={H - m.b + 16} textAnchor="middle">
            {p.label}
          </text>
          <text className="tick" x={sx(i)} y={H - m.b + 30} textAnchor="middle">
            {p.r.nPaths} {p.r.nPaths === 1 ? 'path' : 'paths'}
          </text>
        </g>
      ))}
      <text className="label" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">
        choices left open, cumulatively
      </text>
      {(() => {
        const i = points.findIndex((p) => p.r.nPaths === current.nPaths && Math.abs(p.r.fpr - current.fpr) < 1e-12);
        return i >= 0 ? <circle cx={sx(i)} cy={sy(current.fpr)} r={7} fill="none" stroke="var(--accent)" strokeWidth={2} /> : null;
      })()}
    </svg>
  );
}

export default function OSPlanFlex() {
  const [ready, setReady] = useState(false);
  const [data, setData] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Set<MvChoiceKey>>(() => new Set(PRESETS[1].open));
  const [seed, setSeed] = useState(11);
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (!ready) return;
    let alive = true;
    loadErpcoreAverages('n170')
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(String(e?.message ?? e)));
    return () => {
      alive = false;
    };
  }, [ready]);

  const subjects = useMemo(() => (data ? data.meta.subjects.map((_, i) => i) : []), [data]);
  const res = useMemo(
    () => (data ? runMultiverse({ times: data.times, sfreq: data.meta.sfreq, channels: data.meta.channels, data: data.data }, 'category', subjects) : null),
    [data, subjects],
  );
  const cs = useMemo(() => (res ? centerScores(res) : null), [res]);
  const flips = useMemo(() => (cs ? signFlips(N_SIM, cs.n, seed) : null), [cs, seed]);
  const current = useMemo(() => (res && cs && flips ? flexFpr(cs, allowedPaths(res, open, AUTHORS_SPEC), flips) : null), [res, cs, flips, open]);
  const curve = useMemo(() => {
    if (!res || !cs || !flips) return null;
    return [0, 1, 2, 3, 4, 5, 6].map((k) => {
      const o = new Set(OPEN_ORDER.slice(0, k));
      return { k, label: k === 0 ? 'none' : `+ ${MV_LABELS[OPEN_ORDER[k - 1]].title.toLowerCase()}`, r: flexFpr(cs, allowedPaths(res, o, AUTHORS_SPEC), flips) };
    });
  }, [res, cs, flips]);

  const toggle = (k: MvChoiceKey) =>
    setOpen((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });
  const activePreset = PRESETS.find((p) => p.open.length === open.size && p.open.every((k) => open.has(k)))?.id;

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  if (!current || !curve || !data) return <p className="demo-note">Loading the ERP CORE N170 averages and computing 576 analyses…</p>;

  return (
    <div>
      <div className="demo-controls" style={{ alignItems: 'center' }}>
        <div className="demo-seg" role="group" aria-label="Preset plans">
          {PRESETS.map((p) => (
            <button key={p.id} type="button" aria-pressed={activePreset === p.id} onClick={() => setOpen(new Set(p.open))}>
              {p.label}
            </button>
          ))}
        </div>
        <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
          New null studies
        </button>
      </div>
      <table className="demo-table os-plan" style={{ width: '100%' }}>
        <thead>
          <tr>
            <th style={{ textAlign: 'left' }}>Choice</th>
            <th style={{ textAlign: 'left' }}>The plan says</th>
            <th style={{ textAlign: 'left' }}>Left open</th>
          </tr>
        </thead>
        <tbody>
          {MV_KEYS.map((k) => {
            const opts = MV_CHOICES[k] as string[];
            const isOpen = open.has(k);
            return (
              <tr key={k}>
                <td>{MV_LABELS[k].title}</td>
                <td style={{ color: isOpen ? 'var(--text-muted)' : undefined }}>
                  {isOpen ? `any of ${opts.map((o) => MV_LABELS[k].options[o]).join(', ')}` : MV_LABELS[k].options[AUTHORS_SPEC[k]]}
                </td>
                <td>
                  <label className="demo-check" style={{ margin: 0 }}>
                    <input type="checkbox" checked={isOpen} onChange={() => toggle(k)} aria-label={`Leave ${MV_LABELS[k].title.toLowerCase()} open`} />
                    {opts.length} options
                  </label>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="demo-readout" style={{ marginTop: '0.6rem' }}>
        <span>
          Paths the plan allows: <b>{current.nPaths}</b>
        </span>
        <span>
          False-positive rate (any allowed path significant): <b>{pct(current.fpr)}</b>
        </span>
        <span>
          The plan’s own path alone: <b>{pct(current.fprSingle)}</b>
        </span>
        <span>
          If the paths were independent: <b>{pct(current.fprIndependent)}</b>
        </span>
        {current.fpr > 0 && current.nPaths > 1 && (
          <span>
            Significant paths per false-positive study: <b>{current.meanHits.toFixed(1)}</b>
          </span>
        )}
      </div>
      <Curve points={curve} current={current} />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>measured on null N170 data (sign flips)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>if the paths were independent tests</span>
      </div>
      <CodeBlock
        code={planFlexCode({ open: MV_KEYS.filter((k) => open.has(k)), nSim: N_SIM, seed, subjects: data.meta.subjects })}
        note="Downloads the authors’ epoch files from OSF (about 8 MB per participant), rebuilds the allowed paths and runs the same null studies with the same random numbers; the rate matches the demo’s within a draw or two (the filters differ by about 10⁻⁴ µV)."
      />
    </div>
  );
}
