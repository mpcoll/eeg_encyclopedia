/**
 * Real data: alpha-band connectivity between 8 electrodes, eyes closed vs eyes open, 20 EEGBCI
 * participants. One matrix per method; click a cell for that pair's values.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { CONN_LABELS, type ConnMethod } from '../../../lib/dsp/connectivity';
import { groupMean, REST, type RestConn } from './connRest';
import { loadRestConnInWorker } from './connRestClient';
import { restDataCode } from './code/coherence';

type View = 'closed' | 'open' | 'diff';

const SHORT: Partial<Record<ConnMethod, string>> = { coh: 'Coherence', imcoh: '|Imag. coherency|', plv: 'PLV', pli: 'PLI', wpli: 'wPLI', wpli2_debiased: 'Debiased wPLI²' };

function colour(v: number, diverging: boolean): string {
  if (!Number.isFinite(v)) return 'var(--bg-soft, #eee)';
  if (diverging) {
    const t = Math.max(-1, Math.min(1, v));
    return t >= 0 ? `color-mix(in srgb, var(--fig-pos) ${Math.round(t * 100)}%, var(--bg))` : `color-mix(in srgb, var(--fig-neg) ${Math.round(-t * 100)}%, var(--bg))`;
  }
  const t = Math.max(0, Math.min(1, v));
  return `color-mix(in srgb, var(--fig-accent) ${Math.round(t * 100)}%, var(--bg))`;
}

export default function CORestData(props: { methods?: ConnMethod[]; defaultMethod?: ConnMethod }) {
  const methods = props.methods ?? ['coh', 'imcoh', 'wpli'];
  const [data, setData] = useState<RestConn | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [method, setMethod] = useState<ConnMethod>(props.defaultMethod ?? methods[0]);
  const [view, setView] = useState<View>('closed');
  const [sel, setSel] = useState<number>(-1);

  useEffect(() => {
    loadRestConnInWorker().then(setData).catch((e) => setError(String(e)));
  }, []);

  const stats = useMemo(() => {
    if (!data) return null;
    const abs = method === 'imcoh';
    const closed = groupMean(data, 'closed', method, abs);
    const open = groupMean(data, 'open', method, abs);
    const mean = (a: Float64Array) => a.reduce((s, v) => s + v, 0) / a.length;
    const pow = (c: 'closed' | 'open') => {
      let s = 0;
      for (const row of data.power[c]) for (const v of row) s += v;
      return s / (data.power[c].length * data.power[c][0].length);
    };
    const nUp = closed.reduce((n, v, k) => n + (v > open[k] ? 1 : 0), 0);
    return { closed, open, mC: mean(closed), mO: mean(open), powRatio: pow('closed') / pow('open'), nUp };
  }, [data, method]);

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !stats) return <p className="demo-readout">Loading 20 participants and computing their spectra…</p>;

  const ch = data.channels;
  const n = ch.length;
  const vals = view === 'closed' ? stats.closed : view === 'open' ? stats.open : stats.closed.map((v, k) => v - stats.open[k]);
  const scaleMax = view === 'diff' ? Math.max(0.05, ...Array.from(vals, Math.abs)) : method === 'imcoh' || method === 'wpli2_debiased' ? 0.5 : 1;
  const cell = 34;
  const off = 34;
  const W = off + n * cell + 4;
  const defPair = data.pairs.findIndex(([i, j]) => ch[i] === 'F3' && ch[j] === 'O1');
  const k = sel >= 0 ? sel : Math.max(0, defPair);
  const [pi, pj] = data.pairs[k];
  const pairMean = (cond: 'closed' | 'open', m: ConnMethod, abs = false) => {
    const rows = data.values[cond][m];
    return rows.reduce((s, r) => s + (abs ? Math.abs(r[k]) : r[k]), 0) / rows.length;
  };
  const phaseDeg = (cond: 'closed' | 'open') => {
    let re = 0;
    let im = 0;
    for (const p of data.phase[cond]) {
      re += Math.cos(p[k]);
      im += Math.sin(p[k]);
    }
    return (Math.atan2(im, re) * 180) / Math.PI;
  };
  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Measure" options={methods.map((m) => ({ value: m, label: SHORT[m] ?? CONN_LABELS[m] }))} value={method} onChange={setMethod} />
        <Segmented
          label="Condition"
          options={[
            { value: 'closed', label: 'Eyes closed' },
            { value: 'open', label: 'Eyes open' },
            { value: 'diff', label: 'Closed − open' },
          ]}
          value={view}
          onChange={setView}
        />
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">
            {SHORT[method]}, 8–13 Hz, mean of 20 participants{view === 'diff' ? ' (difference)' : ''}
          </div>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${W}`} role="img" aria-label="Connectivity matrix between eight electrodes" style={{ maxWidth: 340, display: 'block' }}>
            {ch.map((name, i) => (
              <g key={name}>
                <text x={off - 4} y={off + i * cell + cell / 2 + 4} textAnchor="end" className="tick">
                  {name}
                </text>
                <text x={off + i * cell + cell / 2} y={off - 6} textAnchor="middle" className="tick">
                  {name}
                </text>
              </g>
            ))}
            {data.pairs.map(([i, j], q) => {
              const [r, c] = i > j ? [i, j] : [j, i];
              const v = vals[q] / scaleMax;
              return (
                <g key={q} onClick={() => setSel(q)} style={{ cursor: 'pointer' }}>
                  <rect x={off + c * cell} y={off + r * cell} width={cell - 2} height={cell - 2} fill={colour(v, view === 'diff')} stroke={q === k ? 'var(--text)' : 'none'} strokeWidth={2} />
                  <text x={off + c * cell + cell / 2 - 1} y={off + r * cell + cell / 2 + 3} textAnchor="middle" className="tick" style={{ fontSize: 9 }}>
                    {vals[q].toFixed(2).replace(/^(-?)0\./, '$1.')}
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="demo-note">Colour scale: {view === 'diff' ? `±${scaleMax.toFixed(2)}` : `0 to ${scaleMax}`}. Click a cell to inspect the pair.</p>
        </div>
        <div className="demo-readout" style={{ flexDirection: 'column', alignItems: 'flex-start' }}>
          <span>
            mean over the 28 pairs: eyes closed <b>{stats.mC.toFixed(3)}</b>, eyes open <b>{stats.mO.toFixed(3)}</b>; higher with eyes closed for <b>{stats.nUp}</b> of 28 pairs
          </span>
          <span>
            alpha power, eyes closed / eyes open: <b>×{stats.powRatio.toFixed(1)}</b>
          </span>
          <span>
            pair <b>{ch[pi]}–{ch[pj]}</b>: coherence <b>{pairMean('closed', 'coh').toFixed(2)}</b> closed / <b>{pairMean('open', 'coh').toFixed(2)}</b> open; |imag. coherency| <b>{pairMean('closed', 'imcoh', true).toFixed(2)}</b> / <b>{pairMean('open', 'imcoh', true).toFixed(2)}</b>; wPLI <b>{pairMean('closed', 'wpli').toFixed(2)}</b> / <b>{pairMean('open', 'wpli').toFixed(2)}</b>
          </span>
          <span>
            mean phase of the coherency, eyes closed: <b>{phaseDeg('closed').toFixed(0)}°</b> (0° or ±180° = zero lag)
          </span>
          <span>
            {data.nEpochs} epochs of {REST.epochLen / 160} s per participant and condition, multitaper ({REST.bandwidth} Hz bandwidth)
          </span>
        </div>
      </div>
      <CodeBlock code={restDataCode(method)} title="MNE-Python and mne-connectivity: the same analysis from the original recordings" />
    </div>
  );
}
