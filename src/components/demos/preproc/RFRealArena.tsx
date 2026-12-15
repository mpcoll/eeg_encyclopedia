/**
 * Compare page, real data: the seven ERP CORE components measured as the authors measure them (mean
 * amplitude of the difference wave in their window, at their channel), under each reference built from
 * the 28 channels in the files. Lateralized components (N2pc, LRP) are differences between hemispheres,
 * so every voltage reference gives the same number; the CSD does not.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { LinePlot } from '../ui';
import CodeBlock from '../CodeBlock';
import { ARENA_PARADIGMS, REAL_REF_LABEL, realArenaCode, type RealRef } from './code/referencing';
import { differenceWave, REAL_REFS, refScores, refUnit } from './rfReal';

const COLORS: Record<RealRef, string> = {
  published: 'var(--text)',
  average: 'var(--accent)',
  cz: 'var(--c-pitfall)',
  fp: 'var(--c-choose)',
  oz: 'var(--c-decide)',
  csd: 'var(--c-math)',
};

export default function RFRealArena() {
  const [paradigm, setParadigm] = useState<ErpcoreParadigm>('p3');
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    setAvg(null);
    setError('');
    loadErpcoreAverages(paradigm).then(
      (d) => alive && setAvg(d),
      (e) => alive && setError(String(e?.message ?? e)),
    );
    return () => {
      alive = false;
    };
  }, [paradigm]);

  const res = useMemo(() => {
    if (!avg || avg.meta.paradigm.toLowerCase() !== paradigm) return null;
    const nS = avg.meta.subjects.length;
    const rows = REAL_REFS.map((r) => ({ r, ...refScores(avg, r) }));
    const waves = Object.fromEntries(
      REAL_REFS.filter((r) => r !== 'csd').map((r) => {
        const out = new Float64Array(avg.meta.n_times);
        for (let s = 0; s < nS; s++) {
          const w = differenceWave(avg, r, s);
          for (let t = 0; t < out.length; t++) out[t] += w[t] / nS;
        }
        return [r, Array.from(out)];
      }),
    );
    return { rows, waves, t: Array.from(avg.times, (x) => x * 1000) };
  }, [avg, paradigm]);

  const info = ARENA_PARADIGMS.find((p) => p.id === paradigm)!;
  const selector = (
    <div className="demo-controls">
      <div>
        <div className="demo-sub">Component</div>
        <div className="demo-seg" role="group" aria-label="Component" style={{ fontSize: '0.8rem' }}>
          {ARENA_PARADIGMS.map((p) => (
            <button key={p.id} type="button" aria-pressed={p.id === paradigm} onClick={() => setParadigm(p.id as ErpcoreParadigm)} style={{ padding: '0.3rem 0.5rem' }}>
              {p.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
  const meas = avg?.meta.measurement;
  const code =
    avg && meas && res ? (
      <CodeBlock
        code={realArenaCode({
          paradigm: info.py,
          subjects: avg.meta.subjects.slice(0, 3),
          channel: meas.channel,
          window: meas.window_ms,
          lateral: meas.channel.includes('/'),
        })}
        note="Downloads the first three included participants’ epochs from OSF; the demo uses all of them, so its numbers differ."
      />
    ) : null;
  if (!avg || !res || !meas)
    return (
      <div>
        {selector}
        <p className="demo-readout">{error ? `Could not load the data: ${error}` : 'Loading ERP CORE data…'}</p>
      </div>
    );
  const lateral = meas.channel.includes('/');
  const pub = res.rows[0];
  const [w0, w1] = meas.window_ms;
  const all = Object.values(res.waves).flat();
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const sgn = (x: number, d = 2) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
  const tMin = res.t[0];
  const tMax = res.t[res.t.length - 1];
  return (
    <div>
      {selector}
      <div className="demo-pair" style={{ marginTop: '0.6rem', alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">
            {info.label}: {lateral ? `contralateral minus ipsilateral, ${meas.channel}` : `${meas.difference.replace(' - ', ' minus ')} at ${meas.channel}`}
          </div>
          <LinePlot
            x={res.t}
            width={400}
            height={250}
            xDomain={[Math.max(tMin, -200), Math.min(tMax, 800)]}
            yDomain={[lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)]}
            xLabel={`Time from the ${avg.meta.lock} (ms)`}
            yLabel="µV, positive up"
            spans={[{ x0: w0, x1: w1, color: 'var(--c-decide)', label: 'window' }]}
            series={REAL_REFS.filter((r) => r !== 'csd').map((r) => ({ y: res.waves[r], color: COLORS[r], label: REAL_REF_LABEL[r] }))}
          />
          <div className="demo-legend">
            {REAL_REFS.filter((r) => r !== 'csd').map((r) => (
              <span key={r} style={{ ['--sw' as string]: COLORS[r] }}>
                {REAL_REF_LABEL[r]}
              </span>
            ))}
          </div>
          <p className="demo-note">Grand-average difference wave under the five voltage references{lateral ? ' (the five curves lie on top of each other)' : ''}.</p>
        </div>
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th>Reference</th>
                <th>Mean</th>
                <th>SD</th>
                <th>
                  d<sub>z</sub>
                </th>
                <th>vs published</th>
              </tr>
            </thead>
            <tbody>
              {res.rows.map((x) => (
                <tr key={x.r}>
                  <td>{REAL_REF_LABEL[x.r]}</td>
                  <td>
                    {sgn(x.mean, x.r === 'csd' ? 3 : 2)} {refUnit(x.r)}
                  </td>
                  <td>{x.sd.toFixed(x.r === 'csd' ? 3 : 2)}</td>
                  <td>{x.dz.toFixed(2)}</td>
                  <td>{x.r === 'csd' ? 'other units' : `${Math.round((100 * x.mean) / pub.mean)}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          {avg.meta.subjects.length} participants; published reference: <b>{avg.meta.reference}</b>
        </span>
        <span>
          window {w0} to {w1} ms; d<sub>z</sub> from {Math.min(...res.rows.map((x) => x.dz)).toFixed(2)} to {Math.max(...res.rows.map((x) => x.dz)).toFixed(2)}
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE (the authors’ per-participant averages). Each participant’s score is the mean amplitude of the difference wave in the authors’ window, at their
        channel; d<sub>z</sub> = mean / SD across participants. P9 and P10, the authors’ reference for six of the seven components, are not in the files, so the
        mastoid-like reference can only be shown as published.
      </p>
      {code}
    </div>
  );
}
