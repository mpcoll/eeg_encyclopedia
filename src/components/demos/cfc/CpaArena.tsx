/**
 * Arena for the compare-pac page: scenarios × estimators, computed live in the browser.
 * Each repetition is a new simulated signal; every estimator gets a surrogate test.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { PAC_ESTIMATORS, PAC_LABELS, type PacEstimator } from '../../../lib/dsp/pac';
import { SCENARIOS, runRep, summarize, type RepResult, type ScenarioId } from '../../../lib/dsp/pacArena';
import CodeBlock from '../CodeBlock';
import { Checkbox, fmt, linearScale, niceTicks } from '../ui';
import { arenaCode } from './code/comparePac';

const N_REP = 25;
const N_SURR = 100;
const SHORT: Record<PacEstimator, string> = { mvl: 'MVL', mvlNorm: 'MVL norm.', dpac: 'dPAC', mi: 'MI', plv: 'PLV', glm: 'GLM' };
const COND_COLORS = ['var(--accent)', 'var(--c-pitfall)'];

const key = (sid: ScenarioId, ci: number) => `${sid}:${ci}`;

function ZStrip(props: { reps: RepResult[][]; labels: string[] }) {
  const { reps } = props;
  const W = 640;
  const H = 240;
  const m = { top: 12, right: 12, bottom: 34, left: 44 };
  let zmin = -2;
  let zmax = 4;
  reps.forEach((rs) => rs.forEach((r) => PAC_ESTIMATORS.forEach((e) => {
    if (Number.isFinite(r[e].z)) {
      zmin = Math.min(zmin, r[e].z);
      zmax = Math.max(zmax, r[e].z);
    }
  })));
  zmax = Math.min(zmax, 40);
  const sy = linearScale([zmin, zmax], [H - m.bottom, m.top]);
  const colW = (W - m.left - m.right) / PAC_ESTIMATORS.length;
  const nc = reps.length;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="z-scores of each estimator, one dot per simulated recording">
      {niceTicks(zmin, zmax, 5).map((v) => (
        <g key={v}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeOpacity={0.5} />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      <line x1={m.left} x2={W - m.right} y1={sy(1.645)} y2={sy(1.645)} stroke="var(--text-muted)" strokeDasharray="4 3" />
      <text x={W - m.right - 2} y={sy(1.645) - 4} className="tick" textAnchor="end">
        z = 1.64
      </text>
      {PAC_ESTIMATORS.map((e, j) => {
        const cx = m.left + colW * (j + 0.5);
        return (
          <g key={e}>
            <text x={cx} y={H - m.bottom + 16} className="tick" textAnchor="middle">
              {SHORT[e]}
            </text>
            {reps.map((rs, ci) =>
              rs.map((r, k) => {
                const z = Math.max(zmin, Math.min(zmax, r[e].z));
                const off = nc === 2 ? (ci === 0 ? -0.18 : 0.18) * colW : 0;
                const jitter = (((k * 37) % N_REP) / N_REP - 0.5) * colW * (nc === 2 ? 0.22 : 0.45);
                return <circle key={`${ci}-${k}`} cx={cx + off + jitter} cy={sy(z)} r={2.6} fill={COND_COLORS[ci]} fillOpacity={0.65} />;
              }),
            )}
          </g>
        );
      })}
      <text transform={`translate(13 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        z vs surrogates
      </text>
    </svg>
  );
}

export default function CpaArena() {
  const [sid, setSid] = useState<ScenarioId>('strong');
  const [runAll, setRunAll] = useState(false);
  const [version, setVersion] = useState(0);
  const cache = useRef(new Map<string, RepResult[]>());
  const scenario = SCENARIOS.find((s) => s.id === sid)!;

  // One repetition per effect run, selected scenario first; yields to the browser in between.
  useEffect(() => {
    const queue: [ScenarioId, number][] = scenario.conditions.map((_, ci) => [sid, ci]);
    if (runAll) SCENARIOS.forEach((s) => s.conditions.forEach((_, ci) => queue.push([s.id, ci])));
    const next = queue.find(([s, ci]) => (cache.current.get(key(s, ci))?.length ?? 0) < N_REP);
    if (!next) return;
    const t = setTimeout(() => {
      const [s, ci] = next;
      const sc = SCENARIOS.find((x) => x.id === s)!;
      const arr = cache.current.get(key(s, ci)) ?? [];
      arr.push(runRep(sc.conditions[ci], arr.length, N_SURR));
      cache.current.set(key(s, ci), arr);
      setVersion((v) => v + 1);
    }, 0);
    return () => clearTimeout(t);
  }, [sid, runAll, version, scenario]);

  const reps = scenario.conditions.map((_, ci) => cache.current.get(key(sid, ci)) ?? []);
  const done = reps.every((r) => r.length >= N_REP);
  const nDone = Math.min(...reps.map((r) => r.length));
  const allConds = SCENARIOS.flatMap((s) => s.conditions.map((c, ci) => ({ s, c, ci })));
  const allDone = allConds.filter(({ s, ci }) => (cache.current.get(key(s.id, ci))?.length ?? 0) >= N_REP).length;

  const summaries = useMemo(
    () => reps.map((r) => (r.length ? Object.fromEntries(PAC_ESTIMATORS.map((e) => [e, summarize(r, e)])) : null)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version, sid],
  );
  const two = scenario.conditions.length === 2;

  return (
    <div>
      <div className="demo-controls" style={{ alignItems: 'end' }}>
        <label className="demo-slider">
          <span style={{ fontSize: '0.85rem', fontWeight: 600 }}>Scenario</span>
          <select value={sid} onChange={(e) => setSid(e.target.value as ScenarioId)} style={{ width: '100%', font: 'inherit', fontSize: '0.9rem', padding: '0.25rem' }}>
            {SCENARIOS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
        <div className="demo-note" aria-live="polite">
          {done ? `${N_REP} simulated recordings` : `computing: ${nDone} / ${N_REP} recordings…`}
          {two && ' per condition'}, {N_SURR} surrogates each
        </div>
      </div>
      <p className="demo-note" style={{ marginTop: '0.5rem' }}>
        {scenario.conditions.map((c, ci) => (
          <span key={ci} style={{ marginRight: '1rem' }}>
            {two && <span style={{ color: COND_COLORS[ci] }}>● </span>}
            {c.label}
          </span>
        ))}
        {scenario.coupled ? '(true coupling present)' : '(no coupling: every detection is a false positive)'}
      </p>
      <ZStrip reps={reps} labels={scenario.conditions.map((c) => c.label)} />
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th style={{ textAlign: 'left' }}>Estimator</th>
              {scenario.conditions.map((c, ci) => (
                <th key={ci} colSpan={2} style={{ color: two ? COND_COLORS[ci] : undefined }}>
                  {two ? c.label.split(':')[0] : 'Value, mean ± SD'}
                  {two ? ': mean ± SD' : ''}
                </th>
              ))}
              {two && <th>B / A</th>}
              {scenario.conditions.map((_, ci) => (
                <th key={`d${ci}`}>{two ? `${'AB'[ci]}: ` : ''}p &lt; 0.05</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {PAC_ESTIMATORS.map((e) => (
              <tr key={e}>
                <td>{PAC_LABELS[e]}</td>
                {summaries.map((s, ci) => (
                  <td key={ci} colSpan={2} style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', whiteSpace: 'nowrap' }}>
                    {s ? `${s[e].mean.toPrecision(2)} ± ${s[e].sd.toPrecision(1)}` : '…'}
                  </td>
                ))}
                {two && (
                  <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>
                    {summaries[0] && summaries[1] ? `${fmt(summaries[1][e].mean / summaries[0][e].mean, 2)}×` : '…'}
                  </td>
                )}
                {summaries.map((s, ci) => (
                  <td key={`d${ci}`} style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', color: !scenario.coupled && s && s[e].detected > 0.1 ? 'var(--c-pitfall)' : undefined }}>
                    {s ? `${Math.round(s[e].detected * 100)}%` : '…'}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-controls">
        <Checkbox label="Also compute every other scenario (about 15 s) for the overview below" checked={runAll} onChange={setRunAll} />
      </div>
      {runAll && (
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th style={{ textAlign: 'left' }}>% of recordings with p &lt; 0.05 ({allDone} / {allConds.length} done)</th>
                {PAC_ESTIMATORS.map((e) => (
                  <th key={e}>{SHORT[e]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {allConds.map(({ s, c, ci }) => {
                const r = cache.current.get(key(s.id, ci)) ?? [];
                const ok = r.length >= N_REP;
                return (
                  <tr key={key(s.id, ci)}>
                    <td>
                      {s.label}
                      {s.conditions.length > 1 ? `, ${c.label.split(':')[0]}` : ''}
                      {!s.coupled && ' (false positives)'}
                    </td>
                    {PAC_ESTIMATORS.map((e) => {
                      const d = ok ? summarize(r, e).detected : NaN;
                      return (
                        <td key={e} style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', color: !s.coupled && d > 0.1 ? 'var(--c-pitfall)' : undefined }}>
                          {ok ? `${Math.round(d * 100)}%` : '…'}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <CodeBlock code={arenaCode(scenario, N_REP, N_SURR)} title="Python (MNE filters, numpy estimators): the same recordings and tests" note="The printed summaries match the table for the selected scenario." />
    </div>
  );
}
