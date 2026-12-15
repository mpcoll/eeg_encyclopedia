/**
 * fdr-bonferroni: the four corrections drawn as lines on the sorted p-values of one simulated
 * experiment (m z-tests, k with a true effect). Bonferroni is a flat line, Holm steps down from it,
 * Benjamini–Hochberg is the rising line rank × α/m and declares everything up to the last p-value under
 * it, Benjamini–Yekutieli the same under a lower line. A table gives the familywise error rate, false
 * discovery rate and power of each over many experiments. Computation in src/lib/dsp/fdrToy.ts.
 */
import { useMemo, useState } from 'react';
import { errorRates, experiment, harmonic, outcome, PROCEDURES, rankThreshold, type Procedure } from '../../../lib/dsp/fdrToy';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider, px } from '../ui';
import { fbStepUpCode } from './code/statsPy';
import { useDebounced } from './statsShared';

const ALPHA = 0.05;
const N_EXP = 1000;
const LOG_MIN = -7;
const COL_TRUE = 'var(--accent)';
const COL_FALSE = 'var(--c-pitfall)';
const COL_NULL = 'var(--text-muted)';
type Shown = Exclude<Procedure, 'none'>;
const LABEL: Record<Procedure, string> = {
  none: 'uncorrected',
  bonferroni: 'Bonferroni',
  holm: 'Holm',
  fdr_bh: 'Benjamini–Hochberg',
  fdr_by: 'Benjamini–Yekutieli',
};
const LINE: Record<Shown, string> = { bonferroni: 'α/m', holm: 'α/(m − rank + 1)', fdr_bh: 'rank × α/m', fdr_by: 'rank × α/(m Σ1/i)' };
const pct = (v: number) => (Number.isFinite(v) ? `${(100 * v).toFixed(1)}%` : '–');
const pTick = (e: number) => (e === 0 ? '1' : e >= -2 ? String(10 ** e) : `10${String(e).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)])}`);

export default function FBStepUp() {
  const [proc, setProc] = useState<Shown>('fdr_bh');
  const [m, setM] = useState(100);
  const [kRaw, setK] = useState(20);
  const [delta, setDelta] = useState(3);
  const [seed, setSeed] = useState(1);
  const k = Math.min(kRaw, m);
  const fam = useMemo(() => ({ m, k, delta }), [m, k, delta]);
  const famD = useDebounced(fam);

  const exp = useMemo(() => {
    const e = experiment(fam, seed);
    const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => e.p[a] - e.p[b] || a - b);
    const out = Object.fromEntries(PROCEDURES.map((q) => [q, outcome(e.p, e.isTrue, q, ALPHA)])) as Record<Procedure, { R: number; V: number }>;
    const { R } = out[proc];
    // A point is declared when its rank is within the first R (every procedure declares the R smallest p-values).
    const pts = order.map((i, r) => ({ p: e.p[i], isTrue: e.isTrue[i] === 1, declared: r < R }));
    const above = pts.filter((pt, r) => pt.declared && pt.p > rankThreshold(proc, r + 1, m, ALPHA)).length;
    return { pts, out, above };
  }, [fam, seed, proc, m]);
  const rates = useMemo(() => errorRates(famD, N_EXP, ALPHA, 1000), [famD]);

  // ---- the rank plot
  const W = 640;
  const H = 300;
  const mg = { top: 14, right: 16, bottom: 42, left: 52 };
  const sx = (r: number) => px(mg.left + ((r - 0.5) / m) * (W - mg.left - mg.right));
  const sy = (p: number) => {
    const e = Math.max(LOG_MIN, Math.log10(Math.max(p, 1e-300)));
    return px(mg.top + (e / LOG_MIN) * (H - mg.top - mg.bottom));
  };
  const ranks = Array.from({ length: m }, (_, i) => i + 1);
  const path = (q: Procedure) => ranks.map((r, i) => `${i ? 'L' : 'M'}${sx(r - (i === 0 ? 0.5 : 0)).toFixed(1)},${sy(rankThreshold(q, r, m, ALPHA)).toFixed(1)}`).join('') + `L${sx(m + 0.5).toFixed(1)},${sy(rankThreshold(q, m, m, ALPHA)).toFixed(1)}`;
  const R = exp.out[proc].R;
  const V = exp.out[proc].V;
  const rad = m <= 100 ? 3.2 : m <= 250 ? 2.4 : 1.8;
  const xt = [1, ...[0.25, 0.5, 0.75, 1].map((f) => Math.round(f * m))].filter((v, i, a) => a.indexOf(v) === i);
  const cm = harmonic(m);
  const below = exp.pts.filter((pt) => pt.p < 10 ** LOG_MIN).length;

  const how: Record<Shown, string> = {
    bonferroni: `Bonferroni compares every p-value with the same line, α/m = ${(ALPHA / m).toPrecision(2)}, and declares those below it.`,
    holm: 'Holm walks up from the smallest p-value, each against its own line, α/(m − rank + 1), and stops at the first one above it: everything before that point is declared.',
    fdr_bh: 'Benjamini–Hochberg finds the last p-value under its line, rank × α/m, and declares it and every smaller one, even those that lie above the line.',
    fdr_by: `Benjamini–Yekutieli does the same as Benjamini–Hochberg under a line ${cm.toFixed(2)} times lower (the sum of 1/i for i up to ${m}).`,
  };

  return (
    <div>
      <div className="demo-controls">
        <Segmented<Shown>
          label="Correction"
          value={proc}
          onChange={setProc}
          options={[
            { value: 'bonferroni', label: 'Bonferroni' },
            { value: 'holm', label: 'Holm' },
            { value: 'fdr_bh', label: 'BH (FDR)' },
            { value: 'fdr_by', label: 'BY (FDR)' },
          ]}
        />
        <div>
          <div className="demo-sub">Data</div>
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            New experiment
          </button>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Number of tests" value={m} min={10} max={500} step={10} onChange={setM} />
        <Slider label="Tests with a true effect" value={k} min={0} max={m} step={1} onChange={setK} />
        <Slider label="True effect size (z)" value={delta} min={0} max={5} step={0.1} format={(v) => v.toFixed(1)} onChange={setDelta} />
      </div>

      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`The ${m} p-values of one simulated experiment sorted from smallest to largest, on a log scale, with the threshold line of ${LABEL[proc]}. ${R} are declared significant, ${V} of them null.`}>
        {R > 0 && <rect x={sx(0.5)} y={mg.top} width={sx(R + 0.5) - sx(0.5)} height={H - mg.top - mg.bottom} fill="var(--accent)" opacity={0.1} />}
        {Array.from({ length: -LOG_MIN + 1 }, (_, i) => -i).map((e) => (
          <g key={e}>
            <line x1={mg.left} x2={W - mg.right} y1={sy(10 ** e)} y2={sy(10 ** e)} className="grid" />
            <text x={mg.left - 6} y={sy(10 ** e) + 4} className="tick" textAnchor="end">
              {pTick(e)}
            </text>
          </g>
        ))}
        {xt.map((r) => (
          <text key={r} x={sx(r)} y={H - mg.bottom + 16} className="tick" textAnchor="middle">
            {r}
          </text>
        ))}
        <line x1={mg.left} x2={W - mg.right} y1={H - mg.bottom} y2={H - mg.bottom} className="axis" />
        {(['bonferroni', 'holm', 'fdr_bh', 'fdr_by'] as Shown[])
          .filter((q) => q !== proc)
          .map((q) => (
            <path key={q} d={path(q)} fill="none" stroke="var(--text-muted)" strokeWidth={1} strokeDasharray="2 3" opacity={0.6} />
          ))}
        <path d={path('none')} fill="none" stroke="var(--text-muted)" strokeWidth={1.2} strokeDasharray="6 4" />
        <text x={W - mg.right - 4} y={sy(ALPHA) - 5} className="tick" textAnchor="end">
          α = {ALPHA}, uncorrected
        </text>
        <path d={path(proc)} fill="none" stroke="var(--fig-ink)" strokeWidth={2} />
        {exp.pts.map((pt, r) => {
          const color = pt.isTrue ? COL_TRUE : pt.declared ? COL_FALSE : COL_NULL;
          return <circle key={r} cx={sx(r + 1)} cy={sy(pt.p)} r={rad} fill={pt.declared ? color : 'var(--bg-elev)'} stroke={color} strokeWidth={1.2} />;
        })}
        {R > 0 &&
          (() => {
            // Right of the shaded ranks, or inside them when it would run past the plot's edge.
            const x = sx(R + 0.5);
            const inside = x + 4 + `${R} declared`.length * 6.2 > W - mg.right;
            return (
              <text x={inside ? x - 4 : x + 4} y={mg.top + 11} className="tick" textAnchor={inside ? 'end' : 'start'}>
                {R} declared
              </text>
            );
          })()}
        <text x={(mg.left + W - mg.right) / 2} y={H - 6} className="label" textAnchor="middle">
          Rank of the p-value (smallest first)
        </text>
        <text transform={`translate(13 ${(mg.top + H - mg.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          p-value
        </text>
      </svg>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--fig-ink)' }}>
          {LABEL[proc]}: {LINE[proc]}
        </span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>the other corrections (dotted) and α (dashed)</span>
      </div>
      <p className="demo-note">
        Each circle is one test: <b style={{ color: COL_TRUE }}>true effect</b> or null (grey), filled when declared significant; a filled{' '}
        <b style={{ color: COL_FALSE }}>red</b> circle is a false discovery. The shaded ranks are declared.{below > 0 ? ` ${below} p-values below 10⁻⁷ are drawn on the bottom line.` : ''}
      </p>
      <p className="demo-note">
        {how[proc]}
        {proc === 'fdr_bh' && exp.above > 0 ? ` Here ${exp.above} declared p-value${exp.above === 1 ? ' lies' : 's lie'} above the line.` : ''}
      </p>

      <div className="demo-readout">
        <span>
          Declared: <b>{R}</b> of {m}
        </span>
        <span>
          False discoveries: <b>{V}</b>
          {R > 0 ? ` (${pct(V / R)} of those declared)` : ''}
        </span>
        <span>
          True effects found: <b>{R - V}</b> of {k}
        </span>
      </div>

      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Over {N_EXP} experiments</th>
              <th title="Share of experiments with at least one false discovery">familywise error</th>
              <th title="Mean share of false discoveries among the declared tests (0 when nothing is declared)">false discovery rate</th>
              <th title="Mean share of the true effects that are declared">power</th>
            </tr>
          </thead>
          <tbody>
            {PROCEDURES.map((q) => {
              const r = rates[q];
              return (
                <tr key={q} style={q === proc ? { fontWeight: 600 } : undefined}>
                  <td>{LABEL[q]}</td>
                  <td>{pct(r.fwer)}</td>
                  <td>{pct(r.fdr)}</td>
                  <td>{k > 0 ? pct(r.power) : '–'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Benjamini–Hochberg keeps the false discovery rate at about α × (m − k)/m = {pct((ALPHA * (m - famD.k)) / m)} for independent tests, whatever the effects; with no true effect every
        discovery is false and its familywise error rate is α too.
      </p>
      <CodeBlock title="The same simulation with statsmodels" code={fbStepUpCode({ m, k, delta, alpha: ALPHA })} />
    </div>
  );
}
