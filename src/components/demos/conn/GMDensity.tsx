/**
 * Real data: eyes closed vs eyes open, per participant. With one absolute threshold the two
 * conditions give graphs of different density, and the graph metrics differ mostly because of it;
 * at a fixed density the comparison changes.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadGmEegbci, type GmData, type GmMeasure } from '../../../lib/data/gmEegbci';
import { averageClustering, nEdges, nPairs, pathStats, thresholdAbsolute, thresholdDensity, randomGraph } from '../../../lib/dsp/graph';
import { rng } from '../../../lib/dsp/random';
import { tTestRel } from '../../../lib/dsp/stats';
import { meanSe } from './gmShared';
import { densityCode } from './code/graphMetrics';

type Mode = 'absolute' | 'density';
type Metric = 'density' | 'C' | 'E';
const METRIC_LABEL: Record<Metric, string> = { density: 'Density', C: 'Clustering C', E: 'Global efficiency' };
const DENS_GRID = Array.from({ length: 25 }, (_, i) => 0.02 * (i + 1));

function metrics(W: Float64Array, n: number, mode: Mode, value: number) {
  const A = mode === 'density' ? thresholdDensity(W, n, value) : thresholdAbsolute(W, n, value);
  const d = nEdges(A, n) / nPairs(n);
  return { density: d, C: averageClustering(A, n), E: pathStats(A, n).efficiency };
}

export default function GMDensity() {
  const [data, setData] = useState<GmData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadGmEegbci().then(setData, (e) => setError(String(e)));
  }, []);
  const [measure, setMeasure] = useState<GmMeasure>('coh');
  const [mode, setMode] = useState<Mode>('absolute');
  const [thr, setThr] = useState(0.5);
  const [dens, setDens] = useState(0.15);
  const [metric, setMetric] = useState<Metric>('C');
  const value = mode === 'absolute' ? thr : dens;

  const per = useMemo(() => {
    if (!data) return null;
    const n = data.n;
    const out = { open: [] as ReturnType<typeof metrics>[], closed: [] as ReturnType<typeof metrics>[] };
    for (const c of ['open', 'closed'] as const) for (const W of data.matrices[c][measure]) out[c].push(metrics(W, n, mode, value));
    return out;
  }, [data, measure, mode, value]);

  // Group-mean metric as a function of density, for both conditions and for random graphs.
  const curves = useMemo(() => {
    if (!data) return null;
    const n = data.n;
    const r = rng(5);
    const cur = { open: [] as number[], closed: [] as number[], random: [] as number[] };
    for (const d of DENS_GRID) {
      for (const c of ['open', 'closed'] as const) {
        let s = 0;
        for (const W of data.matrices[c][measure]) s += metrics(W, n, 'density', d)[metric === 'density' ? 'C' : metric];
        cur[c].push(s / data.matrices[c][measure].length);
      }
      let s = 0;
      for (let k = 0; k < 5; k++) {
        const A = randomGraph(n, Math.round(d * nPairs(n)), r);
        s += metric === 'E' ? pathStats(A, n).efficiency : averageClustering(A, n);
      }
      cur.random.push(s / 5);
    }
    return cur;
  }, [data, measure, metric]);

  const controls = (
    <div className="demo-controls">
      <Segmented<GmMeasure>
        label="Connectivity measure"
        options={[
          { value: 'coh', label: 'Coherence' },
          { value: 'wpli', label: 'wPLI' },
        ]}
        value={measure}
        onChange={setMeasure}
      />
      <Segmented<Mode>
        label="Same for both conditions"
        options={[
          { value: 'absolute', label: 'Absolute threshold' },
          { value: 'density', label: 'Density' },
        ]}
        value={mode}
        onChange={setMode}
      />
      {mode === 'absolute' ? (
        <Slider label="Keep edges with weight ≥" value={thr} min={0.2} max={0.8} step={0.01} format={(v) => v.toFixed(2)} onChange={setThr} />
      ) : (
        <Slider label="Density" value={dens} min={0.04} max={0.4} step={0.01} format={(v) => `${Math.round(v * 100)}%`} onChange={setDens} />
      )}
      <Segmented<Metric>
        label="Show"
        options={[
          { value: 'C', label: 'Clustering' },
          { value: 'E', label: 'Efficiency' },
          { value: 'density', label: 'Density' },
        ]}
        value={metric}
        onChange={setMetric}
      />
    </div>
  );
  const code = <CodeBlock title="mne-connectivity, networkx and SciPy" code={densityCode({ measure, mode, value })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !per || !curves)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the connectivity matrices…</p>
        {code}
      </div>
    );

  const O = 'var(--fig-neg)';
  const Cc = 'var(--fig-pos)';
  const get = (c: 'open' | 'closed', k: Metric) => per[c].map((r) => r[k]);
  const tt = (k: Metric) => tTestRel(get('closed', k), get('open', k));
  const pTxt = (p: number) => (p < 0.001 ? '< .001' : `= ${fmt(p, 2)}`);
  const msO = (k: Metric) => meanSe(get('open', k));
  const msC = (k: Metric) => meanSe(get('closed', k));
  const showMetric: Metric = metric;

  // Paired dot plot of the chosen metric
  const W = 400;
  const H = 230;
  const m = { top: 16, right: 16, bottom: 30, left: 50 };
  const a = get('open', showMetric);
  const b = get('closed', showMetric);
  const all = [...a, ...b];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const pad = (hi - lo) * 0.1 || 0.05;
  lo -= pad;
  hi += pad;
  const sy = (v: number) => m.top + ((hi - v) / (hi - lo)) * (H - m.top - m.bottom);
  const xA = m.left + (W - m.left - m.right) * 0.28;
  const xB = m.left + (W - m.left - m.right) * 0.72;
  const ticks = niceTicks(lo, hi, 4).filter((v) => v >= lo && v <= hi);

  // Operating points on the density curve plot (the condition means at the current setting)
  const dots =
    showMetric === 'density'
      ? []
      : [
          { x: msO('density').mean, y: msO(showMetric).mean, color: O },
          { x: msC('density').mean, y: msC(showMetric).mean, color: Cc },
        ];

  return (
    <div>
      {controls}
      <div className="demo-grid-2" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '0.8rem', marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">{METRIC_LABEL[showMetric]}, each line one participant</div>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${METRIC_LABEL[showMetric]} with eyes open and eyes closed for 20 participants`}>
            {ticks.map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
                  {fmt(v, 2)}
                </text>
              </g>
            ))}
            {a.map((v, i) => (
              <line key={i} x1={xA} x2={xB} y1={sy(v)} y2={sy(b[i])} stroke="var(--text-muted)" strokeOpacity={0.5} />
            ))}
            {a.map((v, i) => (
              <circle key={`a${i}`} cx={xA} cy={sy(v)} r={3.2} fill={O} />
            ))}
            {b.map((v, i) => (
              <circle key={`b${i}`} cx={xB} cy={sy(v)} r={3.2} fill={Cc} />
            ))}
            <text x={xA} y={H - 8} textAnchor="middle" className="label">
              eyes open
            </text>
            <text x={xB} y={H - 8} textAnchor="middle" className="label">
              eyes closed
            </text>
          </svg>
        </div>
        <div>
          <div className="demo-panel-title">
            {showMetric === 'density' ? 'Clustering' : METRIC_LABEL[showMetric]} vs density (group mean; dots: the two conditions at the current setting)
          </div>
          <LinePlot
            x={DENS_GRID}
            width={400}
            height={230}
            xLabel="Density"
            yDomain={[0, 1]}
            series={[
              { y: curves.open, color: O },
              { y: curves.closed, color: Cc },
              { y: curves.random, color: 'var(--text-muted)', dashed: true },
            ]}
            dots={dots}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: O }}>eyes open</span>
            <span style={{ ['--sw' as string]: Cc }}>eyes closed</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>random graphs</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        {(['density', 'C', 'E'] as Metric[]).map((k) => {
          const t = tt(k);
          return (
            <span key={k}>
              {k === 'C' ? 'clustering C' : METRIC_LABEL[k].toLowerCase()}: open <b>{fmt(msO(k).mean, 3)}</b>, closed <b>{fmt(msC(k).mean, 3)}</b>, t(19) = <b>{fmt(t.t, 2)}</b>, p <b>{pTxt(t.p)}</b>
            </span>
          );
        })}
      </div>
      <p className="demo-note">
        Each participant’s own alpha {measure === 'coh' ? 'coherence' : 'wPLI'} matrix (30 two-second epochs per condition) is thresholded the same way in both
        conditions; paired t-tests across the 20 participants, uncorrected. Global efficiency counts unreachable pairs as 0, so it stays defined when a
        sparse graph falls apart. The random graphs have the same number of nodes and edges (5 per density).
      </p>
      {code}
    </div>
  );
}
