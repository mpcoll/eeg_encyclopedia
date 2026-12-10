/**
 * Real data: a processing multiverse on the ERP CORE participant averages, after Clayson et al.
 * (2021). Low-pass filter × reference × baseline × channel × window × measure, all on the
 * authors' already-processed averages; specification curve of the resulting effect sizes.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreAverages, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { rng } from '../../../lib/dsp/random';
import { tCrit } from '../../../lib/dsp/stats';
import { computeMultiverse, isLateralized, paradigmForks, processedWave, sameSpec, signFlipNull, type Forks, type Spec } from './poMultiverse';
import { multiverseCode } from './code/pipelineOrder';

const PARADIGMS: { value: ErpcoreParadigm; label: string }[] = [
  { value: 'ern', label: 'ERN' },
  { value: 'p3', label: 'P3' },
  { value: 'n400', label: 'N400' },
  { value: 'n170', label: 'N170' },
  { value: 'mmn', label: 'MMN' },
  { value: 'n2pc', label: 'N2pc' },
  { value: 'lrp', label: 'LRP' },
];
const PY_NAME: Record<ErpcoreParadigm, 'N170' | 'MMN' | 'N2pc' | 'N400' | 'P3' | 'LRP' | 'ERN'> = {
  n170: 'N170',
  mmn: 'MMN',
  n2pc: 'N2pc',
  n400: 'N400',
  p3: 'P3',
  lrp: 'LRP',
  ern: 'ERN',
};
const N_PERM = 300;
const num = (v: number, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);

type Metric = 'dz' | 'uv';
type Pick = 'authors' | 'max' | 'min' | 'median';
type ForkKey = keyof Forks;
const FORK_ROWS: { key: ForkKey; title: string }[] = [
  { key: 'lp', title: 'Low-pass' },
  { key: 'ref', title: 'Reference' },
  { key: 'base', title: 'Baseline' },
  { key: 'elec', title: 'Channel' },
  { key: 'win', title: 'Window' },
  { key: 'measure', title: 'Measure' },
];

function optionIndex(forks: Forks, key: ForkKey, spec: Spec): number {
  const opts = forks[key] as { value: unknown }[];
  const v = spec[key];
  return opts.findIndex((o) => JSON.stringify(o.value) === JSON.stringify(v));
}

/** Specification curve: sorted effects (top) and which option each pipeline used (bottom). */
function SpecCurve(props: {
  values: number[];
  sig: boolean[];
  order: number[];
  forks: Forks;
  specs: Spec[];
  highlight: number;
  authors: number;
  yLabel: string;
  threshold: number | null;
}) {
  const { values, sig, order, forks, specs, highlight, authors, yLabel, threshold } = props;
  const W = 640;
  const m = { left: 150, right: 12, top: 12 };
  const topH = 170;
  const rowH = 11;
  const rows = FORK_ROWS.flatMap((r) => (forks[r.key] as { label: string }[]).map((o, i) => ({ key: r.key, i, label: o.label, first: i === 0, title: r.title })));
  const gap = 18;
  const H = m.top + topH + gap + rows.length * rowH + FORK_ROWS.length * 4 + 8;
  const n = order.length;
  const sx = linearScale([-0.5, n - 0.5], [m.left, W - m.right]);
  const lo = Math.min(0, ...values);
  const hi = Math.max(0, ...values);
  const pad = (hi - lo) * 0.08 || 1;
  const sy = linearScale([lo - pad, hi + pad], [m.top + topH, m.top]);
  const yt = niceTicks(lo - pad, hi + pad, 4);
  const rank = new Array<number>(n);
  order.forEach((k, r) => (rank[k] = r));
  let yRow = m.top + topH + gap;
  let lastKey = '';
  const rowY: number[] = [];
  for (const r of rows) {
    if (r.key !== lastKey && lastKey) yRow += 4;
    rowY.push(yRow);
    yRow += rowH;
    lastKey = r.key;
  }
  const bw = Math.max(0.6, (W - m.left - m.right) / n);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Specification curve of the multiverse">
      {yt.map((v) => (
        <g key={v}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} className="axis" />
      {threshold !== null &&
        [threshold, -threshold].map((t) => <line key={t} x1={m.left} x2={W - m.right} y1={sy(t)} y2={sy(t)} stroke="var(--text-muted)" strokeDasharray="3 3" />)}
      <text transform={`translate(${m.left - 40} ${m.top + topH / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
      <path
        d={order.map((k, r) => `M${sx(r).toFixed(1)},${sy(values[k]).toFixed(1)}h0.01`).join('')}
        stroke="var(--accent)"
        strokeWidth={3}
        strokeLinecap="round"
        opacity={0.75}
      />
      <path
        d={order.filter((k) => !sig[k]).map((k) => `M${sx(rank[k]).toFixed(1)},${sy(values[k]).toFixed(1)}h0.01`).join('')}
        stroke="var(--c-pitfall)"
        strokeWidth={3}
        strokeLinecap="round"
      />
      <circle cx={sx(rank[authors])} cy={sy(values[authors])} r={5.5} fill="none" stroke="var(--text)" strokeWidth={2} />
      {highlight !== authors && <circle cx={sx(rank[highlight])} cy={sy(values[highlight])} r={5.5} fill="none" stroke="var(--c-decide)" strokeWidth={2} />}
      {rows.map((r, j) => (
        <g key={`${r.key}${r.i}`}>
          {r.first && (
            <text x={4} y={rowY[j] + rowH - 2} className="tick" style={{ fontWeight: 700, fill: 'var(--text)' }}>{r.title}</text>
          )}
          <text x={m.left - 6} y={rowY[j] + rowH - 2} className="tick" textAnchor="end" style={{ fontSize: 9 }}>
            {r.label.replace(' (authors)', ' *').slice(0, 22)}
          </text>
          <line x1={m.left} x2={W - m.right} y1={rowY[j] + rowH / 2} y2={rowY[j] + rowH / 2} className="grid" />
          <path
            d={specs
              .map((sp, k) => (optionIndex(props.forks, r.key, sp) === r.i ? `M${(sx(rank[k]) - bw / 2).toFixed(1)},${(rowY[j] + 2).toFixed(1)}h${bw.toFixed(2)}v${rowH - 4}h${(-bw).toFixed(2)}z` : ''))
              .join('')}
            fill="var(--text-muted)"
            opacity={0.8}
          />
        </g>
      ))}
      <line x1={sx(rank[authors])} x2={sx(rank[authors])} y1={m.top + topH + gap - 4} y2={H - 4} stroke="var(--text)" strokeWidth={1} opacity={0.6} />
      {highlight !== authors && (
        <line x1={sx(rank[highlight])} x2={sx(rank[highlight])} y1={m.top + topH + gap - 4} y2={H - 4} stroke="var(--c-decide)" strokeWidth={1} opacity={0.8} />
      )}
    </svg>
  );
}

export default function POMultiverse() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [paradigm, setParadigm] = useState<ErpcoreParadigm>('ern');
  const [data, setData] = useState<Record<string, ErpcoreAverages>>({});
  const [error, setError] = useState<string | null>(null);
  const [metric, setMetric] = useState<Metric>('dz');
  const [pick, setPick] = useState<Pick>('authors');
  useEffect(() => {
    if (!ready || data[paradigm]) return;
    loadErpcoreAverages(paradigm).then(
      (d) => setData((prev) => ({ ...prev, [paradigm]: d })),
      (e) => setError(String(e)),
    );
  }, [ready, paradigm, data]);
  const avg = data[paradigm];

  const mv = useMemo(() => {
    if (!avg) return null;
    const forks = paradigmForks(paradigm, avg);
    const res = computeMultiverse(avg, paradigm, forks);
    const authors = res.specs.findIndex((s) =>
      sameSpec(s, { lp: null, ref: 'orig', base: forks.base[0].value, elec: forks.elec[0].value, win: forks.win[0].value, measure: 'mean' }),
    );
    const nullRes = signFlipNull(res, N_PERM, rng(2021));
    return { forks, res, authors, nullRes };
  }, [avg, paradigm]);

  const view = useMemo(() => {
    if (!mv) return null;
    const { res } = mv;
    const values = res.stats.map((s) => (metric === 'dz' ? s.dz : s.mean));
    const order = values.map((_, k) => k).sort((a, b) => values[a] - values[b]);
    const sig = res.stats.map((s) => s.p < 0.05);
    const byPick: Record<Pick, number> = {
      authors: mv.authors,
      max: order[order.length - 1],
      min: order[0],
      median: order[Math.floor(order.length / 2)],
    };
    // Largest |effect| first for the 'max' pick when effects are negative.
    const neg = res.stats[mv.authors].mean < 0;
    if (neg) {
      byPick.max = order[0];
      byPick.min = order[order.length - 1];
    }
    const nSig = sig.filter(Boolean).length;
    const dzs = res.stats.map((s) => s.dz);
    return { values, order, sig, byPick, nSig, dzMin: Math.min(...dzs), dzMax: Math.max(...dzs) };
  }, [mv, metric]);

  const sel = mv && view ? view.byPick[pick] : 0;
  const waves = useMemo(() => {
    if (!avg || !mv) return null;
    const nS = avg.meta.subjects.length;
    const ga = (spec: Spec) => {
      const out = new Float64Array(avg.meta.n_times);
      for (let s = 0; s < nS; s++) {
        const w = processedWave(avg, paradigm, s, spec);
        for (let i = 0; i < out.length; i++) out[i] += w[i] / nS;
      }
      return Array.from(out);
    };
    return { authors: ga(mv.res.specs[mv.authors]), sel: ga(mv.res.specs[sel]) };
  }, [avg, mv, sel, paradigm]);

  const controls = (
    <div className="demo-controls">
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.8rem 1.5rem' }}>
      <div>
        <div className="demo-sub">Component (ERP CORE)</div>
        <select className="demo-button" value={paradigm} onChange={(e) => setParadigm(e.target.value as ErpcoreParadigm)} aria-label="Component">
          {PARADIGMS.map((p) => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>
      </div>
      <Segmented<Metric>
        label="Effect shown"
        options={[
          { value: 'dz', label: 'dz' },
          { value: 'uv', label: 'µV' },
        ]}
        value={metric}
        onChange={setMetric}
      />
      </div>
      <Segmented<Pick>
        label="Pipeline drawn below"
        options={[
          { value: 'authors', label: 'authors' },
          { value: 'max', label: 'largest' },
          { value: 'median', label: 'median' },
          { value: 'min', label: 'smallest' },
        ]}
        value={pick}
        onChange={setPick}
      />
    </div>
  );
  const code = (
    <CodeBlock
      code={multiverseCode(PY_NAME[paradigm], paradigm)}
      title="MNE-Python: the same multiverse on the authors' epochs (first three participants)"
      note="Downloads about 8 MB per participant from OSF, so it runs the multiverse on the first three participants; the demo uses all included participants. Window and baseline edges snap to the nearest samples, as in ERPLAB and in the demo, and the values printed for those three participants match the demo restricted to them."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!ready || !avg || !mv || !view || !waves)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE averages and computing the pipelines…</p>
        {code}
      </div>
    );

  const st = mv.res.stats;
  const a = st[mv.authors];
  const s = st[sel];
  const spec = mv.res.specs[sel];
  const n = mv.res.n;
  const dzThr = tCrit(n - 1) / Math.sqrt(n);
  const tMs = Array.from(avg.times, (t) => t * 1000);
  const label = (key: ForkKey) => (mv.forks[key] as { label: string }[])[optionIndex(mv.forks, key, spec)].label;
  const allW = [...waves.authors, ...waves.sel];
  const yPad = 1;
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        {mv.res.specs.length} pipelines for the {PARADIGMS.find((p) => p.value === paradigm)!.label}, sorted by effect
      </div>
      <SpecCurve
        values={view.values}
        sig={view.sig}
        order={view.order}
        forks={mv.forks}
        specs={mv.res.specs}
        highlight={sel}
        authors={mv.authors}
        yLabel={metric === 'dz' ? 'dz' : 'µV'}
        threshold={metric === 'dz' ? dzThr : null}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>p &lt; .05</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>p ≥ .05</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>authors’ pipeline (circled)</span>
        {sel !== mv.authors && <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>pipeline drawn below</span>}
        {metric === 'dz' && <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>dashed: |dz| needed for p &lt; .05</span>}
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>Grand-average difference wave</div>
      <LinePlot
        x={tMs}
        height={200}
        xLabel="Time (ms)"
        yLabel="µV"
        yDomain={[Math.floor(Math.min(...allW) - yPad), Math.ceil(Math.max(...allW) + yPad)]}
        spans={[
          { x0: spec.win[0], x1: spec.win[1], color: 'var(--c-decide)' },
          { x0: spec.base[0], x1: spec.base[1], color: 'var(--text-muted)' },
        ]}
        vlines={[{ x: 0, color: 'var(--text-muted)' }]}
        series={[
          { y: waves.authors, color: 'var(--text)', dashed: true },
          { y: waves.sel, color: 'var(--c-decide)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>authors’ pipeline (dashed)</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>drawn pipeline; shaded: its measurement window and its baseline</span>
      </div>
      <div className="demo-readout">
        <span>
          authors’ pipeline: <b>{num(a.mean)}</b> µV, dz <b>{num(a.dz)}</b>
        </span>
        <span>
          drawn pipeline: <b>{num(s.mean)}</b> µV, dz <b>{num(s.dz)}</b>, t({n - 1}) = <b>{num(s.t)}</b>
        </span>
        <span>
          dz across pipelines <b>{num(view.dzMin)}</b> to <b>{num(view.dzMax)}</b>
        </span>
        <span>
          p &lt; .05 in <b>{view.nSig}</b> of {mv.res.specs.length}
        </span>
        <span>
          with no true effect (random sign flips): at least one pipeline p &lt; .05 in <b>{Math.round(mv.nullRes.anySig * 100)}%</b> of {N_PERM} datasets (one pre-registered pipeline: 5%)
        </span>
      </div>
      <p className="demo-note">
        Drawn pipeline: low-pass {label('lp')}; reference {label('ref')}; baseline {label('base')}; {isLateralized(paradigm) ? 'pair' : 'channel'} {label('elec')}; window {label('win')};{' '}
        {label('measure')}. All pipelines start from the authors’ processed averages ({n} participants: ICA-corrected, 0.1 Hz high-pass, epochs with artefacts
        excluded), so the high-pass filter and artefact handling cannot vary here. Each pipeline scores the difference wave ({avg.meta.measurement.difference});
        peaks are taken in the direction of the component.{isLateralized(paradigm) ? ' Contralateral minus ipsilateral cancels the reference, so the reference choice changes nothing for this component.' : ''}{' '}
        Low-pass filters are MNE’s default FIR filters applied to the 1-s averages.
      </p>
      {code}
    </div>
  );
}
