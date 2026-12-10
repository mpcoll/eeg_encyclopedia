/**
 * Delorme (2023), 'EEG is better left alone', measured on the ERP CORE P3 recordings: the percentage
 * of channels with a significant rare-vs-frequent difference after minimal pipelines (high-pass
 * cutoff, reference, baseline). Precomputed for the 40 participants by
 * data/scripts/make_import_inspection_data.py; the browser only plots and summarizes.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { delormeCode } from './code/importInspection';

interface DelormeData {
  cutoffs: (number | null)[];
  refs: ('p9p10' | 'average')[];
  baselines: string[];
  window_s: [number, number];
  n_draw: number;
  n_boot: number;
  subjects: { subject: number; n_rare: number; n_frequent: number; pct: number[][][] }[];
}

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
const cutLabel = (c: number | null) => (c === null ? 'none' : `${c}`);
const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length;
  return m % 2 ? s[(m - 1) / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
};

/** Median across participants, per cutoff, for one reference and baseline. */
export function delormeMedians(d: DelormeData, r: number, b: number): number[] {
  return d.cutoffs.map((_, c) => median(d.subjects.map((s) => s.pct[c][r][b])));
}

export default function IIClassicDelorme() {
  const [data, setData] = useState<DelormeData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch(`${BASE}/data/ii_delorme_erpcore.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`Demo data not found (HTTP ${r.status})`);
        return r.json();
      })
      .then(setData, (e) => setError(String(e?.message ?? e)));
  }, []);
  const [ref, setRef] = useState<'p9p10' | 'average'>('p9p10');
  const [baseline, setBaseline] = useState<'none' | 'pre'>('none');
  const [cIdx, setCIdx] = useState(4);
  const [sIdx, setSIdx] = useState(0);

  const summary = useMemo(() => {
    if (!data) return null;
    const r = data.refs.indexOf(ref);
    const b = baseline === 'none' ? 0 : 1;
    const med = delormeMedians(data, r, b);
    const best = med.indexOf(Math.max(...med));
    const improved = data.subjects.filter((s) => s.pct[cIdx][r][b] > s.pct[0][r][b]).length;
    const ref0 = delormeMedians(data, 0, 0); // P9/P10, no baseline
    return { r, b, med, best, improved, ref0 };
  }, [data, ref, baseline, cIdx]);

  const controls = (
    <div className="demo-controls">
      <Slider label="High-pass cutoff" value={cIdx} min={0} max={6} step={1} format={(i) => (data ? (i === 0 ? 'none' : `${data.cutoffs[i]} Hz`) : '')} onChange={setCIdx} />
      <Segmented
        label="Reference"
        options={[
          { value: 'p9p10', label: 'P9/P10' },
          { value: 'average', label: 'Average' },
        ]}
        value={ref}
        onChange={setRef}
      />
      <Segmented
        label="Baseline"
        options={[
          { value: 'none', label: 'None' },
          { value: 'pre', label: '−200 to 0 ms' },
        ]}
        value={baseline}
        onChange={setBaseline}
      />
      <Slider label="Participant" value={sIdx} min={0} max={data ? data.subjects.length - 1 : 0} step={1} format={(i) => (data ? `${data.subjects[i].subject}` : '–')} onChange={setSIdx} />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !summary)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading…</p>
      </div>
    );
  const { r, b, med, best, improved, ref0 } = summary;
  const subj = data.subjects[sIdx];
  // plot geometry
  const Wd = 640;
  const Ht = 300;
  const m = { top: 14, right: 16, bottom: 44, left: 52 };
  const n = data.cutoffs.length;
  const sx = (i: number) => m.left + ((i + 0.5) / n) * (Wd - m.left - m.right);
  const sy = (v: number) => m.top + (1 - v / 100) * (Ht - m.top - m.bottom);
  const line = (v: number[]) => v.map((y, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)} ${sy(y).toFixed(1)}`).join('');
  const code = (
    <CodeBlock
      code={delormeCode({ subject: subj.subject, cutoff: data.cutoffs[cIdx], ref, baseline: baseline === 'pre', window: data.window_s })}
      note="Downloads this participant’s raw ERP CORE recording from OSF (about 50 MB) and prints the value plotted for them at the selected cutoff."
    />
  );
  const fmt1 = (v: number) => v.toFixed(1);
  return (
    <div>
      {controls}
      <svg className="demo-plot" viewBox={`0 0 ${Wd} ${Ht}`} role="img" aria-label="Percentage of significant channels by high-pass cutoff">
        <rect x={sx(cIdx) - (Wd - m.left - m.right) / n / 2} y={m.top} width={(Wd - m.left - m.right) / n} height={Ht - m.top - m.bottom} fill="var(--c-decide)" opacity={0.08} />
        {[0, 20, 40, 60, 80, 100].map((v) => (
          <g key={v}>
            <line x1={m.left} x2={Wd - m.right} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray={v ? '2 3' : undefined} />
            <text x={m.left - 6} y={sy(v) + 4} textAnchor="end" className="tick">
              {v}
            </text>
          </g>
        ))}
        {data.subjects.map((s, k) => (
          <path key={s.subject} d={line(data.cutoffs.map((_, c) => s.pct[c][r][b]))} fill="none" stroke="var(--text-muted)" strokeWidth={0.6} opacity={k === sIdx ? 0 : 0.45} />
        ))}
        <path d={line(data.cutoffs.map((_, c) => subj.pct[c][r][b]))} fill="none" stroke="var(--accent)" strokeWidth={1.6} />
        <path d={line(med)} fill="none" stroke="var(--text)" strokeWidth={2.4} />
        {med.map((v, i) => (
          <circle key={i} cx={sx(i)} cy={sy(v)} r={3.5} fill="var(--text)" />
        ))}
        {data.cutoffs.map((c, i) => (
          <text key={i} x={sx(i)} y={Ht - m.bottom + 16} textAnchor="middle" className="tick">
            {cutLabel(c)}
          </text>
        ))}
        <text x={(m.left + Wd - m.right) / 2} y={Ht - 6} textAnchor="middle" className="label">
          High-pass cutoff (Hz)
        </text>
        <text x={14} y={(m.top + Ht - m.bottom) / 2} textAnchor="middle" className="label" transform={`rotate(-90 14 ${(m.top + Ht - m.bottom) / 2})`}>
          Significant channels (%)
        </text>
      </svg>
      <div className="demo-readout">
        <span>
          median of {data.subjects.length} participants: <b>{fmt1(med[0])}%</b> without filter, <b>{fmt1(med[cIdx])}%</b> at {cIdx === 0 ? 'no filter' : `${data.cutoffs[cIdx]} Hz`}{' '}
          (highest: {fmt1(med[best])}% at {best === 0 ? 'no filter' : `${data.cutoffs[best]} Hz`})
        </span>
        {cIdx > 0 && (
          <span>
            participants with more significant channels than without filter: <b>{improved}</b> of {data.subjects.length}
          </span>
        )}
        {(r !== 0 || b !== 0) && (
          <span>
            vs P9/P10 reference and no baseline at the same cutoff: <b>{(med[cIdx] - ref0[cIdx] >= 0 ? '+' : '−') + fmt1(Math.abs(med[cIdx] - ref0[cIdx]))}</b> percentage points
          </span>
        )}
        <span>
          participant {subj.subject} (blue): {fmt1(subj.pct[0][r][b])}% → {fmt1(subj.pct[cIdx][r][b])}% ({subj.n_rare} rare, {subj.n_frequent} frequent stimuli)
        </span>
      </div>
      <p className="demo-note">
        Real data, analysed with Delorme’s measure: the ERP CORE P3 recordings of all {data.subjects.length} participants, rare vs frequent letters. For each pipeline, the
        percentage of the 30 scalp channels whose potential averaged over {Math.round(data.window_s[0] * 1000)}–{Math.round(data.window_s[1] * 1000)} ms differs between
        conditions (unpaired t-test, p &lt; 0.05), averaged over {data.n_boot.toLocaleString('en')} draws of {data.n_draw} epochs per condition. Grey: participants;
        black: median. Precomputed with MNE; the code reproduces one participant’s value.
      </p>
      {code}
    </div>
  );
}
