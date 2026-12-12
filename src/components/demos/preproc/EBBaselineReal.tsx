/**
 * Real data: the baseline interval on the ERP CORE participant averages
 * (preprocessing/epoching-baseline). Moving the interval re-baselines every participant's two
 * waves; the readouts give the condition difference inside the interval (what gets subtracted)
 * and the effect in the authors' measurement window.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreAverages, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { EB_LATERAL, baselineOnReal } from './ebReal';
import { baselineRealCode } from './code/epochingBaseline';

const PARADIGMS: { value: ErpcoreParadigm; label: string; py: 'N170' | 'MMN' | 'N2pc' | 'N400' | 'P3' | 'LRP' | 'ERN' }[] = [
  { value: 'lrp', label: 'LRP (response-locked)', py: 'LRP' },
  { value: 'ern', label: 'ERN (response-locked)', py: 'ERN' },
  { value: 'p3', label: 'P3', py: 'P3' },
  { value: 'n400', label: 'N400', py: 'N400' },
  { value: 'n170', label: 'N170', py: 'N170' },
  { value: 'mmn', label: 'MMN', py: 'MMN' },
  { value: 'n2pc', label: 'N2pc', py: 'N2pc' },
];

const NAMES: Record<ErpcoreParadigm, [string, string]> = {
  n170: ['faces', 'cars'],
  mmn: ['deviants', 'standards'],
  n2pc: ['contralateral', 'ipsilateral'],
  n400: ['unrelated', 'related'],
  p3: ['rare', 'frequent'],
  lrp: ['contralateral', 'ipsilateral'],
  ern: ['incorrect', 'correct'],
};

const signed = (v: number, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const num = (v: number, d = 2) => (Number.isFinite(v) ? (v < 0 ? '−' : '') + Math.abs(v).toFixed(d) : 'undefined (no variance)');
const ms = (v: number) => (v < 0 ? '−' : '') + Math.abs(v);
const pStr = (p: number) => (p < 0.001 ? '< .001' : `= ${p.toFixed(3).replace(/^0/, '')}`);

export default function EBBaselineReal() {
  const [paradigm, setParadigm] = useState<ErpcoreParadigm>('lrp');
  const [data, setData] = useState<Partial<Record<ErpcoreParadigm, ErpcoreAverages>>>({});
  const [error, setError] = useState<string | null>(null);
  const [base, setBase] = useState<[number, number] | null>(null);
  useEffect(() => {
    if (data[paradigm]) return;
    loadErpcoreAverages(paradigm).then((a) => setData((d) => ({ ...d, [paradigm]: a })), (e) => setError(String(e)));
  }, [paradigm, data]);
  const avg = data[paradigm];
  const authors = avg?.meta.measurement.baseline_ms ?? null;
  const t0 = avg ? Math.round(avg.times[0] * 100) * 10 : -200; // epoch start, on the 10 ms grid of the sliders
  const win = avg?.meta.measurement.window_ms ?? [0, 0];
  const b = base ?? authors ?? [-200, 0];

  const res = useMemo(() => (avg ? baselineOnReal(avg, paradigm, b) : null), [avg, paradigm, b[0], b[1]]);
  const ref = useMemo(() => (avg && authors ? baselineOnReal(avg, paradigm, authors) : null), [avg, paradigm, authors]);

  const pInfo = PARADIGMS.find((p) => p.value === paradigm)!;
  const controls = (
    <div className="demo-controls">
      <div>
        <div className="demo-sub">Component (ERP CORE)</div>
        <select
          className="demo-button"
          value={paradigm}
          onChange={(e) => {
            setParadigm(e.target.value as ErpcoreParadigm);
            setBase(null);
          }}
          aria-label="Component"
        >
          {PARADIGMS.map((p) => (
            <option key={p.value} value={p.value}>
              {p.label}
            </option>
          ))}
        </select>
      </div>
      <Slider label="Baseline start" value={b[0]} min={t0} max={win[1] - 10} step={10} unit="ms" onChange={(v) => setBase([v, Math.max(b[1], v + 10)])} />
      <Slider label="Baseline end" value={b[1]} min={t0 + 10} max={win[1]} step={10} unit="ms" onChange={(v) => setBase([Math.min(b[0], v - 10), v])} />
      <button className="demo-button" onClick={() => setBase(null)}>
        Authors’ baseline
      </button>
    </div>
  );
  const code = (
    <CodeBlock
      code={baselineRealCode(pInfo.py, paradigm, b, win as [number, number], EB_LATERAL[paradigm])}
      title="MNE-Python: re-baselining the authors' epochs (first three participants)"
      note="Downloads about 8 MB per participant from OSF. Window and baseline edges snap to the nearest samples, as in ERPLAB and in the demo; add participants to SUBJECTS to get the group statistics."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!avg || !res || !ref)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE averages…</p>
        {code}
      </div>
    );
  const tMs = Array.from(avg.times, (t) => t * 1000);
  const [nA, nB] = NAMES[paradigm];
  const diff = res.ga[0].map((v, i) => v - res.ga[1][i]);
  const all = [...res.ga[0], ...res.ga[1], ...diff];
  const lo = Math.floor(Math.min(...all) - 1);
  const hi = Math.ceil(Math.max(...all) + 1);
  const ch = avg.meta.measurement.channel;
  const n = res.effect.n;
  const isAuthors = b[0] === authors![0] && b[1] === authors![1];
  // The span labels sit side by side at the top of the plot (LinePlot's 640-unit drawing, ~570 for the
  // data, ~6.5 units per character): 'baseline' is left out when it would run into 'measured' or past
  // the plot's ends.
  const msPerUnit = (tMs[tMs.length - 1] - tMs[0]) / 570;
  const half = (chars: number) => chars * 3.3 * msPerUnit;
  const cBase = (b[0] + b[1]) / 2;
  const baseLabel =
    Math.abs(cBase - (win[0] + win[1]) / 2) > half(8) + half(8) + 8 * msPerUnit &&
    cBase - half(8) >= tMs[0] &&
    cBase + half(8) <= tMs[tMs.length - 1];
  return (
    <div>
      {controls}
      <LinePlot
        x={tMs}
        height={260}
        yDomain={[lo, hi]}
        xLabel={avg.meta.lock === 'response' ? 'Time from the response (ms)' : 'Time from the stimulus (ms)'}
        yLabel="µV"
        vlines={[{ x: 0 }]}
        spans={[
          { x0: b[0], x1: b[1], label: baseLabel ? 'baseline' : undefined, color: 'var(--text-muted)' },
          { x0: win[0], x1: win[1], label: 'measured', color: 'var(--accent)' },
        ]}
        series={[
          { y: Array.from(res.ga[0]), color: 'var(--accent)' },
          { y: Array.from(res.ga[1]), color: 'var(--c-decide)' },
          { y: Array.from(diff), color: 'var(--c-pitfall)', dashed: true },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>{nA}</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>{nB}</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>difference (dashed)</span>
      </div>
      <div className="demo-readout">
        <span>
          {nA} − {nB} inside the baseline, before correction:{' '}
          {isAuthors ? (
            <b>0 by construction (the averages come corrected with this interval)</b>
          ) : (
            <>
              <b>{signed(res.baseDiff.mean)} µV</b>, t({n - 1}) = {num(res.baseDiff.t)}, p {pStr(res.baseDiff.p)}
            </>
          )}
        </span>
        <span>
          effect at {ch}, {ms(win[0])} to {ms(win[1])} ms: <b>{signed(res.effect.mean)} µV</b>, dz {num(res.effect.dz)}, t({n - 1}) = {num(res.effect.t)}
        </span>
        <span>
          with the authors’ baseline ({ms(authors![0])} to {ms(authors![1])} ms): <b>{signed(ref.effect.mean)} µV</b>, dz {num(ref.effect.dz)}
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE grand averages of {n} participants (authors’ processing: 0.1 Hz high-pass, ICA, flagged epochs left out). The averages come
        already corrected with the authors’ baseline; subtracting the mean of a new interval gives the same result as correcting the original data with it, so
        any interval can be tried, but ‘no correction’ cannot.
      </p>
      {code}
    </div>
  );
}
