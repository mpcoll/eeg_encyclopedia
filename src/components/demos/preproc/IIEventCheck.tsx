/**
 * Checking the events of a recording before epoching: codes and counts against the design,
 * intervals between stimuli, and stimulus-response pairing. Real event lists of the 40 raw ERP CORE
 * P3 recordings (public/data/ii_events_erpcore.json, written by
 * data/scripts/make_import_inspection_data.py --events), with optional SIMULATED problems.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Checkbox, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { eventCheckCode } from './code/importInspection';
import { II_BREAK_S, II_ISI, II_ISI_TOL, II_PROBLEM_STIMULI, II_RT_WINDOW, checkEvents, prepareEvents, type IIEventCheck, type IIProblem } from './iiEvents';

interface EventData {
  sfreq: number;
  subjects: { subject: number; sample: number[]; code: number[] }[];
}

type View = 'counts' | 'intervals' | 'rt';
const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
const LETTERS = ['A', 'B', 'C', 'D', 'E'];
const OK = 'var(--c-decide)';
const BAD = 'var(--c-pitfall)';

/** Histogram with shaded expected range; bars outside it drawn in the warning colour. */
function Histogram(props: {
  values: number[];
  lo: number;
  hi: number;
  bin: number;
  ok: [number, number];
  isOk: (x: number) => boolean;
  overflowLabel?: string;
  xLabel: string;
  shadeLabel: string;
  extraShade?: [number, number, string];
}) {
  const { values, lo, hi, bin, ok, isOk, overflowLabel, xLabel, shadeLabel, extraShade } = props;
  const nb = Math.round((hi - lo) / bin);
  const counts = new Array(nb + (overflowLabel ? 1 : 0)).fill(0);
  const bad = new Array(counts.length).fill(false);
  for (const v of values) {
    if (!Number.isFinite(v) || v < lo) continue;
    const k = v >= hi ? (overflowLabel ? nb : -1) : Math.floor((v - lo) / bin);
    if (k < 0) continue;
    counts[k] += 1;
    if (!isOk(v)) bad[k] = true;
  }
  const W = 600;
  const H = 210;
  const m = { left: 44, right: overflowLabel ? 46 : 12, top: 14, bottom: 40 };
  const pw = W - m.left - m.right;
  const sx = (x: number) => m.left + ((x - lo) / (hi - lo)) * pw;
  const ymax = Math.max(5, ...counts);
  const step = ymax > 40 ? 20 : ymax > 20 ? 10 : 5;
  const top = Math.ceil(ymax / step) * step;
  const sy = (y: number) => H - m.bottom - (y / top) * (H - m.top - m.bottom);
  const bw = pw / nb;
  const ticks: number[] = [];
  const tstep = hi - lo > 2 ? 0.5 : 0.2;
  for (let x = lo; x <= hi + 1e-9 - (overflowLabel ? tstep / 2 : 0); x += tstep) ticks.push(Math.round(x * 10) / 10);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={xLabel}>
      <rect x={sx(ok[0])} y={m.top} width={sx(ok[1]) - sx(ok[0])} height={H - m.top - m.bottom} fill={OK} opacity={0.12} />
      <text x={(sx(ok[0]) + sx(ok[1])) / 2} y={m.top + 10} textAnchor="middle" className="tick">
        {shadeLabel}
      </text>
      {extraShade && (
        <>
          <rect x={sx(extraShade[0])} y={m.top} width={sx(extraShade[1]) - sx(extraShade[0])} height={H - m.top - m.bottom} fill="var(--text-muted)" opacity={0.08} />
          <text x={(sx(extraShade[0]) + sx(extraShade[1])) / 2} y={m.top + 10} textAnchor="middle" className="tick">
            {extraShade[2]}
          </text>
        </>
      )}
      {Array.from({ length: top / step + 1 }, (_, i) => i * step).map((v) => (
        <g key={v}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray={v ? '2 3' : undefined} />
          <text x={m.left - 6} y={sy(v) + 4} textAnchor="end" className="tick">
            {v}
          </text>
        </g>
      ))}
      {counts.map((c, k) =>
        c > 0 ? (
          <rect
            key={k}
            x={k < nb ? m.left + k * bw + 0.5 : W - m.right + 8}
            y={sy(c)}
            width={k < nb ? Math.max(1, bw - 1) : 22}
            height={sy(0) - sy(c)}
            fill={bad[k] ? BAD : 'var(--accent)'}
          />
        ) : null,
      )}
      {overflowLabel && (
        <text x={W - m.right + 19} y={H - m.bottom + 16} textAnchor="middle" className="tick">
          {overflowLabel}
        </text>
      )}
      {ticks.map((x) => (
        <text key={x} x={sx(x)} y={H - m.bottom + 16} textAnchor="middle" className="tick">
          {x}
        </text>
      ))}
      <text x={m.left + pw / 2} y={H - 6} textAnchor="middle" className="label">
        {xLabel}
      </text>
      <text x={14} y={(m.top + H - m.bottom) / 2} textAnchor="middle" className="label" transform={`rotate(-90 14 ${(m.top + H - m.bottom) / 2})`}>
        Count
      </text>
    </svg>
  );
}

/** Stimulus codes per block (target letter) and letter shown; the diagonal is the rare category. */
function CountGrid({ r }: { r: IIEventCheck }) {
  const cw = 56;
  const ch = 28;
  const x0 = 76;
  const y0 = 42;
  const W = x0 + 5 * cw + 62;
  const H = 218;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: `${W * 1.25}px`, display: 'block', margin: '0 auto' }} role="img" aria-label="Number of stimulus codes per block and letter shown">
      <text x={x0 + (5 * cw) / 2} y={14} textAnchor="middle" className="label" style={{ fontSize: 13 }}>
        Letter shown
      </text>
      {LETTERS.map((l, j) => (
        <text key={l} x={x0 + j * cw + cw / 2} y={y0 - 6} textAnchor="middle" className="tick" style={{ fontSize: 13 }}>
          {l}
        </text>
      ))}
      <text x={x0 + 5 * cw + 30} y={y0 - 6} textAnchor="middle" className="tick" style={{ fontSize: 13 }}>
        Total
      </text>
      {r.grid.map((row, i) => (
        <g key={i}>
          <text x={x0 - 8} y={y0 + i * ch + ch / 2 + 4} textAnchor="end" className="tick" style={{ fontSize: 13 }}>
            Target {LETTERS[i]}
          </text>
          {row.map((c, j) => {
            const diag = i === j; // rare: 8 per block in all 40 recordings
            return (
              <g key={j}>
                <rect x={x0 + j * cw + 1} y={y0 + i * ch + 1} width={cw - 2} height={ch - 2} fill={diag ? 'var(--accent)' : 'var(--border)'} opacity={diag ? 0.25 : 0.35} stroke={diag && c !== 8 ? BAD : 'none'} />
                <text x={x0 + j * cw + cw / 2} y={y0 + i * ch + ch / 2 + 4} textAnchor="middle" className="tick" style={{ fontSize: 13, fill: 'var(--text)' }}>
                  {c}
                </text>
              </g>
            );
          })}
          <text x={x0 + 5 * cw + 30} y={y0 + i * ch + ch / 2 + 4} textAnchor="middle" className="tick" style={{ fontSize: 13, fill: r.blockTotals[i] === 40 ? 'var(--text)' : BAD, fontWeight: r.blockTotals[i] === 40 ? 400 : 700 }}>
            {r.blockTotals[i]}
          </text>
        </g>
      ))}
      <text x={x0 - 8} y={y0 + 5 * ch + 22} textAnchor="end" className="tick" style={{ fontSize: 13 }}>
        Responses
      </text>
      <text x={x0} y={y0 + 5 * ch + 22} className="tick" style={{ fontSize: 13, fill: 'var(--text)' }}>
        201 (correct): {r.n201} · 202 (incorrect): {r.n202}
      </text>
    </svg>
  );
}

function Check({ ok, info, children }: { ok?: boolean; info?: boolean; children: ReactNode }) {
  return (
    <li style={{ display: 'flex', gap: '0.5rem', alignItems: 'baseline' }}>
      <span aria-hidden="true" style={{ color: info ? 'var(--text-muted)' : ok ? OK : BAD, fontWeight: 700, width: '1rem', flex: 'none' }}>
        {info ? 'i' : ok ? '✓' : '!'}
      </span>
      <span>{children}</span>
    </li>
  );
}

export default function IIEventCheck() {
  const [data, setData] = useState<EventData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch(`${BASE}/data/ii_events_erpcore.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`Demo data not found (HTTP ${r.status})`);
        return r.json();
      })
      .then(setData, (e) => setError(String(e?.message ?? e)));
  }, []);
  const [subject, setSubject] = useState(1);
  const [view, setView] = useState<View>('counts');
  const [problem, setProblem] = useState<IIProblem>('none');
  const [shift, setShift] = useState(false);

  const r = useMemo(() => {
    if (!data) return null;
    const s = data.subjects.find((x) => x.subject === subject)!;
    const ev = prepareEvents(s.sample, s.code, data.sfreq, problem, shift);
    return checkEvents(ev.sample, ev.code, data.sfreq);
  }, [data, subject, problem, shift]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Participant" value={subject} min={1} max={40} onChange={setSubject} />
      <Segmented
        label="Plot"
        options={[
          { value: 'counts', label: 'Counts' },
          { value: 'intervals', label: 'Intervals' },
          { value: 'rt', label: 'Response times' },
        ]}
        value={view}
        onChange={setView}
      />
      <Segmented
        label="Simulated problem"
        options={[
          { value: 'none', label: 'None' },
          { value: 'drop', label: 'Lost codes' },
          { value: 'dup', label: 'Doubled codes' },
        ]}
        value={problem}
        onChange={setProblem}
      />
      <Checkbox label="Shift stimulus codes 26 ms later (monitor delay)" checked={shift} onChange={setShift} />
    </div>
  );
  if (error) return <div className="demo-note">{error}</div>;
  if (!data || !r) return <div className="demo-note">Loading the event lists…</div>;

  const ms = (v: number) => `${Math.round(v * 1000)} ms`;
  const s3 = (v: number) => v.toFixed(3);
  const stimNumbers = II_PROBLEM_STIMULI.map((k) => k + 1).join(', ');
  const nFreq = r.nStim - r.nRare;
  return (
    <div>
      {controls}
      {problem !== 'none' && (
        <p className="demo-note" style={{ color: BAD }}>
          Simulated, not in the recording: stimuli {stimNumbers} {problem === 'drop' ? 'removed from the event list (codes lost)' : 'recorded twice, 3 ms apart (codes doubled)'}.
        </p>
      )}
      {view === 'counts' && <CountGrid r={r} />}
      {view === 'intervals' && (
        <Histogram
          values={r.isi}
          lo={0}
          hi={3.5}
          bin={0.025}
          ok={[II_ISI[0], II_ISI[1]]}
          isOk={(v) => (v >= II_ISI[0] - II_ISI_TOL && v <= II_ISI[1] + II_ISI_TOL) || v >= II_BREAK_S}
          overflowLabel="≥3.5"
          xLabel="Interval between successive stimulus codes (s)"
          shadeLabel="1.4–1.6 s"
          extraShade={[II_BREAK_S, 3.5, 'break (≥2 s)']}
        />
      )}
      {view === 'rt' && (
        <Histogram
          values={r.rt}
          lo={0}
          hi={1.6}
          bin={0.02}
          ok={II_RT_WINDOW}
          isOk={(v) => v >= II_RT_WINDOW[0] && v <= II_RT_WINDOW[1]}
          xLabel="Stimulus code to response (s)"
          shadeLabel="accepted: 0.2–1 s"
        />
      )}
      <ul style={{ listStyle: 'none', padding: 0, margin: '0.6rem 0 0', fontSize: '0.85rem', display: 'grid', gap: '0.25rem' }} aria-label="Event checks">
        <Check ok={r.other.length === 0}>
          Codes outside the scheme: <b>{r.other.length === 0 ? 'none' : r.other.map(([c, n]) => `${c} (×${n})`).join(', ')}</b>
        </Check>
        <Check ok={r.nStim === 200 && r.blockTotals.every((v) => v === 40)}>
          Stimuli: <b>{r.nStim}</b> (expected 200, 40 per block); per block <b>{r.blockTotals.join(' · ')}</b>
        </Check>
        <Check ok={r.nRare === 40}>
          Rare (target letter): <b>{r.nRare}</b> of {r.nStim}, proportion <b>{(r.nRare / r.nStim).toFixed(3)}</b> (design: 0.2)
        </Check>
        <Check ok={r.nOutside === 0}>
          Intervals within blocks: <b>{s3(r.withinMin)}–{s3(r.withinMax)} s</b>; outside 1.4–1.6 s: <b>{r.nOutside}</b>
        </Check>
        <Check ok={r.nBreaks === 4 && r.nDoubled === 0}>
          Breaks (≥2 s): <b>{r.nBreaks}</b> (expected 4); about twice the interval, a lost code?: <b>{r.nDoubled}</b>
        </Check>
        <Check ok={r.noResp === 0}>
          Stimuli not followed by a response: <b>{r.noResp}</b>
        </Check>
        <Check ok={r.extra === r.extraBeforeFirst}>
          Responses not following a stimulus: <b>{r.extra}</b> ({r.extraBeforeFirst} before the first stimulus)
        </Check>
        <Check ok={r.fast === 0 && r.slow === 0}>
          Response times: median <b>{ms(r.medianRt)}</b>; faster than 200 ms: <b>{r.fast}</b>; slower than 1000 ms: <b>{r.slow}</b>
        </Check>
        <Check ok={r.usableRare >= r.nRare / 2 && r.usableFrequent >= nFreq / 2}>
          Correct response 200–1000 ms after the stimulus: rare <b>{r.usableRare}</b> of {r.nRare}, frequent <b>{r.usableFrequent}</b> of {nFreq} (flagged below half)
        </Check>
        <Check info>
          A constant delay between code and stimulus passes every check above: only a photosensor measures it (26 ms here).{' '}
          <a href="../epoching-baseline/">Its effect on the ERP</a>.
        </Check>
      </ul>
      <CodeBlock
        code={eventCheckCode({ subject, problem, shift })}
        note="Downloads this participant’s raw ERP CORE recording from OSF (about 50 MB) and prints the checks listed above."
      />
    </div>
  );
}
