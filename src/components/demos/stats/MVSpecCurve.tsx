/**
 * Real data: a multiverse of N170 measurements on the ERP CORE averages. Every combination of
 * reference, low-pass, baseline, electrode, window and measure (576 specifications) is scored on a
 * difference wave and tested across participants; the specification curve sorts them by d_z and
 * shows the choices underneath. A 12-participant sample shows how a small study's multiverse looks.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { AUTHORS_SPEC, MV_CHOICES, MV_KEYS, MV_LABELS, runMultiverse, specKey, type MvChoiceKey, type MvEffect, type MvResult } from '../../../lib/dsp/multiverse';
import { rng } from '../../../lib/dsp/random';
import { permutation } from '../../../lib/dsp/reliability';
import { Segmented, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { multiverseCode } from './code/multiverse';

type Sample = 'all' | 'small';
type Highlight = 'p' | MvChoiceKey;
const SMALL_N = 12;

const signed = (v: number, d = 2) => (v < 0 ? `−${Math.abs(v).toFixed(d)}` : v.toFixed(d));
const fmtP = (p: number) => (p < 0.001 ? 'p < .001' : `p = ${p.toFixed(3).replace(/^0/, '')}`);
const median = (x: number[]) => {
  const s = [...x].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

function SpecCurve({ res, highlight }: { res: MvResult[]; highlight: Highlight }) {
  const sorted = useMemo(() => [...res].sort((a, b) => a.dz - b.dz), [res]);
  const W = 640;
  const left = 104;
  const right = 10;
  const top = 14;
  const plotH = 190;
  const rowH = 14;
  const n = sorted.length;
  const sx = (i: number) => left + ((i + 0.5) / n) * (W - left - right);
  const dzs = sorted.map((r) => r.dz);
  const lo = Math.min(0, ...dzs);
  const hi = Math.max(0, ...dzs);
  const pad = 0.06 * (hi - lo || 1);
  const y0 = lo - pad;
  const y1 = hi + pad;
  const sy = (v: number) => top + ((y1 - v) / (y1 - y0)) * plotH;
  const step = y1 - y0 > 2.5 ? 1 : 0.5;
  const ticks: number[] = [];
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) ticks.push(Number(v.toFixed(2)));
  const authorsIdx = sorted.findIndex((r) => specKey(r) === specKey(AUTHORS_SPEC));
  const colorOf = (r: MvResult) => {
    if (highlight === 'p') return r.p < 0.05 ? (r.dz < 0 ? 'var(--accent)' : 'var(--c-pitfall)') : 'var(--text-muted)';
    const opts = MV_CHOICES[highlight] as string[];
    return seriesColors[opts.indexOf(r[highlight] as string) % seriesColors.length];
  };
  // Choice grid rows: a title row, then one row per option
  const rows: { key?: MvChoiceKey; opt?: string; title?: string }[] = [];
  for (const k of MV_KEYS) {
    rows.push({ title: MV_LABELS[k].title });
    for (const o of MV_CHOICES[k] as string[]) rows.push({ key: k, opt: o });
  }
  const gridTop = top + plotH + 30;
  const H = gridTop + rows.length * rowH + 6;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Specification curve: d_z of every specification sorted from most negative to most positive, with the analysis choices of each specification marked underneath">
      {ticks.map((v) => (
        <g key={v}>
          <line x1={left} x2={W - right} y1={sy(v)} y2={sy(v)} className={v === 0 ? 'axis' : 'grid'} />
          <text x={left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {v < 0 ? `−${Math.abs(v)}` : v}
          </text>
        </g>
      ))}
      <text transform={`translate(14 ${top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">
        d_z
      </text>
      {authorsIdx >= 0 && (
        <g>
          <line x1={sx(authorsIdx)} x2={sx(authorsIdx)} y1={top} y2={H - 4} stroke="var(--text)" strokeDasharray="2 3" strokeWidth={1} />
          <circle cx={sx(authorsIdx)} cy={sy(sorted[authorsIdx].dz)} r={5} fill="none" stroke="var(--text)" strokeWidth={1.5} />
          <text x={sx(authorsIdx) + (authorsIdx > n * 0.7 ? -6 : 6)} y={top + plotH + 16} className="tick" textAnchor={authorsIdx > n * 0.7 ? 'end' : 'start'}>
            recommended analysis
          </text>
        </g>
      )}
      {sorted.map((r, i) => (
        <circle key={i} cx={sx(i)} cy={sy(r.dz)} r={1.7} fill={colorOf(r)} />
      ))}
      {rows.map((row, j) => {
        const y = gridTop + j * rowH;
        if (row.title)
          return (
            <text key={j} x={4} y={y + 11} className="tick" style={{ fontWeight: 600, fill: 'var(--text)' }}>
              {row.title}
            </text>
          );
        const k = row.key!;
        const color = highlight === k ? seriesColors[(MV_CHOICES[k] as string[]).indexOf(row.opt!) % seriesColors.length] : 'var(--text)';
        return (
          <g key={j}>
            <text x={16} y={y + 11} className="tick">
              {MV_LABELS[k].options[row.opt!]}
            </text>
            {sorted.map((r, i) => (r[k] === row.opt ? <rect key={i} x={sx(i) - 0.5} y={y + 2} width={1} height={rowH - 4} fill={color} opacity={0.85} /> : null))}
          </g>
        );
      })}
    </svg>
  );
}

export default function MVSpecCurve() {
  const [ready, setReady] = useState(false);
  const [data, setData] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [effect, setEffect] = useState<MvEffect>('category');
  const [sample, setSample] = useState<Sample>('all');
  const [seed, setSeed] = useState(3);
  const [highlight, setHighlight] = useState<Highlight>('p');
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

  const subjects = useMemo(() => {
    if (!data) return [];
    const n = data.meta.subjects.length;
    return sample === 'all' ? Array.from({ length: n }, (_, i) => i) : permutation(n, rng(seed)).slice(0, SMALL_N).sort((a, b) => a - b);
  }, [data, sample, seed]);
  const res = useMemo(
    () =>
      data
        ? runMultiverse(
            {
              times: data.times,
              sfreq: data.meta.sfreq,
              channels: data.meta.channels,
              data: data.data,
            },
            effect,
            subjects,
          )
        : null,
    [data, effect, subjects],
  );

  const controls = (
    <div className="demo-controls">
      <Segmented<MvEffect>
        label="Effect"
        value={effect}
        onChange={setEffect}
        options={[
          { value: 'category', label: 'Faces − cars' },
          { value: 'lateral', label: 'Right − left' },
        ]}
      />
      <div>
        <Segmented<Sample>
          label="Participants"
          value={sample}
          onChange={setSample}
          options={[
            { value: 'all', label: 'All 37' },
            { value: 'small', label: `${SMALL_N} at random` },
          ]}
        />
        <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)} disabled={sample === 'all'}>
          Draw {SMALL_N} others
        </button>
      </div>
      <div>
        <div className="demo-sub">Colour the curve by</div>
        <select aria-label="Colour the curve by" value={highlight} onChange={(e) => setHighlight(e.target.value as Highlight)}>
          <option value="p">significance (p &lt; .05)</option>
          {MV_KEYS.map((k) => (
            <option key={k} value={k}>
              {MV_LABELS[k].title.toLowerCase()}
            </option>
          ))}
        </select>
      </div>
    </div>
  );

  const ids = data ? subjects.map((i) => data.meta.subjects[i]) : [];
  const code = <CodeBlock code={multiverseCode({ effect, subjects: ids })} note="Downloads the authors’ epoch files of the chosen participants from OSF (about 8 MB each) and recomputes every specification. The values match the demo’s to the precision shown." />;

  if (error)
    return (
      <div>
        {controls}
        <p className="demo-readout">Could not load the data: {error}</p>
      </div>
    );
  if (!data || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE N170 averages…</p>
      </div>
    );

  const sig = res.filter((r) => r.p < 0.05);
  const neg = sig.filter((r) => r.dz < 0).length;
  const pos = sig.length - neg;
  const dzs = res.map((r) => r.dz);
  const sortedDz = [...dzs].sort((a, b) => a - b);
  const authors = res.find((r) => specKey(r) === specKey(AUTHORS_SPEC))!;
  const rank = sortedDz.filter((v) => v < authors.dz).length + 1;
  const unique = new Set(res.map((r) => r.scores.map((s) => s.toFixed(6)).join(','))).size;

  return (
    <div>
      {controls}
      <SpecCurve res={res} highlight={highlight} />
      <p className="demo-note">
        Each dot is one specification’s d_z (mean ÷ SD of the {subjects.length} participants’ scores).{' '}
        {highlight === 'p'
          ? 'Blue: p < .05 with a negative difference (the expected direction); red: p < .05 with a positive difference; grey: p ≥ .05.'
          : `Coloured by ${MV_LABELS[highlight].title.toLowerCase()}, with the same colours in the grid.`}{' '}
        Underneath, each column marks the six choices of the specification above it. The ring marks the measurement the ERP CORE authors recommend (PO8, faces − cars, mean
        amplitude 110–150 ms, baseline −200–0 ms, average reference, no low-pass)
        {effect === 'lateral' ? ', here applied to the right − left contrast' : ''}.
      </p>
      <div className="demo-readout">
        <span>
          {res.length} specifications ({unique} with distinct scores). <b>{sig.length}</b> reach p &lt; .05: <b>{neg}</b> negative, <b>{pos}</b> positive. d_z ranges from{' '}
          <b>{signed(sortedDz[0])}</b> to <b>{signed(sortedDz[sortedDz.length - 1])}</b> (median {signed(median(dzs))}). The recommended analysis gives d_z ={' '}
          <b>{signed(authors.dz)}</b> ({fmtP(authors.p)}), rank {rank} of {res.length}.{sample === 'small' && <> Participants: {ids.join(', ')}.</>}
        </span>
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Choice</th>
              <th>Median d_z for each option</th>
              <th>Spread</th>
            </tr>
          </thead>
          <tbody>
            {MV_KEYS.map((k) => {
              const meds = (MV_CHOICES[k] as string[]).map((o) => median(res.filter((r) => r[k] === o).map((r) => r.dz)));
              return (
                <tr key={k}>
                  <td>{MV_LABELS[k].title}</td>
                  <td>{(MV_CHOICES[k] as string[]).map((o, i) => `${MV_LABELS[k].options[o]}: ${signed(meds[i])}`).join(' · ')}</td>
                  <td>{(Math.max(...meds) - Math.min(...meds)).toFixed(2)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="demo-note">Spread: the difference between the largest and smallest median. A choice with a spread near 0 hardly matters for this effect; a large spread marks a fork that decides the result.</p>
      {code}
    </div>
  );
}
