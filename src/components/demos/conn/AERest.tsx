/**
 * Envelope correlation in real resting EEG (EEGBCI, 20 participants, 8 electrodes, 60 s): plain
 * vs orthogonalized, as a matrix and against the distance between electrodes.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadEegbciRest, type EegbciRestData, type RestCondition } from '../../../lib/data/eegbciRest';
import { aecMatrix, bandAnalytic } from '../../../lib/dsp/envelope';
import { colorAt, colormaps } from '../../../lib/dsp/colormaps';
import { Segmented, fmt, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { aeRestCode } from './code/envelopeCorrelation';

/** Straight-line distances (cm) between the electrodes on MNE's standard_1005 template head. */
const DIST = [
  [0.0, 5.8, 13.3, 14.3, 14.2, 17.1, 16.1, 18.5],
  [5.8, 0.0, 10.2, 13.5, 9.9, 14.9, 17.0, 18.7],
  [13.3, 10.2, 0.0, 5.8, 10.1, 15.1, 18.8, 17.1],
  [14.3, 13.5, 5.8, 0.0, 14.4, 17.3, 18.9, 16.4],
  [14.2, 9.9, 10.1, 14.4, 0.0, 7.4, 14.1, 14.1],
  [17.1, 14.9, 15.1, 17.3, 7.4, 0.0, 8.5, 8.5],
  [16.1, 17.0, 18.8, 18.9, 14.1, 8.5, 0.0, 5.9],
  [18.5, 18.7, 17.1, 16.4, 14.1, 8.5, 5.9, 0.0],
];

export type AEBand = 'theta' | 'alpha' | 'beta';
export const AE_BANDS: Record<AEBand, [number, number]> = { theta: [4, 8], alpha: [8, 13], beta: [13, 30] };
const BAND_OPTIONS: { value: AEBand; label: string }[] = [
  { value: 'theta', label: 'Theta 4–8 Hz' },
  { value: 'alpha', label: 'Alpha 8–13 Hz' },
  { value: 'beta', label: 'Beta 13–30 Hz' },
];

interface Result {
  plain: Float64Array;
  orth: Float64Array;
  /** Mean AEC between different electrodes of two different participants: no coupling possible. */
  chancePlain: number;
  chanceOrth: number;
}

function compute(d: EegbciRestData, cond: RestCondition, band: AEBand): Result {
  const ch = d.meta.channels;
  const n = ch.length;
  const plain = new Float64Array(n * n);
  const orth = new Float64Array(n * n);
  const subs = d.data[cond];
  const S = subs.length;
  const sigs = subs.map((rec) => ch.map((c) => bandAnalytic(rec[c], d.meta.sfreq, AE_BANDS[band][0], AE_BANDS[band][1])));
  let chancePlain = 0;
  let chanceOrth = 0;
  sigs.forEach((sig, s) => {
    const p = aecMatrix(sig);
    const o = aecMatrix(sig, { orthogonalize: 'pairwise' });
    for (let k = 0; k < n * n; k++) {
      plain[k] += p[k] / S;
      orth[k] += o[k] / S;
    }
    // Chance: electrode i of this participant with electrode j (j != i) of the next participant.
    const pair = [...sig, ...sigs[(s + 1) % S]];
    const pp = aecMatrix(pair);
    const po = aecMatrix(pair, { orthogonalize: 'pairwise' });
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        if (i !== j) {
          chancePlain += pp[i * 2 * n + n + j] / (S * n * (n - 1));
          chanceOrth += po[i * 2 * n + n + j] / (S * n * (n - 1));
        }
  });
  return { plain, orth, chancePlain, chanceOrth };
}

function MatrixPlot(props: { M: Float64Array; labels: string[]; title: string }) {
  const { M, labels } = props;
  const n = labels.length;
  const S = 300;
  const m = { l: 34, t: 8, r: 50, b: 30 };
  const c = (S - m.l - m.r) / n;
  let top = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) top = Math.max(top, M[i * n + j]);
  const vmax = Math.max(0.1, Math.ceil(top * 10) / 10);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${S} ${m.t + n * c + m.b}`} role="img" aria-label={props.title} style={{ maxWidth: 360, display: 'block', margin: '0 auto' }}>
      {labels.map((li, i) =>
        labels.map((_, j) => {
          const v = i === j ? NaN : M[i * n + j];
          const [r, g, b] = Number.isFinite(v) ? colorAt(colormaps.viridis, v, 0, vmax) : [200, 200, 200];
          return (
            <rect key={`${i}-${j}`} x={m.l + j * c} y={m.t + i * c} width={c - 1} height={c - 1} fill={Number.isFinite(v) ? `rgb(${r},${g},${b})` : 'var(--border)'}>
              <title>{`${li}–${labels[j]}: ${Number.isFinite(v) ? v.toFixed(2) : ''}`}</title>
            </rect>
          );
        }),
      )}
      {labels.map((l, i) => (
        <g key={l}>
          <text x={m.l - 4} y={m.t + i * c + c / 2 + 4} className="tick" textAnchor="end">{l}</text>
          <text x={m.l + i * c + c / 2} y={m.t + n * c + 14} className="tick" textAnchor="middle">{l}</text>
        </g>
      ))}
      {Array.from({ length: 11 }, (_, k) => {
        const [r, g, b] = colorAt(colormaps.viridis, 1 - k / 10, 0, 1);
        return <rect key={k} x={S - m.r + 14} y={m.t + (k * n * c) / 11} width={10} height={(n * c) / 11 + 0.5} fill={`rgb(${r},${g},${b})`} />;
      })}
      <text x={S - m.r + 28} y={m.t + 9} className="tick">{vmax.toFixed(1)}</text>
      <text x={S - m.r + 28} y={m.t + n * c} className="tick">0</text>
    </svg>
  );
}

function DistancePlot(props: { plain: Float64Array; orth: Float64Array; n: number; chance: [number, number] }) {
  const W = 420;
  const H = 280;
  const m = { top: 12, right: 14, bottom: 42, left: 52 };
  const sx = linearScale([4, 20], [m.left, W - m.right]);
  const off: number[] = [];
  for (let i = 0; i < props.n; i++) for (let j = 0; j < props.n; j++) if (i !== j) off.push(props.plain[i * props.n + j], props.orth[i * props.n + j]);
  const lo = Math.min(0, ...off, ...props.chance);
  const hi = Math.max(0.2, Math.ceil(Math.max(...off) * 10) / 10);
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const pts: { d: number; p: number; o: number }[] = [];
  for (let i = 0; i < props.n; i++) for (let j = i + 1; j < props.n; j++) pts.push({ d: DIST[i][j], p: props.plain[i * props.n + j], o: props.orth[i * props.n + j] });
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Envelope correlation against the distance between electrodes">
      {niceTicks(lo, hi, 5).map((v) => (
        <g key={v}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{Number(v.toFixed(2))}</text>
        </g>
      ))}
      {[4, 8, 12, 16, 20].map((v) => (
        <text key={v} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      <line x1={m.left} x2={W - m.right} y1={sy(props.chance[0])} y2={sy(props.chance[0])} stroke="var(--accent)" strokeDasharray="5 4" />
      <line x1={m.left} x2={W - m.right} y1={sy(props.chance[1])} y2={sy(props.chance[1])} stroke="var(--c-decide)" strokeDasharray="5 4" />
      {pts.map((q, k) => (
        <g key={k}>
          <line x1={sx(q.d)} x2={sx(q.d)} y1={sy(q.p)} y2={sy(q.o)} stroke="var(--border)" />
          <circle cx={sx(q.d)} cy={sy(q.p)} r={4} fill="var(--accent)" fillOpacity={0.8} />
          <circle cx={sx(q.d)} cy={sy(q.o)} r={4} fill="var(--c-decide)" fillOpacity={0.8} />
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">Distance between the electrodes (cm)</text>
      <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">AEC (mean of 20)</text>
    </svg>
  );
}

export default function AERest() {
  const [data, setData] = useState<EegbciRestData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cond, setCond] = useState<RestCondition>('closed');
  const [band, setBand] = useState<AEBand>('alpha');
  const [measure, setMeasure] = useState<'plain' | 'orth'>('plain');
  useEffect(() => {
    loadEegbciRest().then(setData).catch((e) => setError(String(e.message ?? e)));
  }, []);
  const res = useMemo(() => (data ? compute(data, cond, band) : null), [data, cond, band]);
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !res) return <p className="demo-readout">Loading 20 resting recordings…</p>;
  const ch = data.meta.channels;
  const n = ch.length;
  const near: number[][] = [];
  const far: number[][] = [];
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      if (DIST[i][j] < 8) near.push([i, j]);
      if (DIST[i][j] > 15) far.push([i, j]);
    }
  const mean = (M: Float64Array, pairs: number[][]) => pairs.reduce((s, [i, j]) => s + M[i * n + j], 0) / pairs.length;
  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">{measure === 'plain' ? 'Plain' : 'Orthogonalized'} AEC, mean of 20 participants</div>
          <MatrixPlot M={measure === 'plain' ? res.plain : res.orth} labels={ch} title="Envelope correlation matrix" />
        </div>
        <div>
          <div className="demo-panel-title">Each pair of electrodes, against their distance</div>
          <DistancePlot plain={res.plain} orth={res.orth} n={n} chance={[res.chancePlain, res.chanceOrth]} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>plain</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>orthogonalized</span>
            <span>dashed: two different people (chance)</span>
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented label="Condition" options={[{ value: 'closed', label: 'Eyes closed' }, { value: 'open', label: 'Eyes open' }]} value={cond} onChange={setCond} />
        <Segmented label="Band" options={BAND_OPTIONS} value={band} onChange={setBand} />
        <Segmented label="Matrix" options={[{ value: 'plain', label: 'Plain' }, { value: 'orth', label: 'Orthogonalized' }]} value={measure} onChange={setMeasure} />
      </div>
      <div className="demo-readout">
        <span>neighbours (&lt; 8 cm, {near.length} pairs): plain <b>{fmt(mean(res.plain, near), 2)}</b>, orthogonalized <b>{fmt(mean(res.orth, near), 2)}</b></span>
        <span>far apart (&gt; 15 cm, {far.length} pairs): plain <b>{fmt(mean(res.plain, far), 2)}</b>, orthogonalized <b>{fmt(mean(res.orth, far), 2)}</b></span>
        <span>chance (electrodes of two different people): plain <b>{fmt(res.chancePlain, 2)}</b>, orthogonalized <b>{fmt(res.chanceOrth, 2)}</b></span>
        <span>O1–O2: plain <b>{fmt(res.plain[6 * n + 7], 2)}</b>, orthogonalized <b>{fmt(res.orth[6 * n + 7], 2)}</b></span>
      </div>
      <CodeBlock code={aeRestCode({ cond, band, lFreq: AE_BANDS[band][0], hFreq: AE_BANDS[band][1] })} title="MNE-Python and mne-connectivity: the same group matrices" />
    </div>
  );
}
