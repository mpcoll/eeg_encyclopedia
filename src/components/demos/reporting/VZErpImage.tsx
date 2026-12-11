/**
 * An ERP image (plot_epochs_image): every single trial as a row, sorted and smoothed, with the
 * average below. Real data: ERP CORE P3 at Pz, all accepted trials of 40 participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { colormaps } from '../../../lib/dsp/colormaps';
import { Checkbox, LinePlot, Slider, linearScale, niceTicks } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import { erpImageCode } from './code/visualization';

type Cond = 'rare' | 'frequent';
type Order = 'recording' | 'rt';

export interface TrialRow {
  subject: number;
  y: Float64Array;
  rt: number | null;
}

/** Accepted (non-flagged) trials of one condition, pooled over participants. */
export function pooledTrials(tr: ErpcoreTrials, cond: Cond): TrialRow[] {
  const rows: TrialRow[] = [];
  for (const s of tr.subjects) {
    const ys = s.trials[cond] ?? [];
    ys.forEach((y, i) => {
      if (!s.flagged[cond][i]) rows.push({ subject: s.subject, y, rt: s.rt[cond][i] });
    });
  }
  return rows;
}

/** Gaussian smoothing across rows (sigma in rows; 0 = none), as plot_epochs_image(sigma=...). */
export function smoothRows(rows: Float64Array[], sigma: number): Float64Array[] {
  if (sigma <= 0) return rows;
  const half = Math.ceil(3 * sigma);
  const w = Array.from({ length: 2 * half + 1 }, (_, k) => Math.exp(-((k - half) ** 2) / (2 * sigma * sigma)));
  const nT = rows[0].length;
  return rows.map((_, i) => {
    const out = new Float64Array(nT);
    let ws = 0;
    for (let k = -half; k <= half; k++) {
      const j = i + k;
      if (j < 0 || j >= rows.length) continue;
      const wk = w[k + half];
      ws += wk;
      const r = rows[j];
      for (let t = 0; t < nT; t++) out[t] += wk * r[t];
    }
    for (let t = 0; t < nT; t++) out[t] /= ws;
    return out;
  });
}

export default function VZErpImage() {
  const [tr, setTr] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cond, setCond] = useState<Cond>('rare');
  const [order, setOrder] = useState<Order>('recording');
  const [sigma, setSigma] = useState(0);
  const [showRt, setShowRt] = useState(true);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setTr, (e: Error) => setError(e.message));
  }, []);

  const res = useMemo(() => {
    if (!tr) return null;
    let rows = pooledTrials(tr, cond);
    if (order === 'rt') rows = [...rows].sort((a, b) => (a.rt ?? Infinity) - (b.rt ?? Infinity));
    const img = smoothRows(rows.map((r) => r.y), sigma);
    const abs = img.flatMap((r) => Array.from(r, Math.abs)).sort((a, b) => a - b);
    const lim = abs[Math.floor(0.98 * (abs.length - 1))] || 1;
    const nT = rows[0].y.length;
    const mean = Float64Array.from({ length: nT }, (_, t) => rows.reduce((s, r) => s + r.y[t], 0) / rows.length);
    const rts = rows.map((r) => r.rt).filter((v): v is number => v !== null).sort((a, b) => a - b);
    const nSubj = new Set(rows.map((r) => r.subject)).size;
    return { rows, img, lim, mean, medianRt: rts[rts.length >> 1], nSubj };
  }, [tr, cond, order, sigma]);

  const [href, setHref] = useState('');
  useEffect(() => {
    if (!res) return;
    const nR = res.img.length;
    const nT = res.img[0].length;
    const canvas = document.createElement('canvas');
    canvas.width = nT;
    canvas.height = nR;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const im = ctx.createImageData(nT, nR);
    const map = colormaps.rdbu;
    for (let r = 0; r < nR; r++)
      for (let t = 0; t < nT; t++) {
        const k = Math.max(0, Math.min(255, Math.round(((res.img[r][t] + res.lim) / (2 * res.lim)) * 255)));
        const o = (r * nT + t) * 4;
        im.data[o] = map[k * 3];
        im.data[o + 1] = map[k * 3 + 1];
        im.data[o + 2] = map[k * 3 + 2];
        im.data[o + 3] = 255;
      }
    ctx.putImageData(im, 0, 0);
    setHref(canvas.toDataURL());
  }, [res]);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  if (!tr || !res) return <p className="demo-note">Loading the ERP CORE P3 single trials…</p>;
  const times = Array.from(tr.times);
  const W = 640;
  const H = 320;
  const m = { top: 24, right: 74, bottom: 34, left: 58 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const sx = linearScale([times[0], times[times.length - 1]], [m.left, m.left + pw]);
  const nR = res.rows.length;
  const rowY = (i: number) => m.top + ((i + 0.5) / nR) * ph;
  const cb = niceTicks(-res.lim, res.lim, 4);
  const cbY = linearScale([-res.lim, res.lim], [m.top + ph, m.top]);
  const gid = 'vzimg-grad';
  const map = colormaps.rdbu;

  return (
    <div>
      <VZControls>
        <VZSeg label="Trials" options={[{ value: 'rare', label: 'Rare (targets)' }, { value: 'frequent', label: 'Frequent' }]} value={cond} onChange={setCond} />
        <VZSeg label="Sort the rows by" options={[{ value: 'recording', label: 'Participant, then trial' }, { value: 'rt', label: 'Response time' }]} value={order} onChange={setOrder} />
        <Slider label="Smoothing across trials (σ)" value={sigma} min={0} max={20} step={1} unit="trials" onChange={setSigma} />
        <Checkbox label="Mark the responses" checked={showRt} onChange={setShowRt} />
      </VZControls>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="ERP image of single trials">
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          Pz, {nR} {cond} trials from {res.nSubj} participants
        </text>
        {href && <image href={href} x={m.left} y={m.top} width={pw} height={ph} preserveAspectRatio="none" style={{ imageRendering: 'auto' }} />}
        <rect x={m.left} y={m.top} width={pw} height={ph} fill="none" stroke="var(--border)" />
        {showRt &&
          res.rows.map((r, i) =>
            r.rt !== null && r.rt / 1000 <= times[times.length - 1] && (nR < 1600 || i % 3 === 0) ? (
              <circle key={i} cx={sx(r.rt / 1000)} cy={rowY(i)} r={0.9} fill="var(--fig-ink)" opacity={0.75} />
            ) : null,
          )}
        <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={m.top + ph} stroke="var(--fig-ink)" strokeDasharray="3 3" />
        {niceTicks(times[0], times[times.length - 1], 6).map((v) => (
          <text key={v} x={sx(v)} y={m.top + ph + 16} className="tick" textAnchor="middle">{v}</text>
        ))}
        <text x={m.left + pw / 2} y={H - 4} className="label" textAnchor="middle">Time (s)</text>
        <text transform={`translate(16 ${m.top + ph / 2}) rotate(-90)`} className="label" textAnchor="middle">{order === 'rt' ? 'Trials, fastest at the top' : 'Trials, by participant'}</text>
        <defs>
          <linearGradient id={gid} x1="0" y1="1" x2="0" y2="0">
            {Array.from({ length: 11 }, (_, i) => {
              const k = Math.round((i / 10) * 255);
              return <stop key={i} offset={i / 10} stopColor={`rgb(${map[k * 3]},${map[k * 3 + 1]},${map[k * 3 + 2]})`} />;
            })}
          </linearGradient>
        </defs>
        <rect x={W - m.right + 14} y={m.top} width={11} height={ph} fill={`url(#${gid})`} stroke="var(--border)" />
        {cb.map((v) => (
          <text key={v} x={W - m.right + 29} y={cbY(v) + 4} className="tick">{v}</text>
        ))}
        <text x={W - m.right + 20} y={m.top - 6} className="tick" textAnchor="middle">µV</text>
      </svg>
      <LinePlot x={times} series={[{ y: Array.from(res.mean), color: 'var(--fig-pos)' }]} xLabel="Time (s)" yLabel="µV" vlines={[{ x: 0 }, ...(showRt && res.medianRt ? [{ x: res.medianRt / 1000, label: 'median RT' }] : [])]} title="Average of the same trials" height={170} />
      <div className="demo-readout">
        <span>
          {nR} trials · median response time {res.medianRt?.toFixed(0)} ms · colour limits ±{res.lim.toFixed(1)} µV (98th percentile of |values|)
        </span>
      </div>
      <p className="demo-note">
        Real data: the ERP CORE authors’ ICA-corrected single trials at Pz (P3 oddball), resampled to 128 Hz, baseline −200 to 0 ms, without the trials they flagged for
        artifacts. Dots: the button press of each trial. Smoothing averages each row with its neighbours (Gaussian weights), as the sigma argument of
        mne.viz.plot_epochs_image does; after sorting, neighbours are trials with similar response times.
      </p>
      <CodeBlock code={erpImageCode({ cond, order, sigma })} title="MNE-Python: plot_epochs_image for one participant" />
    </div>
  );
}
