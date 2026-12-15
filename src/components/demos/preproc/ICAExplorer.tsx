/**
 * Real data (ERP CORE, participant 13): an ICA decomposition computed in Python (MNE Picard, extended
 * Infomax equivalent, on a 1–100 Hz average-referenced copy of the whole recording; ICLabel
 * probabilities from mne-icalabel; data/scripts/make_ica_data.py). The browser applies it to the
 * 150 s excerpt (average reference, 0.1 Hz high-pass, as ICA.apply would): the reader inspects the
 * components, ticks the ones to remove and sees the channels, and the P3 to rare stimuli, before and after.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { eogBipolar, loadErpcoreRaw, rereference, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { mneFilter } from '../../../lib/dsp/pipelineFilter';
import { applyUnmixing, removeComponents } from '../../../lib/dsp/ica';
import { colormaps } from '../../../lib/dsp/colormaps';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { GRID, gridPoints } from '../foundations/HeadMap';
import { explorerCode } from './code/ica';

interface IcaMeta {
  n_components: number;
  channels: string[];
  unmixing: number[][];
  mixing: number[][];
  mean_uv: number[];
  explained_variance: number[];
  iclabel_classes: string[];
  iclabel: number[][];
  iclabel_label: string[];
  r_veog: number[];
  r_heog: number[];
  psd_freqs: number[];
  psd_db: number[][];
  fit_duration_s: number;
}

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
const HP = 0.1; // high-pass of the analysed copy (Hz)
const WIN = 10; // s shown
export const ICA_EXPLORER_DEFAULT_START = 18;
const SHOW = ['Fp1', 'Fp2', 'F7', 'F8', 'Fz', 'Cz', 'Pz', 'Oz'];
const ERP_CH = ['Fp1', 'Pz'];
const SHIFT = 0.026; // stimuli appeared 26 ms after their codes (Kappenman et al., 2021)
const GRID_PTS = gridPoints();
const icName = (k: number) => `ICA${String(k).padStart(3, '0')}`;
/** ERP CORE spells FP1/FP2; MNE (and this demo's labels) Fp1/Fp2. */
const toFile = (c: string) => (c === 'Fp1' ? 'FP1' : c === 'Fp2' ? 'FP2' : c);

function maskedSpline(u: Vec3[]) {
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2] / Math.hypot(e[0], e[1], e[2]))));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (10 * Math.PI) / 180));
  return splineMatrix(u, GRID_PTS.map((g) => (g && g[2] >= lim ? g : null)));
}

function maxAbs(v: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < v.length; i++) if (Number.isFinite(v[i])) m = Math.max(m, Math.abs(v[i]));
  return m || 1;
}

/** Small scalp map drawn on a canvas (same projection and colours as HeadMap). */
function Thumb(props: { values: Float64Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext('2d');
    if (!cv || !ctx) return;
    const off = document.createElement('canvas');
    off.width = GRID;
    off.height = GRID;
    const octx = off.getContext('2d');
    if (!octx) return;
    const img = octx.createImageData(GRID, GRID);
    const vmax = maxAbs(props.values);
    const map = colormaps.rdbu;
    for (let i = 0; i < GRID * GRID; i++) {
      const v = props.values[i];
      if (!Number.isFinite(v)) continue;
      const k = Math.max(0, Math.min(255, Math.round(((v + vmax) / (2 * vmax)) * 255)));
      img.data.set([map[k * 3], map[k * 3 + 1], map[k * 3 + 2], 255], i * 4);
    }
    octx.putImageData(img, 0, 0);
    const s = props.size * 2;
    cv.width = s;
    cv.height = s;
    ctx.clearRect(0, 0, s, s);
    ctx.drawImage(off, 0, 0, s, s);
    ctx.strokeStyle = getComputedStyle(cv).color || '#444';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(s / 2, s / 2, (s / 2) * (90 / 120), 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    const r = (s / 2) * (90 / 120);
    ctx.moveTo(s / 2 - 6, s / 2 - r + 1);
    ctx.lineTo(s / 2, s / 2 - r - 8);
    ctx.lineTo(s / 2 + 6, s / 2 - r + 1);
    ctx.stroke();
  }, [props.values, props.size]);
  return <canvas ref={ref} style={{ width: props.size, height: props.size, color: 'var(--text)', display: 'block', margin: '0 auto' }} aria-hidden="true" />;
}

function ClassBars(props: { classes: string[]; p: number[] }) {
  const W = 300;
  const row = 17;
  const lab = 96;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${row * props.classes.length + 22}`} role="img" aria-label="ICLabel probabilities">
      <text x={4} y={12} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>ICLabel probabilities</text>
      {props.classes.map((c, i) => {
        const y = 20 + i * row;
        const w = (W - lab - 44) * props.p[i];
        return (
          <g key={c}>
            <text x={lab - 6} y={y + 11} className="tick" textAnchor="end">{c}</text>
            <rect x={lab} y={y + 2} width={W - lab - 44} height={row - 5} fill="var(--bg-code, var(--bg-elev))" stroke="var(--border)" />
            <rect x={lab} y={y + 2} width={w} height={row - 5} fill={c === 'brain' ? 'var(--accent)' : 'var(--c-pitfall)'} />
            <text x={W - 40} y={y + 11} className="tick">{props.p[i].toFixed(2)}</text>
          </g>
        );
      })}
    </svg>
  );
}

interface Trace {
  name: string;
  before: Float64Array;
  after?: Float64Array;
  unit?: string;
  scale?: number;
}

/** Stacked traces of a window: before (grey) and after (accent). */
function Stacked(props: { traces: Trace[]; t0: number; sfreq: number; spacing: number }) {
  const { traces, t0, sfreq, spacing } = props;
  const W = 760;
  const L = 52;
  const R = 8;
  const rowH = 34;
  const H = rowH * traces.length + 30;
  const n = traces[0].before.length;
  const px = (W - L - R) / n;
  const k = rowH / spacing;
  const path = (y: Float64Array, row: number, scale: number) => {
    let m = 0;
    for (let i = 0; i < n; i++) m += y[i] / n;
    const yc = 14 + row * rowH + rowH / 2;
    let d = '';
    const step = Math.max(1, Math.floor(n / 1400));
    for (let i = 0; i < n; i += step) {
      const v = Math.max(-1.6 * rowH, Math.min(1.6 * rowH, (y[i] - m) * k * scale));
      d += `${i ? 'L' : 'M'}${(L + i * px).toFixed(1)},${(yc - v).toFixed(1)}`;
    }
    return d;
  };
  const ticks = Array.from({ length: WIN + 1 }, (_, i) => i);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Channels before and after removing components">
      <defs>
        <clipPath id="ica-ex-clip"><rect x={L} y={0} width={W - L - R} height={H - 22} /></clipPath>
      </defs>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={L + t * sfreq * px} x2={L + t * sfreq * px} y1={8} y2={H - 22} stroke="var(--border)" strokeDasharray="2 4" />
          <text x={L + t * sfreq * px} y={H - 8} className="tick" textAnchor={t === WIN ? 'end' : 'middle'}>{t0 + t}{t === WIN ? ' s' : ''}</text>
        </g>
      ))}
      {traces.map((tr, i) => (
        <g key={tr.name} clipPath="url(#ica-ex-clip)">
          <path d={path(tr.before, i, tr.scale ?? 1)} fill="none" stroke={tr.after ? 'var(--text-muted)' : 'var(--text)'} strokeWidth={tr.after ? 1.1 : 1} opacity={tr.after ? 0.55 : 0.9} />
          {tr.after && <path d={path(tr.after, i, 1)} fill="none" stroke="var(--accent)" strokeWidth={1.1} />}
        </g>
      ))}
      {traces.map((tr, i) => (
        <text key={tr.name} x={L - 6} y={14 + i * rowH + rowH / 2 + 4} className="tick" textAnchor="end" style={{ fontWeight: tr.unit ? 600 : 400 }}>{tr.name}</text>
      ))}
      <line x1={W - R - 2} x2={W - R - 2} y1={14} y2={14 + rowH} stroke="var(--text)" strokeWidth={2} />
      <text x={W - R - 6} y={14 + rowH / 2 + 4} className="tick" textAnchor="end">{spacing} µV</text>
    </svg>
  );
}

function rmsIn(x: Float64Array, i0: number, i1: number): number {
  let m = 0;
  for (let i = i0; i <= i1; i++) m += x[i] / (i1 - i0 + 1);
  let s = 0;
  for (let i = i0; i <= i1; i++) s += (x[i] - m) ** 2;
  return Math.sqrt(s / (i1 - i0 + 1));
}

/** Rare-stimulus average, −200 to 800 ms, baseline −200–0 ms (as mne.Epochs with baseline=(None, 0)). */
function rareErp(x: Float64Array, onsets: number[], sf: number) {
  const a = Math.round(-0.2 * sf);
  const b = Math.round(0.8 * sf);
  const out = new Float64Array(b - a + 1);
  let k = 0;
  for (const s of onsets) {
    if (s + a < 0 || s + b >= x.length) continue;
    let base = 0;
    for (let i = a; i <= 0; i++) base += x[s + i] / (1 - a);
    for (let i = a; i <= b; i++) out[i - a] += x[s + i] - base;
    k++;
  }
  for (let i = 0; i < out.length; i++) out[i] /= k;
  const times = Array.from(out, (_, i) => ((a + i) / sf) * 1000);
  let m = 0;
  let c = 0;
  for (let i = Math.ceil(0.3 * sf); i <= Math.floor(0.6 * sf); i++) (m += out[i - a]), c++;
  return { y: Array.from(out), times, mean: m / c, n: k };
}

export default function ICAExplorer() {
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [ica, setIca] = useState<IcaMeta | null>(null);
  const [error, setError] = useState('');
  const [drop, setDrop] = useState<number[] | null>(null);
  const [sel, setSel] = useState(0);
  const [start, setStart] = useState(ICA_EXPLORER_DEFAULT_START);

  useEffect(() => {
    loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e?.message ?? e)));
    fetch(`${BASE}/data/erpcore_ica.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`erpcore_ica.json: HTTP ${r.status}`);
        return r.json();
      })
      .then((m: IcaMeta) => {
        setIca(m);
        setDrop(m.iclabel_label.flatMap((l, k) => (l === 'eye' ? [k] : [])));
      }, (e) => setError(String(e?.message ?? e)));
  }, []);

  /** Average reference and 0.1 Hz high-pass (the analysed copy), sources of every component. */
  const base = useMemo(() => {
    if (!raw || !ica) return null;
    const ch = raw.meta.channels;
    const sf = raw.meta.sfreq;
    const ref = rereference(raw.data, ch, 'average');
    const X = ica.channels.map((c) => mneFilter(ref[ch.indexOf(c)], sf, HP, null));
    const { veog, heog } = eogBipolar(raw.data, ch);
    const S = applyUnmixing(ica.unmixing, ica.mean_uv, X);
    const mixing = ica.mixing.map((r) => Float64Array.from(r));
    const W = maskedSpline(raw.meta.u as Vec3[]);
    const maps = Array.from({ length: ica.n_components }, (_, k) => interpolate(W, ica.mixing.map((r) => r[k])));
    const rare = raw.meta.events.filter((e) => e.type === 'rare').map((e) => e.sample + Math.round(SHIFT * sf));
    return {
      sf, X, S, mixing, maps, rare,
      veog: mneFilter(veog, sf, HP, null),
      heog: mneFilter(heog, sf, HP, null),
      u: raw.meta.u as Vec3[],
    };
  }, [raw, ica]);

  const clean = useMemo(() => {
    if (!base || !drop) return null;
    return removeComponents(base.X, base.mixing, base.S, drop);
  }, [base, drop]);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  if (!ica || !base || !clean || !drop) return <p className="demo-note">Loading the recording and its ICA decomposition…</p>;

  const sf = base.sf;
  const ci = (c: string) => ica.channels.indexOf(toFile(c));
  const i0 = Math.round(start * sf);
  const i1 = Math.min(base.X[0].length - 1, i0 + WIN * sf - 1);
  const cut = (x: Float64Array) => x.subarray(i0, i1 + 1);
  const selSrc = base.S[sel];
  const srcScale = 60 / 3; // the source is in SD units: 3 SD per row of 60 µV
  const traces: Trace[] = [
    { name: 'VEOG', before: cut(base.veog) },
    { name: 'HEOG', before: cut(base.heog) },
    ...SHOW.map((c) => ({ name: c, before: cut(base.X[ci(c)]), after: cut(clean[ci(c)]) })),
    { name: icName(sel), before: cut(selSrc), unit: 'SD', scale: srcScale },
  ];
  const toggle = (k: number, on: boolean) => setDrop((d) => (on ? [...(d ?? []), k].sort((a, b) => a - b) : (d ?? []).filter((x) => x !== k)));
  const erps = ERP_CH.map((c) => ({ c, before: rareErp(base.X[ci(c)], base.rare, sf), after: rareErp(clean[ci(c)], base.rare, sf) }));
  const rms = ['Fp1', 'Fz', 'Pz'].map((c) => ({ c, before: rmsIn(base.X[ci(c)], i0, i1), after: rmsIn(clean[ci(c)], i0, i1) }));
  const label = (k: number) => ica.iclabel_label[k];
  const pTop = (k: number) => Math.max(...ica.iclabel[k]);
  const presets = {
    eye: ica.iclabel_label.flatMap((l, k) => (l === 'eye' ? [k] : [])),
    artifact: ica.iclabel_label.flatMap((l, k) => (l !== 'brain' && l !== 'other' ? [k] : [])),
  };
  const selMapMax = maxAbs(base.maps[sel]);

  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.6rem' }}>
        <button className="demo-button" type="button" onClick={() => setDrop(presets.eye)}>Tick ICLabel ‘eye’</button>
        <button className="demo-button" type="button" onClick={() => setDrop(presets.artifact)}>Tick everything but ‘brain’ and ‘other’</button>
        <button className="demo-button" type="button" onClick={() => setDrop([])}>Untick all</button>
      </div>
      <div className="demo-panel-title">{ica.n_components} components (click one to inspect it; tick to remove)</div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(78px, 1fr))', gap: '0.35rem', margin: '0.3rem 0 0.8rem' }}>
        {Array.from({ length: ica.n_components }, (_, k) => {
          const on = drop.includes(k);
          return (
            <div key={k} style={{ border: `2px solid ${k === sel ? 'var(--accent)' : 'var(--border)'}`, borderRadius: 6, padding: '0.2rem 0.1rem', background: on ? 'var(--bg-elev)' : 'transparent', textAlign: 'center', fontSize: '0.72rem', lineHeight: 1.2 }}>
              <button type="button" onClick={() => setSel(k)} aria-pressed={k === sel} title={`Inspect ${icName(k)}`} style={{ all: 'unset', cursor: 'pointer', display: 'block', width: '100%' }}>
                <Thumb values={base.maps[k]} size={56} />
                <div style={{ fontWeight: 600 }}>{icName(k)}</div>
                <div style={{ color: label(k) === 'brain' ? 'var(--text-muted)' : 'var(--c-pitfall)' }}>{label(k)} {pTop(k).toFixed(2)}</div>
              </button>
              <label style={{ display: 'inline-flex', gap: '0.2rem', alignItems: 'center', cursor: 'pointer', textDecoration: on ? 'line-through' : 'none' }}>
                <input type="checkbox" checked={on} onChange={(e) => toggle(k, e.target.checked)} aria-label={`Remove ${icName(k)}`} />
                remove
              </label>
            </div>
          );
        })}
      </div>

      <div className="demo-pair">
        <div>
          <HeadMap values={base.maps[sel]} vmax={selMapMax} unit="µV/SD" electrodes={base.u.map((u, i) => ({ u, name: ica.channels[i] }))} title={`${icName(sel)}: scalp pattern`} />
        </div>
        <div>
          <ClassBars classes={ica.iclabel_classes} p={ica.iclabel[sel]} />
          <LinePlot
            x={ica.psd_freqs}
            series={[{ y: ica.psd_db[sel], label: icName(sel) }]}
            xLabel="Frequency (Hz)"
            yLabel="Power (dB)"
            height={200}
            width={380}
            title="Power spectrum (1–100 Hz copy)"
          />
        </div>
      </div>
      <div className="demo-readout">
        {icName(sel)}: {fmt(100 * ica.explained_variance[sel], 1)}% of the variance of the fitted data · correlation with VEOG {fmt(ica.r_veog[sel], 2)}, with HEOG {fmt(ica.r_heog[sel], 2)} · ICLabel: {label(sel)} ({pTop(sel).toFixed(2)})
      </div>

      <div className="demo-controls">
        <Slider label="Window start" value={start} min={0} max={140} step={1} unit="s" onChange={setStart} />
        <Checkbox label={`Remove ${icName(sel)}`} checked={drop.includes(sel)} onChange={(v) => toggle(sel, v)} />
      </div>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <div style={{ minWidth: 560 }}>
          <Stacked traces={traces} t0={start} sfreq={sf} spacing={60} />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>before (average reference, 0.1 Hz high-pass)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>after removing {drop.length ? drop.map(icName).join(', ') : 'nothing'}</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>bipolar EOG, and the time course of {icName(sel)} (3 SD per row)</span>
      </div>
      <div className="demo-readout">
        RMS from {start} to {start + WIN} s: {rms.map((r) => `${r.c} ${fmt(r.before, 1)} → ${fmt(r.after, 1)} µV`).join(' · ')}
      </div>

      <div className="demo-pair">
        {erps.map((e) => (
          <LinePlot
            key={e.c}
            x={e.before.times}
            series={[
              { y: e.before.y, label: 'before', color: 'var(--text-muted)', dashed: true },
              { y: e.after.y, label: 'after', color: 'var(--accent)' },
            ]}
            spans={[{ x0: 300, x1: 600 }]}
            vlines={[{ x: 0 }]}
            xLabel="Time from rare stimulus (ms)"
            yLabel="µV"
            height={230}
            width={380}
            title={`${e.c}: average of ${e.before.n} rare trials`}
          />
        ))}
      </div>
      <div className="demo-readout">
        Rare-stimulus ERP, mean 300–600 ms: {erps.map((e) => `${e.c} ${fmt(e.before.mean, 1)} → ${fmt(e.after.mean, 1)} µV`).join(' · ')}
      </div>
      <p className="demo-note">
        Real data: ERP CORE participant 13 (Kappenman et al., 2021), 150 s of the P3 task. The decomposition was
        fitted in MNE-Python on the whole recording ({Math.round(ica.fit_duration_s)} s, average reference, 1–100 Hz copy,
        Picard with the extended Infomax settings) and labelled with ICLabel; the browser applies the exported matrices.
      </p>
      <CodeBlock code={explorerCode({ drop, winStart: start, winLen: WIN })} title="MNE-Python: fit, label and apply ICA on this recording" />
    </div>
  );
}
