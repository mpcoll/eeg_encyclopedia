/**
 * Simulated: two sources (blinks and an alpha rhythm) mixed into two channels. PCA finds orthogonal
 * axes of maximal variance; ICA finds the (non-orthogonal) directions along which the data are
 * least Gaussian, which are the sources' scalp patterns. With two Gaussian sources ICA has nothing
 * to go on.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { correlation, fastica, kurtosis, matMul, pca } from '../../../lib/dsp/ica';
import { UNMIX_SFREQ, unmixChannels, unmixSources, type SourceKind } from './icaSim';
import { unmixCode } from './code/ica';

type View = 'channels' | 'whitened' | 'sources';
const BLINK = 'var(--c-pitfall)';
const ALPHA = 'var(--accent)';
const MUTED = 'var(--text-muted)';

/** Match recovered signals to the true sources: order and sign that maximize |r|. */
function match(trueS: Float64Array[], got: Float64Array[]) {
  const r = trueS.map((s) => got.map((g) => correlation(s, g)));
  const straight = Math.abs(r[0][0]) + Math.abs(r[1][1]);
  const swapped = Math.abs(r[0][1]) + Math.abs(r[1][0]);
  const order = straight >= swapped ? [0, 1] : [1, 0];
  const sign = order.map((k, i) => Math.sign(r[i][k]) || 1);
  return { order, sign, r: order.map((k, i) => Math.abs(r[i][k])) };
}

function unitVar(x: Float64Array, sign = 1): number[] {
  const n = x.length;
  const m = x.reduce((s, v) => s + v, 0) / n;
  const sd = Math.sqrt(x.reduce((s, v) => s + (v - m) ** 2, 0) / n) || 1;
  return Array.from(x, (v) => (sign * (v - m)) / sd);
}

function Scatter(props: {
  x: Float64Array;
  y: Float64Array;
  lines: { dx: number; dy: number; color: string; dash?: string; label?: string; width?: number }[];
  xLabel: string;
  yLabel: string;
  equal: boolean;
}) {
  const { x, y, lines, xLabel, yLabel } = props;
  const W = 400;
  const H = 360;
  const m = { top: 10, right: 12, bottom: 40, left: 52 };
  let mx = 0;
  let my = 0;
  for (let i = 0; i < x.length; i++) {
    mx = Math.max(mx, Math.abs(x[i]));
    my = Math.max(my, Math.abs(y[i]));
  }
  if (props.equal) mx = my = Math.max(mx, my);
  mx *= 1.05;
  my *= 1.05;
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const sx = linearScale([-mx, mx], [m.left, m.left + pw]);
  const sy = linearScale([-my, my], [m.top + ph, m.top]);
  const xt = niceTicks(-mx, mx, 4);
  const yt = niceTicks(-my, my, 4);
  const step = Math.max(1, Math.floor(x.length / 900));
  const clipId = useMemo(() => `ic-${Math.random().toString(36).slice(2)}`, []);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} vs ${xLabel}`}>
      <defs>
        <clipPath id={clipId}>
          <rect x={m.left} y={m.top} width={pw} height={ph} />
        </clipPath>
      </defs>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={m.left + pw} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {xt.map((v) => (
        <g key={`x${v}`}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={m.top + ph} className="grid" />
          <text x={sx(v)} y={m.top + ph + 16} className="tick" textAnchor="middle">{v}</text>
        </g>
      ))}
      <g clipPath={`url(#${clipId})`}>
        {Array.from({ length: Math.ceil(x.length / step) }, (_, k) => k * step).map((i) => (
          <circle key={i} cx={sx(x[i])} cy={sy(y[i])} r={1.6} fill="var(--text)" opacity={0.3} />
        ))}
        {lines.map((l, i) => {
          const L = 4 * Math.max(mx, my);
          const n = Math.hypot(l.dx, l.dy) || 1;
          return (
            <line
              key={i}
              x1={sx((-l.dx / n) * L)}
              y1={sy((-l.dy / n) * L)}
              x2={sx((l.dx / n) * L)}
              y2={sy((l.dy / n) * L)}
              stroke={l.color}
              strokeWidth={l.width ?? 2}
              strokeDasharray={l.dash}
            />
          );
        })}
      </g>
      <text x={m.left + pw / 2} y={H - 6} className="label" textAnchor="middle">{xLabel}</text>
      <text transform={`translate(14 ${m.top + ph / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
    </svg>
  );
}

export default function ICAUnmixing() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [kind, setKind] = useState<SourceKind>('blink-alpha');
  const [blinkBack, setBlinkBack] = useState(0.3);
  const [alphaFront, setAlphaFront] = useState(0.5);
  const [view, setView] = useState<View>('channels');

  const res = useMemo(() => {
    if (!ready) return null;
    const S = unmixSources(kind);
    const X = unmixChannels(S, blinkBack, alphaFront);
    const ica = fastica(X, { seed: 1, maxIter: 1000, tol: 1e-8 });
    const p = pca(X);
    const Xc = X.map((r, i) => r.map((v) => v - p.mean[i]));
    const pcs = matMul(
      [0, 1].map((k) => Float64Array.from([p.components[0][k], p.components[1][k]])),
      Xc,
    );
    const mi = match(S, ica.sources);
    const mp = match(S, pcs);
    // Whitened data and the true patterns seen in the whitened space (K a).
    const Z = matMul(ica.K, Xc);
    const Kt = (a: number[]) => [ica.K[0][0] * a[0] + ica.K[0][1] * a[1], ica.K[1][0] * a[0] + ica.K[1][1] * a[1]];
    const trueA = [
      [1, blinkBack],
      [alphaFront, 1],
    ];
    const angle = (Math.acos(Math.abs(trueA[0][0] * trueA[1][0] + trueA[0][1] * trueA[1][1]) / (Math.hypot(...trueA[0]) * Math.hypot(...trueA[1]))) * 180) / Math.PI;
    const estA = mi.order.map((k) => [ica.mixing[0][k], ica.mixing[1][k]]);
    return { S, X, ica, pcs, mi, mp, Z, Kt, trueA, estA, pcDir: [0, 1].map((k) => [p.components[0][k], p.components[1][k]]), angle, kurt: mi.order.map((k) => kurtosis(ica.sources[k])) };
  }, [ready, kind, blinkBack, alphaFront]);

  const controls = (
    <div className="demo-controls">
      <Segmented<SourceKind>
        label="Sources"
        options={[
          { value: 'blink-alpha', label: 'Blinks + alpha' },
          { value: 'gaussian', label: 'Two Gaussian noises' },
        ]}
        value={kind}
        onChange={setKind}
      />
      <Slider label="Source 1 (blinks) at O1" value={blinkBack} min={0} max={0.9} step={0.05} format={(v) => `× ${v.toFixed(2)}`} onChange={setBlinkBack} />
      <Slider label="Source 2 (alpha) at Fp1" value={alphaFront} min={0} max={0.9} step={0.05} format={(v) => `× ${v.toFixed(2)}`} onChange={setAlphaFront} />
    </div>
  );
  const code = <CodeBlock code={unmixCode({ kind, blinkBack, alphaFront })} title="MNE-Python equivalent of the current settings" />;
  if (!res)
    return (
      <div>
        {controls}
        {code}
      </div>
    );

  const { S, X, ica, pcs, mi, mp, Z, Kt, trueA, estA, pcDir } = res;
  const name = kind === 'gaussian' ? ['source 1', 'source 2'] : ['blinks', 'alpha'];
  let scatter;
  if (view === 'channels')
    scatter = (
      <Scatter
        x={X[0]}
        y={X[1]}
        equal
        xLabel="Fp1 (µV)"
        yLabel="O1 (µV)"
        lines={[
          { dx: pcDir[0][0], dy: pcDir[0][1], color: MUTED, dash: '2 3', width: 1.5 },
          { dx: pcDir[1][0], dy: pcDir[1][1], color: MUTED, dash: '2 3', width: 1.5 },
          { dx: trueA[0][0], dy: trueA[0][1], color: BLINK, dash: '6 4', width: 1.2 },
          { dx: trueA[1][0], dy: trueA[1][1], color: ALPHA, dash: '6 4', width: 1.2 },
          { dx: estA[0][0], dy: estA[0][1], color: BLINK },
          { dx: estA[1][0], dy: estA[1][1], color: ALPHA },
        ]}
      />
    );
  else if (view === 'whitened') {
    const k0 = Kt(trueA[0]);
    const k1 = Kt(trueA[1]);
    const w = mi.order.map((k) => ica.W[k]);
    scatter = (
      <Scatter
        x={Z[0]}
        y={Z[1]}
        equal
        xLabel="whitened 1"
        yLabel="whitened 2"
        lines={[
          { dx: k0[0], dy: k0[1], color: BLINK, dash: '6 4', width: 1.2 },
          { dx: k1[0], dy: k1[1], color: ALPHA, dash: '6 4', width: 1.2 },
          { dx: w[0][0], dy: w[0][1], color: BLINK },
          { dx: w[1][0], dy: w[1][1], color: ALPHA },
        ]}
      />
    );
  } else {
    const a = ica.sources[mi.order[0]].map((v) => v * mi.sign[0]);
    const b = ica.sources[mi.order[1]].map((v) => v * mi.sign[1]);
    scatter = <Scatter x={a} y={b} equal xLabel={`ICA component matched to ${name[0]}`} yLabel={`… matched to ${name[1]}`} lines={[]} />;
  }

  // Time courses: a 6 s window, every signal scaled to unit variance and stacked.
  const i0 = 0;
  const i1 = 6 * UNMIX_SFREQ;
  const t = Array.from({ length: i1 - i0 }, (_, i) => (i0 + i) / UNMIX_SFREQ);
  const win = (y: number[]) => y.slice(i0, i1);
  const stack = (sig: Float64Array[], order: number[], sign: number[]) => [
    { y: win(unitVar(sig[order[0]], sign[0])).map((v) => v + 3.5), color: BLINK },
    { y: win(unitVar(sig[order[1]], sign[1])).map((v) => v - 3.5), color: ALPHA },
  ];
  const yDom: [number, number] = [-8, 12];
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <Segmented<View>
            label="Scatter plot of"
            options={[
              { value: 'channels', label: 'Channels' },
              { value: 'whitened', label: 'Whitened' },
              { value: 'sources', label: 'ICA output' },
            ]}
            value={view}
            onChange={setView}
          />
          {scatter}
          <div className="demo-legend">
            {view !== 'sources' && <span style={{ ['--sw' as string]: BLINK }}>{name[0]}: true (dashed), ICA (solid)</span>}
            {view !== 'sources' && <span style={{ ['--sw' as string]: ALPHA }}>{name[1]}: true (dashed), ICA (solid)</span>}
            {view === 'channels' && <span style={{ ['--sw' as string]: MUTED }}>PCA axes (dotted)</span>}
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Time courses (first 6 s, each scaled to unit variance)</div>
          <LinePlot x={t} width={400} height={130} yDomain={yDom} title="True sources" series={stack(S, [0, 1], [1, 1])} />
          <LinePlot x={t} width={400} height={130} yDomain={yDom} title="PCA components" series={stack(pcs, mp.order, mp.sign)} />
          <LinePlot x={t} width={400} height={150} yDomain={yDom} title="ICA components" xLabel="Time (s)" series={stack(ica.sources, mi.order, mi.sign)} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          angle between the two scalp patterns <b>{fmt(res.angle, 2)}°</b>
        </span>
        <span>
          PCA vs truth: r = <b>{mp.r[0].toFixed(3)}</b> ({name[0]}), <b>{mp.r[1].toFixed(3)}</b> ({name[1]})
        </span>
        <span>
          ICA vs truth: r = <b>{mi.r[0].toFixed(3)}</b> ({name[0]}), <b>{mi.r[1].toFixed(3)}</b> ({name[1]})
        </span>
        <span>
          kurtosis of the ICA components <b>{res.kurt[0].toFixed(1)}</b>, <b>{res.kurt[1].toFixed(1)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated: 20 s at {UNMIX_SFREQ} Hz. Fp1 = blinks + {alphaFront.toFixed(2)} × alpha; O1 = {blinkBack.toFixed(2)} × blinks + alpha; plus 2 µV of
        independent noise on each channel. ICA: symmetric FastICA (logcosh) after PCA whitening. r is the absolute correlation between each true source
        and the best-matching component.
      </p>
      {code}
    </div>
  );
}

