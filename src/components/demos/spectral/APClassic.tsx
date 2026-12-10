/**
 * Classic result, simulated: age-related flattening of the power spectrum (after Voytek et al., 2015).
 * Two simulated groups differ in aperiodic exponent (a rotation of the spectrum) and optionally in
 * alpha peak height. Compares classic alpha band power with specparam's exponent and periodic alpha,
 * and the exponent from specparam with a simple log-log line fit.
 */
import { useEffect, useMemo, useState } from 'react';
import { specparam } from '../../../lib/dsp/specparam';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { classicCode } from './code/aperiodic';

const FREQS = Array.from({ length: 89 }, (_, i) => 1 + 0.5 * i); // 1–45 Hz
const BASE = { exponent: 1.4, offset: 2.0, expSd: 0.2, offSd: 0.1, alphaH: 0.6, noise: 0.05 };
const PIVOT = 20;
const FIT_IDX = FREQS.map((f, i) => (f >= 2 && f <= 40 ? i : -1)).filter((i) => i >= 0);
const ALPHA_IDX = FREQS.map((f, i) => (f >= 8 && f < 13 ? i : -1)).filter((i) => i >= 0); // COBIDAS MEEG alpha: 8 to <13 Hz

function rng(seed: number) {
  let a = seed >>> 0;
  const uni = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - uni())) * Math.cos(2 * Math.PI * uni());
}

function lineExponent(log: number[]): number {
  const xs = FIT_IDX.map((i) => Math.log10(FREQS[i]));
  const ys = FIT_IDX.map((i) => log[i]);
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let sxy = 0;
  let sxx = 0;
  xs.forEach((x, j) => {
    sxy += (x - mx) * (ys[j] - my);
    sxx += (x - mx) ** 2;
  });
  return -sxy / sxx;
}

const signed = (v: number) => (Math.abs(v) < 1e-9 ? '0' : `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(2)}`);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
function tTest(a: number[], b: number[]) {
  const ma = mean(a);
  const mb = mean(b);
  const va = a.reduce((s, x) => s + (x - ma) ** 2, 0);
  const vb = b.reduce((s, x) => s + (x - mb) ** 2, 0);
  const sp = Math.sqrt((va + vb) / (a.length + b.length - 2));
  return { t: (ma - mb) / (sp * Math.sqrt(1 / a.length + 1 / b.length)), d: (ma - mb) / sp };
}

type Estimator = 'specparam' | 'line';
interface Person {
  log: number[];
  band: number;
  exponent: number;
  alphaPw: number;
}

export default function APClassic() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [n, setN] = useState(20);
  const [dExp, setDExp] = useState(0.4);
  const [dAlpha, setDAlpha] = useState(0);
  const [estimator, setEstimator] = useState<Estimator>('specparam');
  const [seed, setSeed] = useState(1);

  const sim = useMemo(() => {
    if (!ready) return null;
    const g = rng(seed * 7919);
    const make = (exp: number, off: number, alpha: number): Person[] =>
      Array.from({ length: n }, () => {
        const e = exp + BASE.expSd * g();
        const o = off + (e - exp) * Math.log10(PIVOT) + BASE.offSd * g(); // individual differences are rotations too
        const h = Math.max(alpha + 0.1 * g(), 0);
        const log = FREQS.map((f) => o - e * Math.log10(f) + h * Math.exp(-((f - 10) ** 2) / 2) + BASE.noise * g());
        const band = Math.log10(mean(ALPHA_IDX.map((i) => 10 ** log[i])));
        return { log, band, exponent: NaN, alphaPw: NaN };
      });
    return {
      younger: make(BASE.exponent, BASE.offset, BASE.alphaH),
      older: make(BASE.exponent - dExp, BASE.offset - dExp * Math.log10(PIVOT), BASE.alphaH + dAlpha),
    };
  }, [ready, n, dExp, dAlpha, seed]);

  const res = useMemo(() => {
    if (!sim) return null;
    const est = (p: Person): Person => {
      if (estimator === 'line') return { ...p, exponent: lineExponent(p.log), alphaPw: NaN };
      const r = specparam(FIT_IDX.map((i) => FREQS[i]), FIT_IDX.map((i) => p.log[i]), { peakWidthLimits: [1, 8], maxNPeaks: 4, minPeakHeight: 0.1 });
      const alpha = r.peaks.filter((k) => k.cf >= 8 && k.cf < 13);
      return { ...p, exponent: r.aperiodic.exponent, alphaPw: alpha.length ? Math.max(...alpha.map((k) => k.pw)) : 0 };
    };
    const y = sim.younger.map(est);
    const o = sim.older.map(est);
    const avg = (g: Person[]) => FREQS.map((_, i) => mean(g.map((p) => p.log[i])));
    const stat = (k: 'band' | 'exponent' | 'alphaPw') => ({
      y: mean(y.map((p) => p[k])),
      o: mean(o.map((p) => p[k])),
      ...tTest(o.map((p) => p[k]), y.map((p) => p[k])),
    });
    return { y, o, meanY: avg(y), meanO: avg(o), band: stat('band'), exponent: stat('exponent'), alphaPw: estimator === 'specparam' ? stat('alphaPw') : null };
  }, [sim, estimator]);

  const controls = (
    <>
      <div className="demo-controls">
        <Slider label="Exponent: older minus younger" value={-dExp} min={-0.6} max={0} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => setDExp(-v)} />
        <Slider label="Alpha peak: older minus younger" value={dAlpha} min={-0.4} max={0.2} step={0.05} format={(v) => v.toFixed(2)} unit="log10" onChange={setDAlpha} />
      </div>
      <div className="demo-controls">
        <Segmented<string> label="Participants per group" value={String(n)} onChange={(v) => setN(Number(v))} options={[{ value: '10', label: '10' }, { value: '20', label: '20' }, { value: '40', label: '40' }]} />
        <Segmented<Estimator> label="Exponent from" value={estimator} onChange={setEstimator} options={[{ value: 'specparam', label: 'specparam' }, { value: 'line', label: 'Log-log line, 2–40 Hz' }]} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>New sample</button>
        </div>
      </div>
    </>
  );
  const code = <CodeBlock code={classicCode({ n, dExp, dAlpha, pivot: PIVOT, seed, estimator }, BASE)} title="NumPy + specparam equivalent of the current settings" note="The browser and NumPy draw different random numbers, so individual values differ; the group pattern is the same." />;

  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Simulating…</p>
        {code}
      </div>
    );

  const Y = 'var(--accent)';
  const O = 'var(--c-pitfall)';
  const tTxt = (s: { t: number }) => `t(${2 * n - 2}) = ${s.t.toFixed(1).replace("-", "−")}`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Group-average spectra (simulated), log-log axes</div>
      <LinePlot
        x={FREQS}
        xLog
        xDomain={[1, 45]}
        height={240}
        xLabel="Frequency (Hz)"
        yLabel="log10 µV²/Hz"
        spans={[{ x0: 8, x1: 13, label: 'alpha', color: 'var(--text-muted)' }]}
        vlines={dExp > 0 ? [{ x: PIVOT, label: 'pivot' }] : undefined}
        series={[
          { y: res.meanY, color: Y },
          { y: res.meanO, color: O },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: Y }}>younger ({n})</span>
        <span style={{ ['--sw' as string]: O }}>older ({n})</span>
      </div>
      <Strip
        younger={res.y.map((p) => p.exponent)}
        older={res.o.map((p) => p.exponent)}
        label={estimator === 'specparam' ? 'Aperiodic exponent (specparam, 2–40 Hz)' : 'Exponent (minus the slope of a log-log line, 2–40 Hz)'}
        colors={[Y, O]}
      />
      <div className="demo-readout">
        <span>
          alpha band power (8 to &lt;13 Hz, log10): younger <b>{res.band.y.toFixed(2)}</b>, older <b>{res.band.o.toFixed(2)}</b>, {tTxt(res.band)}
        </span>
      </div>
      <div className="demo-readout">
        <span>
          exponent: younger <b>{res.exponent.y.toFixed(2)}</b>, older <b>{res.exponent.o.toFixed(2)}</b>, {tTxt(res.exponent)} (simulated difference {signed(-dExp)})
        </span>
      </div>
      {res.alphaPw && (
        <div className="demo-readout">
          <span>
            alpha peak above the 1/f (specparam PW): younger <b>{res.alphaPw.y.toFixed(2)}</b>, older <b>{res.alphaPw.o.toFixed(2)}</b>, {tTxt(res.alphaPw)} (simulated difference {signed(dAlpha)})
          </span>
        </div>
      )}
      {code}
    </div>
  );
}

/** One dot per participant, per group. */
function Strip(props: { younger: number[]; older: number[]; label: string; colors: [string, string] }) {
  const W = 640;
  const H = 120;
  const m = { left: 70, right: 14, top: 22, bottom: 30 };
  const all = [...props.younger, ...props.older];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const pad = (hi - lo) * 0.08 || 0.1;
  const sx = (v: number) => m.left + ((v - (lo - pad)) / (hi - lo + 2 * pad)) * (W - m.left - m.right);
  const rows = [
    { name: 'younger', v: props.younger, y: m.top + 18, c: props.colors[0] },
    { name: 'older', v: props.older, y: m.top + 52, c: props.colors[1] },
  ];
  const ticks: number[] = [];
  const step = (hi - lo + 2 * pad) > 1 ? 0.2 : 0.1;
  for (let t = Math.ceil((lo - pad) / step) * step; t <= hi + pad; t += step) ticks.push(Number(t.toFixed(2)));
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.label}>
      <text x={m.left} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{props.label}</text>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={sx(t)} x2={sx(t)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(t)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{t}</text>
        </g>
      ))}
      {rows.map((r) => (
        <g key={r.name}>
          <text x={m.left - 8} y={r.y + 4} className="tick" textAnchor="end">{r.name}</text>
          {r.v.map((v, i) => (
            <circle key={i} cx={sx(v)} cy={r.y + ((i % 5) - 2) * 3} r={3.5} fill={r.c} opacity={0.7} />
          ))}
          <line x1={sx(mean(r.v))} x2={sx(mean(r.v))} y1={r.y - 12} y2={r.y + 12} stroke="var(--text)" strokeWidth={2} />
        </g>
      ))}
    </svg>
  );
}
