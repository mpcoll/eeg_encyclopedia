/**
 * Simulated test–retest data: two sessions of the same participants, with measurement error and a
 * systematic shift between sessions. Shows how Pearson's r, ICC(1), ICC(2,1) (absolute agreement)
 * and ICC(3,1) (consistency) respond to the shift.
 */
import { useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { icc, pearson } from '../../../lib/dsp/reliability';
import { Slider, px } from '../ui';
import CodeBlock from '../CodeBlock';
import { iccCode } from './code/reliability';

export default function RLIcc() {
  const [n, setN] = useState(30);
  const [errSd, setErrSd] = useState(0.6);
  const [shift, setShift] = useState(0.8);
  const [seed, setSeed] = useState(1);

  const d = useMemo(() => {
    const g = gaussian(rng(seed));
    const s1: number[] = [];
    const s2: number[] = [];
    for (let i = 0; i < n; i++) {
      const t = g();
      s1.push(t + errSd * g());
      s2.push(t + shift + errSd * g());
    }
    return {
      s1,
      s2,
      r: pearson(s1, s2),
      icc: icc(s1.map((v, i) => [v, s2[i]])),
    };
  }, [n, errSd, shift, seed]);

  const W = 640;
  const H = 300;
  const m = { l: 50, r: 200, t: 10, b: 40 };
  const all = [...d.s1, ...d.s2];
  const lo = Math.floor(Math.min(...all)) - 0.5;
  const hi = Math.ceil(Math.max(...all)) + 0.5;
  const size = Math.min(W - m.l - m.r, H - m.t - m.b);
  const sx = (v: number) => px(m.l + ((v - lo) / (hi - lo)) * size);
  const sy = (v: number) => px(m.t + size - ((v - lo) / (hi - lo)) * size);
  const ticks: number[] = [];
  for (let v = Math.ceil(lo); v <= hi; v++) ticks.push(v);
  const popRel = 1 / (1 + errSd * errSd);
  const rows: [string, number][] = [
    ['Pearson r', d.r],
    ['ICC(1)', d.icc.icc1],
    ['ICC(2,1) agreement', d.icc.icc2],
    ['ICC(3,1) consistency', d.icc.icc3],
  ];
  const tx = m.l + size + 24;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participants" value={n} min={10} max={200} step={10} onChange={setN} />
        <Slider label="Measurement error SD" value={errSd} min={0} max={1.5} step={0.05} format={(v) => v.toFixed(2)} onChange={setErrSd} />
        <Slider label="Shift in session 2" value={shift} min={0} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setShift} />
        <div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            New sample
          </button>
        </div>
      </div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Scatter plot of session 2 against session 1 scores, with the identity line, and the four reliability coefficients">
        {ticks.map((v) => (
          <g key={v}>
            <line x1={sx(lo)} x2={sx(hi)} y1={sy(v)} y2={sy(v)} className="grid" />
            <line x1={sx(v)} x2={sx(v)} y1={sy(lo)} y2={sy(hi)} className="grid" />
            <text x={sx(lo) - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {v < 0 ? `−${-v}` : v}
            </text>
            <text x={sx(v)} y={sy(lo) + 16} className="tick" textAnchor="middle">
              {v < 0 ? `−${-v}` : v}
            </text>
          </g>
        ))}
        <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} stroke="var(--text-muted)" strokeDasharray="5 4" />
        {d.s1.map((v, i) => (
          <circle key={i} cx={sx(v)} cy={sy(d.s2[i])} r={3.5} fill="var(--accent)" opacity={0.75} />
        ))}
        <text x={m.l + size / 2} y={H - 6} className="label" textAnchor="middle">
          Session 1
        </text>
        <text transform={`translate(14 ${m.t + size / 2}) rotate(-90)`} className="label" textAnchor="middle">
          Session 2
        </text>
        {rows.map(([label, v], i) => (
          <g key={label}>
            <text x={tx} y={m.t + 30 + i * 46} className="tick">
              {label}
            </text>
            <rect x={tx} y={m.t + 36 + i * 46} width={150} height={10} fill="var(--bg-muted)" />
            <rect x={tx} y={m.t + 36 + i * 46} width={Math.max(0, 150 * v)} height={10} fill={i === 2 ? 'var(--c-pitfall)' : 'var(--accent)'} />
            <text x={tx + 156} y={m.t + 45 + i * 46} className="tick">
              {v < 0 ? `−${Math.abs(v).toFixed(2)}` : v.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={tx} y={m.t + 30 + 4 * 46} className="tick">
          population reliability {popRel.toFixed(2)}
        </text>
      </svg>
      <p className="demo-note">
        Each dot is a participant’s score in two sessions (true-score SD 1); the dashed line is perfect agreement. Every participant has the same true score in both sessions, plus
        independent measurement error, and session 2 adds the same shift to everyone (practice, fatigue, a different cap). Population reliability: true-score variance ÷ total
        variance = 1 ÷ (1 + error SD²).
      </p>
      <div className="demo-readout">
        <span>
          With a shift of {shift.toFixed(1)}, Pearson’s r ({d.r.toFixed(2)}) and the consistency ICC(3,1) ({d.icc.icc3.toFixed(2)}) ignore it; the absolute-agreement ICC(2,1) (
          {d.icc.icc2.toFixed(2)}) and the one-way ICC(1) ({d.icc.icc1.toFixed(2)}) count it as disagreement. Averaging both sessions, ICC(3,k) = {d.icc.icc3k.toFixed(2)}.
        </span>
      </div>
      <CodeBlock code={iccCode({ n, errSd, shift, seed })} note="pingouin.intraclass_corr labels ICC(2,1) as ICC(A,1) and ICC(3,1) as ICC(C,1). It gives the same coefficients as the demo for the same data (checked in the tests); the random draws differ." />
    </div>
  );
}
