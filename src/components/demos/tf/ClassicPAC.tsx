/**
 * Simulated illustration of theta–high-gamma phase-amplitude coupling (Canolty et al., 2006):
 * filter-Hilbert gives theta (4–8 Hz) phase and high-gamma (80–150 Hz) amplitude; averaging the
 * amplitude in phase bins reveals the coupling. NOT the original data.
 */
import { useMemo, useState } from 'react';
import { convolveComplex, hilbertKernel } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise } from '../../../lib/dsp/simulate';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { pacCode } from './code/spectral';

const SFREQ = 500;
const DUR = 30;
const N = DUR * SFREQ;
const NBINS = 18;

// Fixed ingredients; only the coupling strength changes.
const BASE = (() => {
  const randn = gaussian(rng(42));
  // Theta: band-limited 5–7 Hz so its frequency and amplitude wander like a real rhythm.
  const theta = bandNoise(N, SFREQ, 5, 7, randn);
  const hg = bandNoise(N, SFREQ, 80, 150, randn);
  const bg = colouredNoise(N, 1, randn);
  // True theta phase from the noiseless theta.
  const z = convolveComplex(theta, hilbertKernel(SFREQ, 6, 4).kernels[0]);
  const truePhase = Float64Array.from(z.re, (r, i) => Math.atan2(z.im[i], r));
  return { theta, hg, bg, truePhase };
})();

const THETA_K = hilbertKernel(SFREQ, 6, 4).kernels[0];
const HG_K = hilbertKernel(SFREQ, 115, 70).kernels[0];

export default function ClassicPAC() {
  const [coupling, setCoupling] = useState(0.6);

  const res = useMemo(() => {
    const { theta, hg, bg, truePhase } = BASE;
    const x = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      // High gamma is strongest at the theta trough (phase ±π) when coupling > 0.
      const a = 1 - coupling * Math.cos(truePhase[i]);
      x[i] = 1.0 * theta[i] + 0.25 * a * hg[i] + 0.8 * bg[i];
    }
    const zt = convolveComplex(x, THETA_K);
    const zh = convolveComplex(x, HG_K);
    const sums = new Float64Array(NBINS);
    const counts = new Float64Array(NBINS);
    let mr = 0;
    let mi = 0;
    let meanAmp = 0;
    const edge = SFREQ * 2; // ignore filter edge effects
    for (let i = edge; i < N - edge; i++) {
      const ph = Math.atan2(zt.im[i], zt.re[i]);
      const amp = Math.hypot(zh.re[i], zh.im[i]);
      const b = Math.min(NBINS - 1, Math.floor(((ph + Math.PI) / (2 * Math.PI)) * NBINS));
      sums[b] += amp;
      counts[b]++;
      mr += amp * Math.cos(ph);
      mi += amp * Math.sin(ph);
      meanAmp += amp;
    }
    const n = N - 2 * edge;
    const binned = Array.from(sums, (s, b) => s / counts[b]);
    const tot = binned.reduce((a, v) => a + v, 0);
    const dist = binned.map((v) => v / tot);
    // Tort et al. (2010) modulation index: KL distance from uniform, normalized by log(N bins).
    const mi_tort = dist.reduce((a, p) => a + p * Math.log(p * NBINS), 0) / Math.log(NBINS);
    const mvl = Math.hypot(mr, mi) / n / (meanAmp / n);
    // A 1.5-s excerpt for display.
    const s0 = 10 * SFREQ;
    const s1 = s0 + Math.round(1.5 * SFREQ);
    const t = Array.from({ length: s1 - s0 }, (_, k) => k / SFREQ);
    return {
      centres: Array.from({ length: NBINS }, (_, b) => ((b + 0.5) / NBINS) * 360 - 180),
      dist,
      mi_tort,
      mvl,
      t,
      raw: Array.from(x.slice(s0, s1)),
      thetaF: Array.from(zt.re.slice(s0, s1)),
      hgEnv: Array.from({ length: s1 - s0 }, (_, k) => Math.hypot(zh.re[s0 + k], zh.im[s0 + k])),
    };
  }, [coupling]);

  return (
    <div>
      <LinePlot
        title="1.5 s of signal: raw (grey), theta-filtered, high-gamma envelope"
        x={res.t}
        series={[
          { y: res.raw, color: 'var(--border)' },
          { y: res.thetaF, color: 'var(--accent)' },
          { y: res.hgEnv.map((v) => v * 3 - 3), color: 'var(--c-pitfall)' },
        ]}
        yDomain={[-4, 4]}
        xLabel="Time (s)"
        height={190}
      />
      <LinePlot
        title="High-gamma amplitude in each theta phase bin (normalized)"
        x={res.centres}
        series={[
          { y: res.dist, color: 'var(--c-pitfall)' },
          { y: res.dist.map(() => 1 / NBINS), color: 'var(--text-muted)', dashed: true },
        ]}
        dots={res.dist.map((y, i) => ({ x: res.centres[i], y, color: 'var(--c-pitfall)' }))}
        yDomain={[0.03, 0.085]}
        xDomain={[-180, 180]}
        xLabel="Theta phase (degrees; 0 = peak, ±180 = trough)"
        height={200}
      />
      <div className="demo-controls">
        <Slider label="True coupling strength" min={0} max={1} step={0.05} value={coupling} onChange={setCoupling} />
      </div>
      <div className="demo-readout">
        <span>modulation index (Tort) <b>{fmt(res.mi_tort * 1000, 2)} × 10⁻³</b></span>
        <span>normalized mean vector length <b>{fmt(res.mvl, 3)}</b></span>
      </div>
      <CodeBlock code={pacCode()} title="MNE-Python: the same analysis on your own data" note="The coupling slider changes only the simulated signal; the analysis is the same at every setting." />
    </div>
  );
}
