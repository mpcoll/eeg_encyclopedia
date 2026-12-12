/**
 * What "phase" means: one trial's raw signal, its component at one frequency (the real part of the
 * Morlet coefficient), the amplitude envelope and the phase over time; then the same component on
 * several trials and the phases of all trials at one moment on the unit circle.
 * Simulated trials (ongoing alpha with a random phase plus an evoked ~5 Hz response) or the real
 * motor EEG data (C3, right fist).
 */
import { useEffect, useMemo, useState } from 'react';
import { convolveComplex, morletKernel } from '../../../lib/dsp/kernels';
import { itcBias, itcStats } from '../../../lib/dsp/phase';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { phaseIntroCode } from './code/phaseInduced';

type Source = 'sim' | 'real';

const N_CYCLES = 5;
const N_STACK = 8; // trials drawn in the stacked plot

const SIM_SFREQ = 250;
const SIM_TIMES = timeVector(SIM_SFREQ, -1.5, 2);
const SIM_VIEW: [number, number] = [-0.6, 1.2];
const REAL_VIEW: [number, number] = [-1, 2];

/**
 * 40 simulated trials: pink noise, ongoing 8–12 Hz activity (random phase) and an evoked ~4 Hz wave
 * whose phase on each trial is drawn from a von Mises distribution. Each trial keeps a fixed uniform
 * draw that is mapped through the inverse CDF, so the trials change smoothly with the phase-locking.
 */
const SIM_BASE = (() => {
  const rand = rng(47);
  const randn = gaussian(rand);
  const n = SIM_TIMES.length;
  return Array.from({ length: 40 }, () => {
    const x = colouredNoise(n, 1, randn);
    const a = bandNoise(n, SIM_SFREQ, 8, 12, randn);
    for (let i = 0; i < n; i++) x[i] = 4 * x[i] + 4 * a[i];
    return x;
  });
})();
const SIM_U = (() => {
  const rand = rng(470);
  return SIM_BASE.map(() => rand());
})();
const EVOKED_ENV = Float64Array.from(SIM_TIMES, (t) => 5 * Math.exp(-((t - 0.3) ** 2) / (2 * 0.15 ** 2)));

const GRID = Float64Array.from({ length: 4096 }, (_, i) => -Math.PI + ((i + 0.5) * 2 * Math.PI) / 4096);
/** Mean resultant length of a von Mises distribution, I1(κ)/I0(κ), computed on a grid (stable for large κ). */
function meanResultant(kappa: number): number {
  let num = 0;
  let den = 0;
  for (const th of GRID) {
    const w = Math.exp(kappa * (Math.cos(th) - 1));
    num += w * Math.cos(th);
    den += w;
  }
  return num / den;
}
/** κ giving a population ITC of rho (bisection on a log scale). */
function kappaFor(rho: number): number {
  if (rho <= 0) return 0;
  let lo = 1e-4;
  let hi = 5000;
  for (let it = 0; it < 60; it++) {
    const mid = Math.sqrt(lo * hi);
    if (meanResultant(mid) < rho) lo = mid;
    else hi = mid;
  }
  return Math.sqrt(lo * hi);
}
/** Phases with population ITC rho (centred on 0), one per uniform draw, via the von Mises inverse CDF. */
function lockedPhases(rho: number, u: number[]): number[] {
  if (rho >= 0.999) return u.map(() => 0);
  const kappa = kappaFor(rho);
  const cdf = new Float64Array(GRID.length);
  let acc = 0;
  GRID.forEach((th, i) => (cdf[i] = acc += Math.exp(kappa * (Math.cos(th) - 1))));
  return u.map((v) => {
    const target = v * acc;
    let lo = 0;
    let hi = GRID.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return GRID[lo];
  });
}

function simTrials(rho: number): Float64Array[] {
  const ph = lockedPhases(rho, SIM_U);
  return SIM_BASE.map((x, k) => Float64Array.from(x, (v, i) => v + EVOKED_ENV[i] * Math.cos(2 * Math.PI * 4 * (SIM_TIMES[i] - 0.3) + ph[k])));
}

const deg = (r: number) => (r * 180) / Math.PI;

export default function PhaseIntroDemo() {
  const [source, setSource] = useState<Source>('sim');
  const [freq, setFreq] = useState(10);
  const [tCursor, setTCursor] = useState(0.3);
  const [trial, setTrial] = useState(1);
  const [locking, setLocking] = useState(1);
  const [real, setReal] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (source === 'real' && !real) loadEegbci().then(setReal, (e: Error) => setError(e.message));
  }, [source, real]);

  const data = useMemo(() => {
    if (!ready) return null;
    if (source === 'sim') return { sfreq: SIM_SFREQ, times: SIM_TIMES, trials: simTrials(locking), view: SIM_VIEW, unit: 'a.u.' };
    if (!real) return null;
    return { sfreq: real.meta.sfreq, times: real.times, trials: real.trials.right.C3, view: REAL_VIEW, unit: 'µV' };
  }, [ready, source, real, locking]);

  const res = useMemo(() => {
    if (!data) return null;
    const { sfreq, times, trials, view } = data;
    const k = morletKernel(sfreq, freq, N_CYCLES, 'amplitude').kernels[0];
    const i0 = times.findIndex((t) => t >= view[0]);
    const i1 = times.findIndex((t) => t > view[1]);
    const ic = Math.max(i0, Math.min(i1 - 1, times.findIndex((t) => t >= tCursor - 0.5 / sfreq)));
    const coef = trials.map((x) => convolveComplex(x, k));
    const phasesAll = coef.map((c) => Math.atan2(c.im[ic], c.re[ic]));
    const sel = Math.min(trial, trials.length) - 1;
    const c = coef[sel];
    const sl = (a: ArrayLike<number>) => Array.from(a).slice(i0, i1);
    const amp = sl(Array.from(c.re, (re, i) => Math.hypot(re, c.im[i])));
    // Phase in degrees, with a break where it wraps from +180 to −180 so the plot shows a sawtooth.
    const ph = sl(Array.from(c.re, (re, i) => deg(Math.atan2(c.im[i], re))));
    const phPlot = ph.map((v, j) => (j > 0 && Math.abs(v - ph[j - 1]) > 180 ? NaN : v));
    const stackIdx = Array.from({ length: Math.min(N_STACK, trials.length) }, (_, j) => (sel + j) % trials.length);
    const stackAmp = Math.max(...stackIdx.flatMap((s) => sl(coef[s].re).map(Math.abs)));
    return {
      x: sl(times),
      tc: times[ic],
      raw: sl(trials[sel]),
      comp: sl(c.re),
      env: amp,
      envNeg: amp.map((v) => -v),
      phase: phPlot,
      phaseAtC: deg(phasesAll[sel]),
      ampAtC: Math.hypot(c.re[ic], c.im[ic]),
      stack: stackIdx.map((s, j) => ({ y: sl(coef[s].re).map((v) => v / stackAmp - 2.2 * j), atC: coef[s].re[ic] / stackAmp - 2.2 * j, phase: phasesAll[s], sel: s === sel })),
      phasesAll,
      selPhase: phasesAll[sel],
      st: itcStats(phasesAll),
      n: trials.length,
    };
  }, [data, freq, tCursor, trial]);

  const controls = (
    <div className="demo-controls">
      <Segmented<Source>
        label="Data"
        value={source}
        onChange={(s) => {
          setSource(s);
          setTrial(1);
          if (s === 'real') setFreq(4);
          else setFreq(10);
        }}
        options={[
          { value: 'sim', label: 'Simulated' },
          { value: 'real', label: 'Real EEG (C3, right fist)' },
        ]}
      />
      <Slider label="Frequency" value={freq} min={3} max={30} step={0.5} unit="Hz" onChange={setFreq} />
      <Slider label="Time of interest" value={tCursor} min={(data?.view ?? SIM_VIEW)[0]} max={(data?.view ?? SIM_VIEW)[1]} step={0.01} unit="s" onChange={setTCursor} />
      <Slider label="Trial shown" value={trial} min={1} max={data?.trials.length ?? 40} step={1} onChange={setTrial} />
      {source === 'sim' && (
        <Slider label="Phase-locking of the 4 Hz response (true ITC)" value={locking} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)}
          onChange={(v) => {
            setLocking(v);
            // The slider acts on the 4 Hz response: show that frequency, at a time inside the response.
            if (Math.abs(freq - 4) > 1) setFreq(4);
            if (tCursor < 0 || tCursor > 0.6) setTCursor(0.3);
          }}
        />
      )}
    </div>
  );
  const code = <CodeBlock code={phaseIntroCode({ source, freq, nCycles: N_CYCLES, tCursor, trial })} />;

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res || !data) return <div>{controls}<p className="demo-readout">{source === 'real' && ready ? 'Loading the data…' : 'Computing…'}</p></div>;

  const A = 'var(--accent)';
  const P = 'var(--c-pitfall)';
  const cursor = [{ x: res.tc, color: 'var(--text)' }];
  const ampMax = Math.max(...res.raw.map(Math.abs), ...res.env) * 1.05;
  const S = 240;
  const c0 = S / 2;
  const R = S / 2 - 32; // room for the 180° label on the left
  const fLabel = `${fmt(freq, 1)} Hz`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Trial {trial}: the raw signal and its {fLabel} component</div>
      <LinePlot
        x={res.x}
        height={210}
        yLabel={data.unit}
        yDomain={[-ampMax, ampMax]}
        vlines={[{ x: 0, label: source === 'real' ? 'cue' : 'stimulus' }, ...cursor]}
        series={[
          { y: res.raw, color: 'var(--text-muted)' },
          { y: res.comp, color: A },
          { y: res.env, color: P, dashed: true },
          { y: res.envNeg, color: P, dashed: true },
        ]}
        dots={[{ x: res.tc, y: res.comp[res.x.findIndex((t) => t >= res.tc)] ?? 0, color: A }]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>raw signal</span>
        <span style={{ ['--sw' as string]: A }}>{fLabel} component</span>
        <span style={{ ['--sw' as string]: P }}>its amplitude (envelope)</span>
      </div>
      <div className="demo-panel-title">Phase of the {fLabel} component on trial {trial}</div>
      <LinePlot
        x={res.x}
        height={170}
        xLabel="Time (s)"
        yLabel="Phase (°)"
        yDomain={[-180, 180]}
        vlines={[{ x: 0 }, ...cursor]}
        series={[{ y: res.phase, color: A }]}
        dots={[{ x: res.tc, y: res.phaseAtC, color: A }]}
      />
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">The {fLabel} component on {res.stack.length} trials</div>
          <LinePlot
            x={res.x}
            width={400}
            height={300}
            xLabel="Time (s)"
            yDomain={[-2.2 * (res.stack.length - 1) - 1.1, 1.1]}
            vlines={[{ x: 0 }, ...cursor]}
            series={res.stack.map((s) => ({ y: s.y, color: s.sel ? A : 'var(--text-muted)' }))}
            dots={res.stack.map((s) => ({ x: res.tc, y: s.atC, color: s.sel ? A : P }))}
          />
        </div>
        <div>
          <div className="demo-panel-title">Phase of all {res.n} trials at {fmt(res.tc, 2)} s</div>
          <svg className="demo-plot" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Phases of all trials on the unit circle" style={{ maxWidth: 280, margin: '0 auto', display: 'block' }}>
            <circle cx={c0} cy={c0} r={R} fill="none" stroke="var(--border)" />
            <line x1={c0 - R} x2={c0 + R} y1={c0} y2={c0} className="grid" />
            <line x1={c0} x2={c0} y1={c0 - R} y2={c0 + R} className="grid" />
            <circle cx={c0} cy={c0} r={R * itcBias(res.n)} fill="none" stroke="var(--text-muted)" strokeDasharray="3 3" />
            {res.phasesAll.map((p, i) => (
              <circle key={i} cx={c0 + R * Math.cos(p)} cy={c0 - R * Math.sin(p)} r={3.5} fill={P} fillOpacity={0.4} />
            ))}
            <circle cx={c0 + R * Math.cos(res.selPhase)} cy={c0 - R * Math.sin(res.selPhase)} r={5} fill={A} />
            <line x1={c0} y1={c0} x2={c0 + R * res.st.itc * Math.cos(res.st.angle)} y2={c0 - R * res.st.itc * Math.sin(res.st.angle)} stroke="var(--text)" strokeWidth={3} />
            <text x={c0 + R + 4} y={c0 + 4} className="tick">0°</text>
            <text x={c0} y={c0 - R - 7} className="tick" textAnchor="middle">90°</text>
            <text x={c0 - R - 4} y={c0 + 4} className="tick" textAnchor="end">180°</text>
            <text x={c0} y={c0 + R + 16} className="tick" textAnchor="middle">−90°</text>
          </svg>
        </div>
      </div>
      <div className="demo-readout">
        <span>trial {trial} at {fmt(res.tc, 2)} s: amplitude <b>{fmt(res.ampAtC, 1)}</b> {data.unit}, phase <b>{Math.round(res.phaseAtC)}°</b></span>
        <span>ITC of all {res.n} trials <b>{res.st.itc.toFixed(2)}</b> (random phases give about <b>{itcBias(res.n).toFixed(2)}</b>)</span>
      </div>
      {code}
    </div>
  );
}
