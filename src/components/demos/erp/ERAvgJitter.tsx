/**
 * Latency jitter: when the component's latency varies from trial to trial, the average is a
 * smeared, smaller copy of the single-trial waveform with the same area. Woody alignment can undo
 * the smearing, but it also finds the template in pure noise.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { argExtreme, erpWaveform, fwhm, mean, noiseTrials, times, woody, type ErpComponent } from './erAvgSim';
import { gaussian, rng } from '../../../lib/dsp/random';
import { jitterCode } from './code/erpAveraging';

const SFREQ = 250;
const T = times(SFREQ, -0.2, 0.8);
const DT = 1 / SFREQ;
const AMP = 8;
const SD = 0.05;
const P3: ErpComponent[] = [{ latency: 0.35, amplitude: AMP, sd: SD }];
const TEMPLATE = erpWaveform(T, P3);
const W0 = T.findIndex((t) => t >= 0.15 - 1e-9);
const W1 = T.findIndex((t) => t > 0.65 + 1e-9);
const MAX_N = 200;
const SHOWN = 20;

function windowMean(x: ArrayLike<number>) {
  let s = 0;
  for (let i = W0; i < W1; i++) s += x[i];
  return s / (W1 - W0);
}

export default function ERAvgJitter() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [jitterMs, setJitterMs] = useState(40);
  const [nTrials, setNTrials] = useState(60);
  const [noise, setNoise] = useState(5);
  const [present, setPresent] = useState(true);
  const [align, setAlign] = useState(false);

  const pool = useMemo(() => {
    if (!ready) return null;
    const randn = gaussian(rng(7));
    return { z: Array.from({ length: MAX_N }, () => randn()), noise: noiseTrials(MAX_N, T.length, 1, 11) };
  }, [ready]);

  const res = useMemo(() => {
    if (!pool) return null;
    const j = jitterMs / 1000;
    const gain = present ? 1 : 0;
    const comps = pool.z.slice(0, nTrials).map((z) => erpWaveform(T, P3, z * j, gain));
    const clean = mean(comps);
    const trials = comps.map((c, k) => c.map((v, i) => v + noise * pool.noise[k][i]));
    const avg = mean(trials);
    const w = align ? woody(trials, TEMPLATE, W0, W1, Math.round(0.15 * SFREQ)) : null;
    const pk = argExtreme(clean, W0, W1);
    return {
      comps,
      clean,
      avg,
      woodyAvg: w?.avg ?? null,
      cleanPeak: clean[pk],
      cleanWidth: present ? fwhm(clean, pk, DT) : NaN,
      cleanMean: windowMean(clean),
      avgPeak: avg[argExtreme(avg, W0, W1)],
      woodyPeak: w ? w.avg[argExtreme(w.avg, W0, W1)] : NaN,
    };
  }, [pool, jitterMs, nTrials, noise, present, align]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Latency jitter (SD)" value={jitterMs} min={0} max={100} step={5} unit="ms" onChange={setJitterMs} />
      <Slider label="Number of trials" value={nTrials} min={10} max={MAX_N} step={10} onChange={setNTrials} />
      <Slider label="Noise in each trial" value={noise} min={0} max={30} step={1} unit="µV RMS" onChange={setNoise} />
      <div className="demo-row">
        <Checkbox label="P3 present in the trials" checked={present} onChange={setPresent} />
        <Checkbox label="Woody alignment" checked={align} onChange={setAlign} />
      </div>
    </div>
  );
  const code = <CodeBlock code={jitterCode({ jitterMs, nTrials, noiseUv: noise, woody: align })} title="MNE-Python equivalent of the current settings" />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  const D = 'var(--c-decide)';
  const M = 'var(--text-muted)';
  const sdTotal = Math.sqrt(SD * SD + (jitterMs / 1000) ** 2);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">The P3 in {Math.min(SHOWN, nTrials)} trials, without noise</div>
          <LinePlot
            x={T}
            width={400}
            height={220}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={[-4, 10]}
            series={[
              ...res.comps.slice(0, SHOWN).map((c) => ({ y: Array.from(c), color: 'var(--border)' })),
              { y: Array.from(res.clean), color: A },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Average of {nTrials} noisy trials</div>
          <LinePlot
            x={T}
            width={400}
            height={220}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={[-4, 10]}
            spans={[{ x0: 0.15, x1: 0.65, color: M }]}
            series={[
              { y: Array.from(TEMPLATE), color: 'var(--text)', dashed: true },
              { y: Array.from(res.avg), color: A },
              ...(res.woodyAvg ? [{ y: Array.from(res.woodyAvg), color: D }] : []),
            ]}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--border)' }}>single trials</span>
        <span style={{ ['--sw' as string]: A }}>average</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>single-trial P3 (dashed)</span>
        {res.woodyAvg && <span style={{ ['--sw' as string]: D }}>Woody-aligned average</span>}
      </div>
      <div className="demo-readout">
        <span>
          peak of the noise-free average <b>{fmt(res.cleanPeak, 2)}</b> µV ({present ? Math.round((100 * res.cleanPeak) / AMP) : 0}% of {AMP} µV)
        </span>
        <span>
          width (FWHM) <b>{present ? Math.round(res.cleanWidth * 1000) : '–'}</b> ms (single trial {Math.round(2.3548 * SD * 1000)} ms)
        </span>
        <span>
          mean 0.15–0.65 s <b>{fmt(res.cleanMean, 2)}</b> µV (no jitter {fmt(windowMean(TEMPLATE), 2)} µV)
        </span>
        <span>
          noisy average peak <b>{fmt(res.avgPeak, 2)}</b> µV
        </span>
        {res.woodyAvg && (
          <span>
            Woody-aligned peak <b>{fmt(res.woodyPeak, 2)}</b> µV
          </span>
        )}
      </div>
      <p className="demo-note">
        Simulated: one P3-like component ({AMP} µV, Gaussian with SD {SD * 1000} ms, peak at 350 ms) whose latency varies from trial to trial with the
        chosen SD, plus independent 1/f noise. For Gaussian shapes, theory predicts a peak of {fmt((AMP * SD) / sdTotal, 2)} µV and a width of{' '}
        {Math.round(2.3548 * sdTotal * 1000)} ms in the average; the area, and so the mean amplitude in a wide window (shaded), is unchanged. Woody
        alignment shifts each trial by up to ±150 ms to match a template (the dashed single-trial P3), then re-averages, three times.
      </p>
      {code}
    </div>
  );
}
