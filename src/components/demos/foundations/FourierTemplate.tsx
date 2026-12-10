/**
 * The Fourier transform as template matching: multiply the signal by a cosine and a sine at a test
 * frequency and average. The two averages are the real and imaginary parts of the Fourier
 * coefficient; their length is the amplitude and their angle the phase.
 */
import { useEffect, useMemo, useState } from 'react';
import { probe } from '../../../lib/dsp/fourier';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { ComplexPlane, Stems } from './fourierPlots';
import { templateCode } from './code/fourier';

const SFREQ = 200;
const DUR = 1;
const FMAX = 40;
const SHOW = 0.5; // s of the time courses shown

export default function FourierTemplate() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [f, setF] = useState(10);
  const [phase10, setPhase10] = useState(45);
  const [noise, setNoise] = useState(0.3);

  const n = SFREQ * DUR;
  const t = useMemo(() => Array.from({ length: n }, (_, i) => i / SFREQ), [n]);
  const noiseVec = useMemo(() => {
    const g = gaussian(rng(7));
    return Array.from({ length: n }, () => g());
  }, [n]);

  const x = useMemo(
    () => t.map((s, i) => Math.cos(2 * Math.PI * 10 * s + (phase10 * Math.PI) / 180) + 0.5 * Math.cos(2 * Math.PI * 23 * s) + noise * noiseVec[i]),
    [t, phase10, noise, noiseVec],
  );

  const res = useMemo(() => {
    if (!ready) return null;
    const cos = t.map((s) => Math.cos(2 * Math.PI * f * s));
    const sin = t.map((s) => Math.sin(2 * Math.PI * f * s));
    const pc = x.map((v, i) => v * cos[i]);
    const ps = x.map((v, i) => v * sin[i]);
    const mc = pc.reduce((a, b) => a + b, 0) / n;
    const ms = ps.reduce((a, b) => a + b, 0) / n;
    const p = probe(x, SFREQ, f);
    // The same computation at every test frequency (fine grid), and at the DFT bins k/T.
    const sweepF = Array.from({ length: FMAX * 10 }, (_, i) => (i + 1) / 10);
    const sweep = sweepF.map((ff) => probe(x, SFREQ, ff).amp);
    const binF = Array.from({ length: FMAX * DUR }, (_, k) => (k + 1) / DUR);
    const bins = binF.map((ff) => probe(x, SFREQ, ff).amp);
    return { cos, sin, pc, ps, mc, ms, p, sweepF, sweep, binF, bins };
  }, [ready, x, f, t, n]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Test frequency" value={f} min={0.5} max={FMAX} step={0.5} format={(v) => v.toFixed(1)} unit="Hz" onChange={setF} />
      <Slider label="Phase at 10 Hz" value={phase10} min={-180} max={180} step={15} format={(v) => `${v}°`} onChange={setPhase10} />
      <Slider label="Noise" value={noise} min={0} max={1.5} step={0.1} format={(v) => v.toFixed(1)} onChange={setNoise} />
    </div>
  );
  const code = <CodeBlock code={templateCode({ f, phase10, noise }, SFREQ, DUR)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const m = Math.round(SHOW * SFREQ);
  const tt = t.slice(0, m);
  const lim = Math.max(2, Math.ceil(Math.max(...x.map(Math.abs)) * 2) / 2);
  const onBin = Math.abs(f * DUR - Math.round(f * DUR)) < 1e-9;
  const flat = (v: number) => tt.map(() => v);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Signal and the test cosine and sine at {fmt(f, 3)} Hz</div>
          <LinePlot
            x={tt}
            width={400}
            height={170}
            yDomain={[-lim, lim]}
            xLabel="Time (s)"
            series={[
              { y: x.slice(0, m), color: 'var(--text)' },
              { y: res.cos.slice(0, m), color: 'var(--accent)', dashed: true },
              { y: res.sin.slice(0, m), color: 'var(--c-decide)', dashed: true },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>signal: 10 Hz + 23 Hz (amplitude 0.5) + noise</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>cosine</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>sine</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Signal × cosine and signal × sine, with their means</div>
          <LinePlot
            x={tt}
            width={400}
            height={170}
            yDomain={[-lim, lim]}
            xLabel="Time (s)"
            series={[
              { y: res.pc.slice(0, m), color: 'var(--accent)' },
              { y: res.ps.slice(0, m), color: 'var(--c-decide)' },
              { y: flat(res.mc), color: 'var(--accent)', dashed: true },
              { y: flat(res.ms), color: 'var(--c-decide)', dashed: true },
            ]}
          />
          <div className="demo-readout" style={{ marginTop: '0.2rem' }}>
            <span>
              mean(x·cos) = <b>{res.mc.toFixed(3)}</b>
            </span>
            <span>
              mean(x·sin) = <b>{res.ms.toFixed(3)}</b>
            </span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">The Fourier coefficient on the complex plane</div>
          <ComplexPlane re={res.p.a} im={res.p.b} lim={1.5} />
          <p className="demo-note">Real part 2·mean(x·cos), imaginary part −2·mean(x·sin). Length: amplitude. Angle: phase.</p>
        </div>
        <div>
          <div className="demo-panel-title">Repeat at every test frequency: the amplitude spectrum</div>
          <Stems
            x={res.binF}
            y={res.bins}
            base={0}
            xDomain={[0, FMAX]}
            yDomain={[0, 1.4]}
            xLabel="Test frequency (Hz)"
            yLabel="Amplitude"
            under={{ x: res.sweepF, y: res.sweep, color: 'var(--text-muted)' }}
            highlight={[{ x: f, y: res.p.amp, color: 'var(--c-pitfall)' }]}
          />
          <p className="demo-note">Stems: the DFT bins, every 1/T = {fmt(1 / DUR, 2)} Hz. Grey line: the same average at every test frequency in between.</p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          test frequency <b>{fmt(f, 3)} Hz</b> {onBin ? '(a DFT bin)' : '(between two bins)'}
        </span>
        <span>
          amplitude <b>{res.p.amp.toFixed(2)}</b>
        </span>
        <span>
          phase <b>{res.p.amp > 0.05 ? `${Math.round((res.p.phase * 180) / Math.PI)}°` : '–'}</b>
        </span>
      </div>
      <p className="demo-note">
        The signal: 1·cos(2π·10·t + φ) + 0.5·cos(2π·23·t) + Gaussian noise, {DUR} s at {SFREQ} Hz (only the first {SHOW} s of the time courses are shown).
      </p>
      {code}
    </div>
  );
}
