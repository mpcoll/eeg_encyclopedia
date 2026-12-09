/**
 * Filter-Hilbert on one simulated trial: band-pass filtered signal, amplitude envelope and phase,
 * for a chosen pass band (or no filter at all, to show why the band-pass step matters).
 */
import { useMemo, useState } from 'react';
import { convolveComplex, hilbertDesign, hilbertKernel, kernelResolution } from '../../../lib/dsp/kernels';
import { analyticFFT, simulateTrials } from '../../../lib/dsp/simulate';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { hilbertExplorerCode } from './code/spectral';

const SFREQ = 250;
const SIM = simulateTrials({
  sfreq: SFREQ,
  tmin: -1,
  tmax: 5,
  nTrials: 1,
  noise: 1,
  noiseExponent: 1,
  seed: 5,
  bursts: [
    { freq: 10, center: 1.0, fwhm: 0.6, amplitude: 1.5 },
    { freq: 11, center: 2.6, fwhm: 0.4, amplitude: 1.2 },
    { freq: 22, center: 1.9, fwhm: 0.25, amplitude: 1.0 },
  ],
});
const VIEW: [number, number] = [0, 4];

export default function HilbertExplorer() {
  const [fc, setFc] = useState(10);
  const [bw, setBw] = useState(4);
  const [noFilter, setNoFilter] = useState(false);

  const res = useMemo(() => {
    const x = SIM.trials[0];
    const set = hilbertKernel(SFREQ, fc, bw);
    const z = noFilter ? analyticFFT(x) : convolveComplex(x, set.kernels[0]);
    const i0 = Math.round((VIEW[0] - SIM.times[0]) * SFREQ);
    const i1 = Math.round((VIEW[1] - SIM.times[0]) * SFREQ) + 1;
    const t = Array.from(SIM.times.slice(i0, i1));
    const raw = Array.from(x.slice(i0, i1));
    const filt = Array.from(z.re.slice(i0, i1));
    const env = filt.map((_, k) => Math.hypot(z.re[i0 + k], z.im[i0 + k]));
    // Phase with gaps at wraps so lines do not jump across the plot.
    const phase: number[] = [];
    for (let k = i0; k < i1; k++) {
      const p = Math.atan2(z.im[k], z.re[k]);
      if (phase.length && Math.abs(p - phase[phase.length - 1]) > Math.PI) phase.push(NaN);
      phase.push(p);
    }
    const tPhase: number[] = [];
    {
      let last = NaN;
      for (let k = i0; k < i1; k++) {
        const p = Math.atan2(z.im[k], z.re[k]);
        if (!isNaN(last) && Math.abs(p - last) > Math.PI) tPhase.push(SIM.times[k]);
        tPhase.push(SIM.times[k]);
        last = p;
      }
    }
    const kr = kernelResolution(set, SFREQ);
    const fx: number[] = [];
    const fy: number[] = [];
    const rp = Math.max(...kr.response);
    for (let i = 0; i < kr.f.length && kr.f[i] <= 50; i += 4) {
      fx.push(kr.f[i]);
      fy.push(kr.response[i] / rp);
    }
    return { t, raw, filt, env, phase, tPhase, kr, fx, fy, des: hilbertDesign(SFREQ, fc, bw) };
  }, [fc, bw, noFilter]);

  const lim = noFilter ? 6 : 3;
  return (
    <div>
      <LinePlot
        title={noFilter ? 'Raw signal and its "envelope" (no band-pass filter)' : 'Raw signal (grey) and band-passed signal'}
        x={res.t}
        series={[
          { y: res.raw, color: 'var(--border)' },
          { y: res.filt, color: 'var(--c-decide)' },
          ...(noFilter ? [{ y: res.env, color: 'var(--c-pitfall)' }] : []),
        ]}
        yDomain={[-lim, lim]}
        height={170}
      />
      {!noFilter && (
        <LinePlot
          title="Band-passed signal with its amplitude envelope"
          x={res.t}
          series={[
            { y: res.filt, color: 'var(--c-decide)' },
            { y: res.env, color: 'var(--c-pitfall)' },
            { y: res.env.map((v) => -v), color: 'var(--c-pitfall)', dashed: true },
          ]}
          yDomain={[-2.2, 2.2]}
          height={170}
        />
      )}
      <LinePlot
        title="Phase (radians)"
        x={res.tPhase}
        series={[{ y: res.phase, color: 'var(--c-choose)' }]}
        yDomain={[-Math.PI, Math.PI]}
        xLabel="Time (s)"
        height={150}
      />
      <div className="demo-controls">
        <Slider label="Centre frequency" min={4} max={40} step={0.5} value={fc} unit="Hz" onChange={setFc} />
        <Slider label="Pass band width" min={1} max={16} step={0.5} value={bw} unit="Hz" onChange={setBw} />
        <Checkbox label="Skip the band-pass filter" checked={noFilter} onChange={setNoFilter} />
      </div>
      {!noFilter && (
        <>
          <LinePlot
            title="Filter frequency response"
            x={res.fx}
            series={[{ y: res.fy, color: 'var(--c-decide)' }]}
            spans={[{ x0: res.des.lFreq, x1: res.des.hFreq, color: 'var(--c-decide)' }]}
            yDomain={[0, 1.05]}
            xLabel="Frequency (Hz)"
            height={150}
          />
          <div className="demo-readout">
            <span>pass band <b>{fmt(res.des.lFreq, 1)}–{fmt(res.des.hFreq, 1)} Hz</b></span>
            <span>filter length <b>{fmt(res.des.length / SFREQ, 2)} s</b></span>
            <span>envelope FWHM in time <b>{fmt(res.kr.fwhmTime * 1000, 0)} ms</b></span>
          </div>
        </>
      )}
      <CodeBlock code={hilbertExplorerCode(fc, bw, noFilter)} note="Applied to your own recording (the demo's trial is simulated). The filter matches the demo's: MNE's default Hamming-windowed FIR with the same pass band and transition bands." />
    </div>
  );
}
