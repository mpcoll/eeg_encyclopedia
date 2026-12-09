/**
 * The four time-frequency methods as kernels: each is a windowed complex oscillation.
 * Shows each kernel in time and its frequency response, with resolution measured from the kernel.
 */
import { useMemo, useState } from 'react';
import { kernelResolution } from '../../../lib/dsp/kernels';
import { LinePlot, Slider, fmt } from '../ui';
import { nCyclesFor } from '../../../lib/dsp/morlet';
import { DEFAULT_PARAMS, METHODS, METHOD_INFO, MethodControls, bankFor, type TFParams } from './methods';
import CodePanel from './CodePanel';

const SFREQ = 500;
const T_SPAN = 0.6;

export default function KernelGallery() {
  const [freq, setFreq] = useState(10);
  const [params, setParams] = useState<TFParams>(DEFAULT_PARAMS);

  const rows = useMemo(
    () =>
      METHODS.map((m) => {
        // Morlet's ramp is defined over the 3–60 Hz range used in the arena.
        const freqs = m === 'morlet' && params.morlet.cycles.mode === 'ramp' ? [3, freq, 60] : [freq];
        const set = bankFor(m, params, SFREQ, freqs)[freqs.length === 3 ? 1 : 0];
        const res = kernelResolution(set, SFREQ);
        const peak = Math.max(...res.envelope);
        const t = Array.from(res.t);
        const inSpan = t.map((v) => Math.abs(v) <= T_SPAN);
        const pick = <T,>(a: ArrayLike<T>) => Array.from(a).filter((_, i) => inSpan[i]);
        const wn = Math.sqrt(set.weights.reduce((a, w) => a + w * w, 0));
        const tapers = set.kernels.map((k, ki) => pick(Array.from(k.re, (v) => (v * set.weights[ki]) / wn / peak)));
        const env = pick(Array.from(res.envelope, (v) => v / peak));
        const fMax = Math.max(30, freq * 2 + 10);
        const step = Math.max(1, Math.floor(res.f.length / 2 / 600));
        const fi: number[] = [];
        for (let i = 0; i < res.f.length && res.f[i] <= fMax; i += step) fi.push(i);
        const rPeak = Math.max(...fi.map((i) => res.response[i]));
        return {
          m,
          res,
          nTapers: set.kernels.length,
          t: pick(t),
          tapers,
          env,
          f: fi.map((i) => res.f[i]),
          resp: fi.map((i) => res.response[i] / rPeak),
          fMax,
        };
      }),
    [freq, params],
  );

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Slider label="Frequency" min={4} max={50} step={1} value={freq} unit="Hz" onChange={setFreq} />
      </div>
      {rows.map((r) => {
        const info = METHOD_INFO[r.m];
        const dashes = [false, true, true];
        return (
          <div key={r.m} style={{ marginTop: '1.1rem' }}>
            <p className="demo-panel-title" style={{ color: info.color }}>
              {info.label}
              <span style={{ fontWeight: 400, color: 'var(--text-muted)' }}>
                {' '}· FWHM {fmt(r.res.fwhmTime * 1000, 0)} ms in time, {fmt(r.res.fwhmFreq, 1)} Hz in frequency
                {r.nTapers > 1 ? ` · ${r.nTapers} tapers` : ''}
              </span>
            </p>
            <div className="demo-pair">
              <LinePlot
                width={400}
                height={150}
                x={r.t}
                xDomain={[-T_SPAN, T_SPAN]}
                yDomain={[-1.05, 1.05]}
                xLabel="Time (s)"
                series={[
                  ...r.tapers.map((y, k) => ({ y, color: info.color, dashed: dashes[k] ?? true })),
                  { y: r.env, color: 'var(--text-muted)' },
                ]}
                spans={[{ x0: -r.res.fwhmTime / 2, x1: r.res.fwhmTime / 2, color: info.color }]}
              />
              <LinePlot
                width={400}
                height={150}
                x={r.f}
                xDomain={[0, r.fMax]}
                yDomain={[0, 1.05]}
                xLabel="Frequency (Hz)"
                series={[{ y: r.resp, color: info.color }]}
                spans={[{ x0: freq - r.res.fwhmFreq / 2, x1: freq + r.res.fwhmFreq / 2, color: info.color }]}
                vlines={[{ x: freq }]}
              />
            </div>
            <div className="demo-controls" style={{ marginTop: '0.3rem' }}>
              <MethodControls method={r.m} params={params} onChange={setParams} refFreq={freq} />
            </div>
          </div>
        );
      })}
      <CodePanel
        params={
          params.morlet.cycles.mode === 'ramp'
            ? { ...params, morlet: { cycles: { mode: 'fixed', n: Math.round(nCyclesFor(params.morlet.cycles, [3, freq, 60])[1] * 10) / 10 } } }
            : params
        }
        ctx={(m) => {
          const r = rows.find((x) => x.m === m)!;
          return {
            freqsExpr: `np.array([${freq}.0])`,
            freqs: [freq],
            pick: 'C3',
            tmin: -1,
            tmax: 2,
            baseline: [-0.8, -0.3],
            fwhmT: [r.res.fwhmTime * 1000],
            fwhmF: [r.res.fwhmFreq],
          };
        }}
        note={params.morlet.cycles.mode === 'ramp' ? 'For the Morlet ramp, the code gives the number of cycles the ramp (3 → max over 3–60 Hz) assigns to this frequency.' : undefined}
      />
    </div>
  );
}
