/**
 * Simulated illustration of the event-related spectral perturbation (ERSP; Makeig, 1993):
 * an induced 11–18 Hz power increase peaking 1–1.5 s after a tone, invisible in the ERP and hidden
 * in raw power by the 1/f background and ongoing alpha. NOT the original data.
 */
import { useMemo, useState } from 'react';
import { applyBaseline, average } from '../../../lib/dsp/baseline';
import { stftKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { simulateTrials, type Burst } from '../../../lib/dsp/simulate';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { erspCode } from './code/spectral';

const SFREQ = 250;
const FREQS = Array.from({ length: 39 }, (_, i) => 2 + i);
const BASELINE: [number, number] = [-0.9, -0.3];
const VIEW: [number, number] = [-0.8, 2.8];

const BURSTS: Burst[] = [
  // Auditory ERP: slow phase-locked deflections.
  { freq: 4, center: 0.15, fwhm: 0.15, amplitude: 3, phaseLocked: true },
  // Ongoing alpha, unrelated to the stimulus (constant amplitude, random phase).
  { freq: 10, center: 1, fwhm: 30, amplitude: 1.2 },
  // Induced 11–18 Hz augmentation peaking ~1.25 s.
  ...[11.5, 13, 14.5, 16, 17.5].map((freq) => ({ freq, center: 1.25, fwhm: 0.8, amplitude: 0.45, jitter: 0.15 })),
];
const SIM = simulateTrials({ sfreq: SFREQ, tmin: -1.5, tmax: 3.5, nTrials: 60, bursts: BURSTS, noise: 1.5, noiseExponent: 1, seed: 11 });

type View = 'raw' | 'ersp';

export default function ClassicERSP() {
  const [view, setView] = useState<View>('ersp');
  const res = useMemo(() => {
    const bank = FREQS.map((f) => stftKernel(SFREQ, f, 0.5));
    const { power } = tfrKernels(SIM.trials, bank);
    const i0 = SIM.times.findIndex((t) => t >= VIEW[0]);
    const i1 = SIM.times.findIndex((t) => t > VIEW[1]);
    const raw = power.map((r) => Float64Array.from(r.slice(i0, i1), (v) => 10 * Math.log10(v)));
    const ersp = applyBaseline(power, SIM.times, BASELINE, 'db').map((r) => r.slice(i0, i1));
    const erp = average(SIM.trials).slice(i0, i1);
    return { raw, ersp, erp, times: SIM.times.slice(i0, i1) };
  }, []);

  const raw = view === 'raw';
  let lo = Infinity;
  let hi = -Infinity;
  if (raw) for (const r of res.raw) for (const v of r) { lo = Math.min(lo, v); hi = Math.max(hi, v); }

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<View>
          label="Show"
          value={view}
          onChange={setView}
          options={[
            { value: 'raw', label: 'Raw power (dB)' },
            { value: 'ersp', label: 'ERSP (dB re. pre-stimulus)' },
          ]}
        />
      </div>
      <Heatmap
        data={raw ? res.raw : res.ersp}
        times={res.times}
        freqs={FREQS}
        colormap={raw ? 'viridis' : 'rdbu'}
        vmin={raw ? lo : -3}
        vmax={raw ? hi : 3}
        colorbarLabel={raw ? 'Power (dB)' : 'ERSP (dB)'}
        markers={[{ t: 0, label: 'tone' }]}
        height={260}
      />
      <LinePlot
        title="ERP (average of 60 trials)"
        x={Array.from(res.times)}
        series={[{ y: Array.from(res.erp), color: 'var(--text)' }]}
        yDomain={[-3.5, 3.5]}
        xLabel="Time (s)"
        yLabel="a.u."
        vlines={[{ x: 0 }]}
        height={160}
      />
      <CodeBlock code={erspCode(view)} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated. MNE has no STFT time-frequency function, so SciPy computes the spectrogram." />
    </div>
  );
}
