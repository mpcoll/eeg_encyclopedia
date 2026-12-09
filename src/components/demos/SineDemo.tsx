import { useMemo, useState } from 'react';
import { Slider, LinePlot } from './ui';

/**
 * Minimal example demo: a sine wave plus noise. Mainly here to show how demos
 * are built (React island + shared UI primitives in ./ui).
 */
export default function SineDemo() {
  const [freq, setFreq] = useState(10);
  const [noise, setNoise] = useState(0.3);

  const { t, y } = useMemo(() => {
    const fs = 500;
    const n = fs; // 1 s
    const t = Array.from({ length: n }, (_, i) => i / fs);
    // Deterministic pseudo-random noise so the trace doesn't jump while dragging the frequency slider.
    let seed = 42;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647 - 0.5;
    };
    const y = t.map((ti) => Math.sin(2 * Math.PI * freq * ti) + noise * 2 * rand());
    return { t, y };
  }, [freq, noise]);

  return (
    <div>
      <LinePlot x={t} series={[{ y, label: 'signal' }]} xLabel="Time (s)" yLabel="Amplitude (a.u.)" yDomain={[-2.2, 2.2]} />
      <div className="demo-controls">
        <Slider label="Frequency" unit="Hz" min={1} max={40} step={1} value={freq} onChange={setFreq} />
        <Slider label="Noise" min={0} max={1} step={0.05} value={noise} onChange={setNoise} />
      </div>
    </div>
  );
}
