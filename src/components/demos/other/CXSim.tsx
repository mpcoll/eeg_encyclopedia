/**
 * Entropy of simulated noise whose only property is its power spectrum: an aperiodic 1/f^chi
 * component and an optional alpha peak. Every change in the measures comes from the spectrum.
 */
import { useEffect, useMemo, useState } from 'react';
import { colouredNoise, lzComplexity, permutationEntropy, sampleEntropy } from '../../../lib/dsp/complexity';
import { welch } from '../../../lib/dsp/spectrum';
import CodeBlock from '../CodeBlock';
import { LinePlot, Slider } from '../ui';

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
import { cxSimCode } from './code/complexity';
import Legend from './Legend';

const SF = 160;
const N = 4096;
const SEED = 3;
const CHIS = Array.from({ length: 13 }, (_, i) => i * 0.25);

function measures(x: Float64Array) {
  return { sampen: sampleEntropy(x), pe: permutationEntropy(x, 3, 1), lzc: lzComplexity(x) };
}
type M = ReturnType<typeof measures>;

export default function CXSim() {
  const [chi, setChi] = useState(1.5);
  const [alpha, setAlpha] = useState(0);
  const [sweep, setSweep] = useState<Record<number, M[]>>({});

  const sim = useMemo(() => {
    const x = colouredNoise(N, SF, { exponent: chi, alpha }, SEED);
    const p = welch(x, SF, { nFft: 320, nOverlap: 160, window: 'hann', fmin: 1, fmax: 80 });
    return {
      x,
      t: Array.from({ length: 2 * SF }, (_, i) => i / SF),
      freqs: Array.from(p.freqs),
      logp: Array.from(p.psd, (v) => 10 * Math.log10(v)),
      m: measures(x),
    };
  }, [chi, alpha]);

  useEffect(() => {
    if (sweep[alpha]?.length === CHIS.length) return;
    let cancelled = false;
    const acc: M[] = [];
    const step = () => {
      if (cancelled) return;
      acc.push(measures(colouredNoise(N, SF, { exponent: CHIS[acc.length], alpha }, SEED)));
      if (acc.length === CHIS.length) setSweep((s) => ({ ...s, [alpha]: acc }));
      else setTimeout(step, 0);
    };
    const t = setTimeout(step, 150);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [alpha]); // eslint-disable-line react-hooks/exhaustive-deps

  const sw = sweep[alpha];
  const rel = (key: keyof M) => (sw ? sw.map((m) => m[key] / sw[0][key]) : []);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Aperiodic exponent χ (power ∝ 1/f^χ)" min={0} max={3} step={0.25} value={chi} format={(v) => fmt(v, 2)} onChange={setChi} />
        <Slider label="Alpha peak (× the aperiodic power at 10 Hz)" min={0} max={30} step={1} value={alpha} onChange={setAlpha} />
      </div>
      <div className="demo-row">
        <LinePlot title="2 s of the simulated signal" x={sim.t} series={[{ y: Array.from(sim.x.slice(0, 2 * SF)), color: 'var(--accent)' }]} xLabel="Time (s)" yDomain={[-4, 4]} height={200} width={420} />
        <LinePlot title="Power spectrum" x={sim.freqs} series={[{ y: sim.logp, color: 'var(--accent)' }]} xLog xLabel="Frequency (Hz)" yLabel="Power (dB)" height={200} width={420} />
      </div>
      <div className="demo-readout">
        <span>
          Sample entropy <b>{fmt(sim.m.sampen, 3)}</b>
        </span>
        <span>
          Permutation entropy <b>{fmt(sim.m.pe, 3)}</b>
        </span>
        <span>
          Lempel-Ziv complexity <b>{fmt(sim.m.lzc, 3)}</b>
        </span>
      </div>
      {sw ? (
        <LinePlot
          title="Each measure against χ, relative to white noise (χ = 0), same alpha peak"
          x={CHIS}
          series={[
            { y: rel('sampen'), color: 'var(--accent)', label: 'sample entropy' },
            { y: rel('pe'), color: 'var(--c-pitfall)', label: 'permutation entropy' },
            { y: rel('lzc'), color: 'var(--c-decide)', label: 'Lempel-Ziv' },
          ]}
          vlines={[{ x: chi, color: 'var(--text-muted)' }]}
          yDomain={[0, 1.05]}
          xLabel="Aperiodic exponent χ"
          yLabel="Value / value at χ = 0"
          height={230}
        />
      ) : null}
      {sw ? (
        <Legend
          items={[
            { label: 'sample entropy', color: 'var(--accent)' },
            { label: 'permutation entropy', color: 'var(--c-pitfall)' },
            { label: 'Lempel-Ziv complexity', color: 'var(--c-decide)' },
          ]}
        />
      ) : (
        <p className="demo-note">Computing the measures for 13 exponents…</p>
      )}
      <CodeBlock code={cxSimCode({ exponent: chi, alpha })} title="Python (antropy): the same simulated signal and measures" note="The noise generator is a port of the browser’s, with the same seed, so the printed values match." />
    </div>
  );
}
