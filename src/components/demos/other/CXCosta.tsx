/**
 * Costa et al. (2002) in miniature: multiscale entropy of white and 1/f noise, with r fixed from
 * the original signal (as in the paper) or recomputed at each scale.
 */
import { useEffect, useState } from 'react';
import { coarseGrain, colouredNoise, sampleEntropy, std } from '../../../lib/dsp/complexity';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented } from '../ui';
import { cxCostaCode } from './code/complexity';
import Legend from './Legend';

const N = 16384;
const SCALES = Array.from({ length: 20 }, (_, i) => i + 1);
type Mode = 'fixed' | 'rescaled';
interface Curves {
  white: Record<Mode, number[]>;
  pink: Record<Mode, number[]>;
}

export default function CXCosta() {
  const [mode, setMode] = useState<Mode>('fixed');
  const [curves, setCurves] = useState<Curves | null>(null);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const sig = { white: colouredNoise(N, 160, { exponent: 0 }, 11), pink: colouredNoise(N, 160, { exponent: 1 }, 12) };
    const out: Curves = { white: { fixed: [], rescaled: [] }, pink: { fixed: [], rescaled: [] } };
    const jobs: { s: 'white' | 'pink'; tau: number }[] = [];
    SCALES.forEach((tau) => (['white', 'pink'] as const).forEach((s) => jobs.push({ s, tau })));
    let j = 0;
    const step = () => {
      if (cancelled) return;
      const { s, tau } = jobs[j];
      const x = sig[s];
      const y = coarseGrain(x, tau);
      out[s].fixed.push(sampleEntropy(y, 2, 0.15 * std(x)));
      out[s].rescaled.push(sampleEntropy(y, 2, 0.15 * std(y)));
      j++;
      setProgress(j / jobs.length);
      if (j < jobs.length) setTimeout(step, 0);
      else setCurves(out);
    };
    const t = setTimeout(step, 100);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, []);

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Tolerance r"
          options={[
            { value: 'fixed', label: '0.15 × SD of the original signal (Costa)' },
            { value: 'rescaled', label: '0.15 × SD at each scale' },
          ]}
          value={mode}
          onChange={setMode}
        />
      </div>
      {curves ? (
        <LinePlot
          title="Multiscale entropy of white and 1/f noise (16 384 samples each)"
          x={SCALES}
          series={[
            { y: curves.white[mode], color: 'var(--accent)', label: 'white noise' },
            { y: curves.pink[mode], color: 'var(--c-pitfall)', label: '1/f noise' },
          ]}
          yDomain={[0, 2.8]}
          xLabel="Scale factor τ (samples averaged)"
          yLabel="Sample entropy (m = 2)"
          height={260}
        />
      ) : null}
      {curves ? (
        <Legend
          items={[
            { label: 'white noise', color: 'var(--accent)' },
            { label: '1/f noise', color: 'var(--c-pitfall)' },
          ]}
        />
      ) : (
        <p className="demo-note">Computing sample entropy at 20 scales… {Math.round(progress * 100)}%</p>
      )}
      <CodeBlock code={cxCostaCode()} title="Python (antropy): the same signals and curves" note="Same noise generator and seeds as the browser, so the printed curves match." />
    </div>
  );
}
