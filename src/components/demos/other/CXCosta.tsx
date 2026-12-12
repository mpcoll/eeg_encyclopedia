/**
 * Costa et al. (2002) in miniature: multiscale entropy of white and 1/f noise, with r fixed from
 * the original signal (as in the paper) or recomputed at each scale.
 */
import { useEffect, useState } from 'react';
import type { CxCostaCurves as Curves } from './cxCosta.worker';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented } from '../ui';
import { cxCostaCode } from './code/complexity';
import Legend from './Legend';

const SCALES = Array.from({ length: 20 }, (_, i) => i + 1);
type Mode = 'fixed' | 'rescaled';

export default function CXCosta() {
  const [mode, setMode] = useState<Mode>('fixed');
  const [curves, setCurves] = useState<Curves | null>(null);
  const [progress, setProgress] = useState(0);

  // Sample entropy at 20 scales takes tens of seconds on a phone: computed in a Web Worker
  // (cxCosta.worker.ts), which reports its progress.
  useEffect(() => {
    const w = new Worker(new URL('./cxCosta.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<{ progress?: number; curves?: Curves }>) => {
      if (e.data.progress !== undefined) setProgress(e.data.progress);
      if (e.data.curves) setCurves(e.data.curves);
    };
    return () => w.terminate();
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
