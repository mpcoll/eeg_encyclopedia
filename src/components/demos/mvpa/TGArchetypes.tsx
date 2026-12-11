/**
 * Simulated archetypes of temporal generalization (King & Dehaene, 2014): the same diagonal
 * decoding can hide a sustained code or a chain of brief ones; only the train × test matrix tells
 * them apart. Simulated trials are decoded in the browser exactly as the real data are.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { generalizationScores, makeLda, stratifiedKFold, withScaler } from '../../../lib/dsp/decoding';
import { TG_SCENARIOS, scenarioCourses, simulateTg, type TgScenario } from '../../../lib/dsp/decodingSim';
import { CurvePlot, Legend, Pair, TGMatrix, WrapSeg } from './mvShared';
import { tgSimCode } from './code/decoding';

export default function TGArchetypes() {
  const [scenario, setScenario] = useState<TgScenario>('sustained');
  const [snr, setSnr] = useState(0.5);
  const [jitter, setJitter] = useState(0);
  const [seed, setSeed] = useState(1);
  const [trainIdx, setTrainIdx] = useState(15); // 200 ms
  const [res, setRes] = useState<{ G: Float64Array; timesMs: number[]; ms: number } | null>(null);

  useEffect(() => {
    setRes(null);
    const id = setTimeout(() => {
      const t0 = performance.now();
      const { ep, y, timesMs } = simulateTg({ scenario, snr, jitterMs: jitter, seed });
      const G = generalizationScores(ep, y, withScaler(makeLda()), stratifiedKFold(y, 5, { shuffle: true, seed: 1 }));
      setRes({ G, timesMs, ms: performance.now() - t0 });
    }, 30);
    return () => clearTimeout(id);
  }, [scenario, snr, jitter, seed]);

  const truth = useMemo(() => {
    const t = Array.from({ length: 40 }, (_, i) => -100 + 20 * i);
    const fine = Array.from({ length: 391 }, (_, i) => -100 + 2 * i);
    const c = fine.map((tt) => scenarioCourses(scenario, tt));
    return { t, fine, series: c[0].map((_, k) => ({ y: c.map((r) => r[k]), color: seriesColors[k % seriesColors.length] })) };
  }, [scenario]);

  const info = TG_SCENARIOS.find((s) => s.value === scenario)!;
  const controls = (
    <div className="demo-controls">
      <WrapSeg<TgScenario> label="Hidden dynamics" options={TG_SCENARIOS.map(({ value, label }) => ({ value, label }))} value={scenario} onChange={setScenario} />
      <Slider label={`Signal-to-noise: ${snr.toFixed(2)}`} value={snr} min={0.1} max={1} step={0.05} onChange={setSnr} />
      <Slider label={`Latency jitter across trials (SD): ${jitter} ms`} value={jitter} min={0} max={100} step={10} onChange={setJitter} />
      <div>
        <div className="demo-sub">Noise</div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New random trials (seed {seed})
        </button>
      </div>
    </div>
  );
  const code = <CodeBlock title="MNE-Python: the same simulation (ported generator) and GeneralizingEstimator" code={tgSimCode({ scenario, snr, jitterMs: jitter, seed })} />;
  const T = res?.timesMs.length ?? 40;
  const diag = res ? Array.from({ length: T }, (_, i) => res.G[i * T + i]) : [];
  const row = res ? Array.from(res.G.subarray(trainIdx * T, (trainIdx + 1) * T)) : [];
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Ground truth: activity of each hidden pattern ({info.expect})</div>
      <LinePlot x={truth.fine} series={truth.series} height={130} yDomain={[-1.1, 1.1]} xLabel="Time (ms)" vlines={[{ x: 0 }]} />
      {res ? (
        <>
          <Pair>
            <div>
              <TGMatrix matrix={res.G} timesMs={res.timesMs} spread={0.5} trainIdx={trainIdx} onPick={setTrainIdx} title="Generalization matrix (click a row)" />
            </div>
            <div>
              <CurvePlot
                x={res.timesMs}
                yDomain={[0, 1]}
                width={420}
                height={300}
                title={`Diagonal, and the row trained at ${Math.round(res.timesMs[trainIdx])} ms`}
                xLabel="Testing time (ms)"
                yLabel="ROC AUC"
                hlines={[{ y: 0.5 }]}
                vlines={[{ x: res.timesMs[trainIdx] }]}
                curves={[
                  { y: diag, color: 'var(--accent)', width: 2.2 },
                  { y: row, color: 'var(--c-decide)', width: 2, dashed: true },
                ]}
              />
              <Legend
                items={[
                  { label: 'diagonal (train = test time)', color: 'var(--accent)' },
                  { label: `trained at ${Math.round(res.timesMs[trainIdx])} ms`, color: 'var(--c-decide)', dashed: true },
                ]}
              />
            </div>
          </Pair>
          <Slider label={`Training time: ${Math.round(res.timesMs[trainIdx])} ms`} value={trainIdx} min={0} max={T - 1} step={1} onChange={setTrainIdx} />
          <p className="demo-readout">
            Diagonal peak {fmt(Math.max(...diag), 2)}; the decoder trained at {Math.round(res.timesMs[trainIdx])} ms scores above 0.6 at{' '}
            {row.filter((v) => v > 0.6).length} of {T} testing times and below 0.4 at {row.filter((v) => v < 0.4).length}.{' '}
            <span className="demo-note">
              120 trials, 16 channels, shrinkage LDA, 5 folds; {T}×{T} train-test pairs computed in {Math.round(res.ms)} ms.
            </span>
          </p>
        </>
      ) : (
        <p className="demo-readout">Decoding…</p>
      )}
      {code}
    </div>
  );
}
