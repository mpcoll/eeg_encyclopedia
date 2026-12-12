/**
 * Real data with a simulated bridge: electrical distance (variance of the difference between two
 * channels) for every pair of the typical ERP CORE participant, in 2 s epochs after a 0.5–30 Hz
 * band-pass, as in MNE's compute_bridged_electrodes. Smearing gel between two electrodes is
 * simulated by mixing their signals; the bridged pair then forms a separate cluster near 0 µV².
 */
import { useEffect, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import { BRIDGE_XMAX as XMAX, type BcRequest, type BridgeOut } from './bcCompute';
import { bcBridgeCode } from './code/badChannels';

const PAIRS = ['FC3-C3', 'Cz-CPz', 'F4-F8', 'PO4-O2'] as const;
type Pair = (typeof PAIRS)[number];

export default function BCBridging() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [pair, setPair] = useState<Pair>('FC3-C3');
  const [mixPct, setMixPct] = useState(90);
  // Electrical distances of all 435 pairs in every 2 s epoch take seconds on a phone: computed in a
  // Web Worker (bcCompute.ts); the previous result stays (dimmed) meanwhile.
  const { result: res, busy, error } = useWorkerResult<BcRequest, BridgeOut>(
    () => new Worker(new URL('./bc.worker.ts', import.meta.url), { type: 'module' }),
    ready ? { kind: 'bridge', pair, mixPct } : null,
    'bc', // one worker for the page's four demos: the data and filtered copies are loaded once
  );

  const controls = (
    <div className="demo-controls">
      <Segmented label="Bridged pair" options={PAIRS.map((p) => ({ value: p, label: p.replace('-', '–') }))} value={pair} onChange={setPair} />
      <Slider label="Bridge strength (signal mixed)" value={mixPct} min={0} max={100} step={5} format={(v) => `${v}%`} onChange={setMixPct} />
    </div>
  );
  const code = <CodeBlock code={bcBridgeCode({ pair: pair.split('-') as [string, string], mix: mixPct / 100 })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data…</p>
        {code}
      </div>
    );

  const s = res;
  const { a, b, lm, kdeY, bridged, pairEd, hist, bin, low } = res;
  const medPair = (pairEd[(pairEd.length - 1) >> 1] + pairEd[pairEd.length >> 1]) / 2;
  const fracBelow = lm ? pairEd.filter((v) => v < lm.threshold).length / pairEd.length : 0;
  const bx = Array.from(hist, (_, i) => (i + 0.5) * bin);
  const counts = Array.from(hist);
  const inBridge = (i: number) => bridged.some(([p, q]) => p === i || q === i);

  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        <div className="demo-pair" style={{ alignItems: 'center' }}>
          <div>
            <LinePlot
              x={bx}
              height={240}
              width={400}
              xDomain={[0, XMAX]}
              yDomain={[0, Math.max(...counts) * 1.05]}
              xLabel="Electrical distance (µV²)"
              yLabel="Pair-epochs per 0.5 µV²"
              series={[
                { y: counts, color: 'var(--accent)' },
                ...(kdeY ? [{ y: kdeY, color: 'var(--c-decide)', dashed: true }] : []),
              ]}
              vlines={lm ? [{ x: lm.threshold, color: 'var(--c-pitfall)', label: 'local min.' }] : []}
            />
            <div className="demo-legend">
              <span style={{ ['--sw' as string]: 'var(--accent)' }}>all pairs × 2 s epochs</span>
              <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>KDE below 16 µV² (dashed)</span>
            </div>
          </div>
          <HeadDots
            title="Bridges detected"
            dots={s.names.map((n, i) => ({
              name: n,
              u: s.u[i],
              fill: inBridge(i) ? 'var(--c-pitfall)' : i === a || i === b ? 'var(--accent)' : 'var(--bg-elev)',
              emphasis: i === a || i === b,
            }))}
            lines={bridged.map(([p, q]) => ({ a: s.u[p], b: s.u[q], color: 'var(--c-pitfall)' }))}
          />
        </div>
        <p className="demo-readout"><span>
          {s.names[a]}–{s.names[b]}: median electrical distance <b>{medPair.toFixed(2)} µV²</b>
          {lm ? (
            <>
              ; KDE local minimum at <b>{lm.threshold.toFixed(2)} µV²</b>; the pair is below it in <b>{(100 * fracBelow).toFixed(0)}%</b> of epochs
            </>
          ) : (
            <>; no local minimum below 16 µV², so no threshold</>
          )}
          . Bridges detected: <b>{bridged.length ? bridged.map(([p, q]) => `${s.names[p]}–${s.names[q]}`).join(', ') : 'none'}</b>. Closest
          unbridged pair: {low.name} ({low.med.toFixed(1)} µV²).
        </span></p>
      </div>
      {code}
    </div>
  );
}
