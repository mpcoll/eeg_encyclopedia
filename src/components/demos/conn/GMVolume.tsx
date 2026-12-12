/**
 * Simulated: independent cortical sources, no coupling at all, mixed into 64 electrodes by the
 * fsaverage leadfield. Coherence turns the mixing into a clustered, ‘small-world’ graph; wPLI,
 * which ignores zero-lag mixing, gives a graph close to random.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadGmEegbci, type GmData } from '../../../lib/data/gmEegbci';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { HeadGraph, degreeSizes, headLayout } from './gmShared';
import type { GmVolumeRequest, GmVolumeResult } from './gmVolume';
import { volumeCode } from './code/graphMetrics';

const SOURCE_OPTIONS = ['10', '100', '1000', '5124'] as const;
type NSrc = (typeof SOURCE_OPTIONS)[number];

export default function GMVolume() {
  const [data, setData] = useState<GmData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadGmEegbci().then(setData, (e) => setError(String(e)));
  }, []);
  const [nSrc, setNSrc] = useState<NSrc>('100');
  const [snr, setSnr] = useState(3);
  const [dens, setDens] = useState(0.1);
  const [seed, setSeed] = useState(1);

  const layout = useMemo(() => (data ? headLayout(data.meta.channels, data.meta.pos2d, 300) : null), [data]);

  // Simulating the sources and testing both graphs against random ones takes seconds on a phone:
  // computed in a Web Worker (gmVolume.ts), which loads the leadfield; the previous result stays
  // (dimmed) while new settings are computed.
  const work = useWorkerResult<GmVolumeRequest, GmVolumeResult>(
    () => new Worker(new URL('./gmVolume.worker.ts', import.meta.url), { type: 'module' }),
    data ? { channels: data.meta.channels, nSources: Number(nSrc), snr, dens, seed } : null,
  );
  const busy = work.busy;
  const workError = work.error;

  const res = useMemo(() => {
    const r = work.result;
    if (!r || !layout) return null;
    const n = r.n;
    // mean drawn length of the edges, as a fraction of the head diameter
    const edgeLen = (A: Uint8Array) => {
      let len = 0;
      let m = 0;
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++)
          if (A[i * n + j]) {
            len += Math.hypot(layout.xy[i][0] - layout.xy[j][0], layout.xy[i][1] - layout.xy[j][1]);
            m++;
          }
      return m ? len / m / (2 * layout.r) : 0;
    };
    return { n, coh: { ...r.coh, len: edgeLen(r.coh.A) }, wpli: { ...r.wpli, len: edgeLen(r.wpli.A) } };
  }, [work.result, layout]);

  const controls = (
    <div className="demo-controls">
      <Segmented<NSrc>
        label="Independent sources"
        options={SOURCE_OPTIONS.map((v) => ({ value: v, label: v === '5124' ? 'All 5124' : v }))}
        value={nSrc}
        onChange={setNSrc}
      />
      <Slider label="Signal-to-noise ratio (amplitude)" value={snr} min={0.5} max={10} step={0.5} onChange={setSnr} />
      <Slider label="Density (edges kept)" value={dens} min={0.04} max={0.3} step={0.01} format={(v) => `${Math.round(v * 100)}%`} onChange={setDens} />
      <div>
        <div className="demo-sub">Random draw</div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
          New sources and noise
        </button>
      </div>
    </div>
  );
  const code = <CodeBlock title="MNE-Python forward model, NumPy and networkx" code={volumeCode({ nSources: Number(nSrc), snr, density: dens })} />;
  if (error || workError) return <p className="demo-readout">Could not load the data: {error ?? workError}</p>;
  if (!res || !layout)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the template head model…</p>
        {code}
      </div>
    );
  const row = (name: string, r: (typeof res)['coh']) => (
    <span>
      {name}: C <b>{fmt(r.s.C, 2)}</b> (random {fmt(r.s.Cr, 2)}, γ <b>{fmt(r.s.gamma, 2)}</b>), L <b>{fmt(r.s.L, 3)}</b> (random {fmt(r.s.Lr, 3)}, λ{' '}
      <b>{fmt(r.s.lambda, 2)}</b>), σ <b>{fmt(r.s.sigma, 2)}</b>; mean edge length <b>{Math.round(r.len * 100)}%</b> of the head
    </span>
  );
  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '0.6rem', marginTop: '0.6rem' }}>
          <HeadGraph
            layout={layout}
            A={res.coh.A}
            nodeSize={degreeSizes(res.coh.deg)}
            title="Coherence"
            ariaLabel="Graph from coherence between electrodes: edges join neighbouring electrodes"
          />
          <HeadGraph
            layout={layout}
            A={res.wpli.A}
            nodeSize={degreeSizes(res.wpli.deg)}
            title="wPLI"
            ariaLabel="Graph from the weighted phase lag index: edges scattered across the head"
          />
        </div>
        <div className="demo-readout">
          {row('coherence', res.coh)}
          {row('wPLI', res.wpli)}
        </div>
      </div>
      <p className="demo-note">
        {nSrc === '5124' ? 'Every one of the 5124' : `${nSrc} randomly chosen`} sources of the fsaverage cortex, each an independent random signal (300 samples: 30
        epochs × 10 frequency bins), no source coupled to any other; template 3-layer head model, 64 electrodes, average reference, white sensor noise. The
        same edge density for both measures; γ, λ and σ against 10 degree-preserving random graphs.
      </p>
      {code}
    </div>
  );
}
