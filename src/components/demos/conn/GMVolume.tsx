/**
 * Simulated: independent cortical sources, no coupling at all, mixed into 64 electrodes by the
 * fsaverage leadfield. Coherence turns the mixing into a clustered, ‘small-world’ graph; wPLI,
 * which ignores zero-lag mixing, gives a graph close to random.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadGmEegbci, type GmData } from '../../../lib/data/gmEegbci';
import { loadLeadfieldFixed, pickMontage, type Leadfield } from '../../../lib/data/sourceModel';
import { averageClustering, degrees, pathStats, rewireDegreePreserving, thresholdDensity, type Adjacency } from '../../../lib/dsp/graph';
import { rng } from '../../../lib/dsp/random';
import { HeadGraph, degreeSizes, headLayout } from './gmShared';
import { simulateIndependent } from './gmSim';
import { volumeCode } from './code/graphMetrics';

const SOURCE_OPTIONS = ['10', '100', '1000', '5124'] as const;
type NSrc = (typeof SOURCE_OPTIONS)[number];

function summary(A: Adjacency, n: number, seed: number) {
  const C = averageClustering(A, n);
  const ps = pathStats(A, n);
  const r = rng(seed);
  let Cr = 0;
  let Lr = 0;
  let Er = 0;
  const N = 10;
  for (let k = 0; k < N; k++) {
    const R = rewireDegreePreserving(A, n, r, 10);
    Cr += averageClustering(R, n) / N;
    const pr = pathStats(R, n);
    Lr += pr.charPath / N;
    Er += pr.efficiency / N;
  }
  const gamma = C / Cr;
  const lambda = ps.charPath / Lr;
  // Mean distance between connected electrodes on the drawing (0..1 of the head diameter) is shown elsewhere.
  return { C, L: ps.charPath, E: ps.efficiency, Cr, Lr, Er, gamma, lambda, sigma: gamma / lambda };
}

export default function GMVolume() {
  const [data, setData] = useState<GmData | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadGmEegbci().then(setData, (e) => setError(String(e)));
    loadLeadfieldFixed().then(setLf, (e) => setError(String(e)));
  }, []);
  const [nSrc, setNSrc] = useState<NSrc>('100');
  const [snr, setSnr] = useState(3);
  const [dens, setDens] = useState(0.1);
  const [seed, setSeed] = useState(1);

  const G = useMemo(() => (lf && data ? pickMontage(lf, data.meta.channels) : null), [lf, data]);
  const layout = useMemo(() => (data ? headLayout(data.meta.channels, data.meta.pos2d, 300) : null), [data]);

  const sim = useMemo(() => {
    if (!G) return null;
    return simulateIndependent(G.G, G.nChan, G.nSrc, { nSources: Number(nSrc), snr, seed, nSamples: 300 });
  }, [G, nSrc, snr, seed]);

  const res = useMemo(() => {
    if (!sim || !G || !layout) return null;
    const n = G.nChan;
    const out = (['coh', 'wpli'] as const).map((k) => {
      const A = thresholdDensity(sim[k], n, dens);
      // mean drawn length of the edges, as a fraction of the head diameter
      let len = 0;
      let m = 0;
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++)
          if (A[i * n + j]) {
            len += Math.hypot(layout.xy[i][0] - layout.xy[j][0], layout.xy[i][1] - layout.xy[j][1]);
            m++;
          }
      return { A, deg: degrees(A, n), s: summary(A, n, 7), len: m ? len / m / (2 * layout.r) : 0 };
    });
    return { n, coh: out[0], wpli: out[1] };
  }, [sim, G, layout, dens]);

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
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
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
      <p className="demo-note">
        {nSrc === '5124' ? 'Every one of the 5124' : `${nSrc} randomly chosen`} sources of the fsaverage cortex, each an independent random signal (300 samples: 30
        epochs × 10 frequency bins), no source coupled to any other; template 3-layer head model, 64 electrodes, average reference, white sensor noise. The
        same edge density for both measures; γ, λ and σ against 10 degree-preserving random graphs.
      </p>
      {code}
    </div>
  );
}
