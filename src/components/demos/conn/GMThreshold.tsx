/**
 * Real data: the group-average alpha connectivity matrix of 20 EEGBCI participants, turned into a
 * graph by a threshold, drawn on the head, with its graph metrics and communities.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadGmEegbci, type GmCondition, type GmData, type GmMeasure } from '../../../lib/data/gmEegbci';
import {
  degrees,
  louvain,
  maximumSpanningTree,
  modularity,
  nEdges,
  nPairs,
  pathStats,
  smallWorld,
  thresholdAbsolute,
  thresholdDensity,
  averageClustering,
} from '../../../lib/dsp/graph';
import { rng } from '../../../lib/dsp/random';
import { COMMUNITY_COLORS, HeadGraph, degreeSizes, headLayout } from './gmShared';
import { thresholdCode } from './code/graphMetrics';

type Mode = 'density' | 'absolute' | 'mst';

export default function GMThreshold() {
  const [data, setData] = useState<GmData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadGmEegbci().then(setData, (e) => setError(String(e)));
  }, []);
  const [cond, setCond] = useState<GmCondition>('closed');
  const [measure, setMeasure] = useState<GmMeasure>('coh');
  const [mode, setMode] = useState<Mode>('density');
  const [dens, setDens] = useState(0.1);
  const [thr, setThr] = useState(0.5);
  const [colorBy, setColorBy] = useState<'community' | 'none'>('community');

  const layout = useMemo(() => (data ? headLayout(data.meta.channels, data.meta.pos2d, 300) : null), [data]);

  const res = useMemo(() => {
    if (!data) return null;
    const n = data.n;
    const W = data.mean[cond][measure];
    const A = mode === 'density' ? thresholdDensity(W, n, dens) : mode === 'absolute' ? thresholdAbsolute(W, n, thr) : maximumSpanningTree(W, n);
    const m = nEdges(A, n);
    const deg = degrees(A, n);
    const ps = pathStats(A, n);
    const C = averageClustering(A, n);
    const sw = m >= 2 && m < nPairs(n) ? smallWorld(A, n, rng(1), 10) : null;
    const comm = louvain(A, n);
    const Q = m > 0 ? modularity(A, n, comm) : 0;
    const nComm = new Set(Array.from(comm)).size;
    // Smallest and largest weight among kept edges, for edge shading
    let wmin = Infinity;
    let wmax = -Infinity;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++)
        if (A[i * n + j]) {
          wmin = Math.min(wmin, W[i * n + j]);
          wmax = Math.max(wmax, W[i * n + j]);
        }
    let hub = 0;
    for (let i = 1; i < n; i++) if (deg[i] > deg[hub]) hub = i;
    return { n, W, A, m, deg, ps, C, sw, comm, Q, nComm, wmin, wmax, hub, meanDeg: (2 * m) / n };
  }, [data, cond, measure, mode, dens, thr]);

  const controls = (
    <div className="demo-controls">
      <Segmented<GmCondition>
        label="Recording"
        options={[
          { value: 'closed', label: 'Eyes closed' },
          { value: 'open', label: 'Eyes open' },
        ]}
        value={cond}
        onChange={setCond}
      />
      <Segmented<GmMeasure>
        label="Connectivity measure"
        options={[
          { value: 'coh', label: 'Coherence' },
          { value: 'wpli', label: 'wPLI' },
        ]}
        value={measure}
        onChange={setMeasure}
      />
      <Segmented<Mode>
        label="Threshold"
        options={[
          { value: 'density', label: 'Density' },
          { value: 'absolute', label: 'Absolute' },
          { value: 'mst', label: 'Spanning tree' },
        ]}
        value={mode}
        onChange={setMode}
      />
      {mode === 'density' && <Slider label="Density (edges kept)" value={dens} min={0.02} max={0.5} step={0.01} format={(v) => `${Math.round(v * 100)}%`} onChange={setDens} />}
      {mode === 'absolute' && <Slider label="Keep edges with weight ≥" value={thr} min={0.1} max={0.9} step={0.01} format={(v) => v.toFixed(2)} onChange={setThr} />}
      <Segmented<'community' | 'none'>
        label="Node colour"
        options={[
          { value: 'community', label: 'Communities' },
          { value: 'none', label: 'None' },
        ]}
        value={colorBy}
        onChange={setColorBy}
      />
    </div>
  );
  const code = <CodeBlock title="mne-connectivity and networkx" code={thresholdCode({ cond, measure, mode, density: dens, thr })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !res || !layout)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the connectivity matrices…</p>
        {code}
      </div>
    );
  const colors = colorBy === 'community' ? Array.from(res.comm, (c) => COMMUNITY_COLORS[c % COMMUNITY_COLORS.length]) : undefined;
  const ch = data.meta.channels;
  const sw = res.sw;
  return (
    <div>
      {controls}
      <div style={{ maxWidth: 420, margin: '0.6rem auto 0' }}>
        <HeadGraph
          layout={layout}
          A={res.A}
          W={res.W}
          weightRange={[res.wmin, res.wmax]}
          nodeColors={colors}
          nodeSize={degreeSizes(res.deg)}
          labels={ch.map((c, i) => `${c}: degree ${res.deg[i]}`)}
          ariaLabel={`Network of ${res.m} edges between 64 electrodes drawn on a head seen from above`}
        />
      </div>
      <div className="demo-readout">
        <span>
          <b>{res.m}</b> edges, density <b>{fmt(res.m / nPairs(res.n), 2)}</b>, mean degree <b>{fmt(res.meanDeg, 2)}</b>; weakest edge kept{' '}
          <b>{Number.isFinite(res.wmin) ? res.wmin.toFixed(3) : '–'}</b>
        </span>
        <span>
          clustering C <b>{fmt(res.C, 2)}</b>, mean path length L <b>{fmt(res.ps.charPath, 3)}</b>, global efficiency <b>{fmt(res.ps.efficiency, 2)}</b>
        </span>
        <span>
          largest connected component <b>{res.ps.giant}</b> of 64 electrodes; most connected: <b>{ch[res.hub]}</b> ({res.deg[res.hub]} edges)
        </span>
        {sw && (
          <span>
            vs 10 degree-preserving random graphs: γ = C/C<sub>rand</sub> <b>{fmt(sw.gamma, 2)}</b>, λ = L/L<sub>rand</sub> <b>{fmt(sw.lambda, 2)}</b>, σ = γ/λ{' '}
            <b>{fmt(sw.sigma, 2)}</b>
          </span>
        )}
        <span>
          Louvain: <b>{res.nComm}</b> communities{res.nComm > res.n / 2 ? ' (mostly isolated electrodes)' : ''}, modularity Q <b>{fmt(res.Q, 2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Group mean of 20 participants’ alpha (8–12.5 Hz) {measure === 'coh' ? 'coherence' : 'wPLI'} matrices, each from 30 two-second epochs of a one-minute
        baseline. Edges are shaded by weight (darker = stronger) and nodes sized by degree. The random graphs keep every electrode’s degree and swap
        edges ten times per edge; σ and the Louvain communities depend on random choices, and the browser and networkx will not draw the same ones.
      </p>
      {code}
    </div>
  );
}
