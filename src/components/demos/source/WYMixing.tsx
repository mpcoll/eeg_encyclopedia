/**
 * Two independent cortical sources: how strongly they are mixed at the electrodes, and how much of
 * that mixing a minimum-norm-family estimate undoes. All correlations are exact expected values,
 * computed from the covariance of the simulated data (no sampling noise):
 *   C = σ² (g_A g_Aᵀ + g_B g_Bᵀ + ρ (g_A g_Bᵀ + g_B g_Aᵀ)) + σ_n² P,
 * with P the average-reference projector, and for the source estimates cov(s, t) = k_s C k_tᵀ.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { type ViewName } from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, loadSourceMesh, nearestVertex, pickMontage, vertexDistance, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import { makeMinNorm, type MinNormMethod } from '../../../lib/dsp/inverse';
import { mixingCode } from './code/whySource';

type PairKey = 'occ' | 'motpar' | 'fronttemp' | 'aud';
export const PAIRS: Record<PairKey, { label: string; a: [number, number, number]; b: [number, number, number]; views: ViewName[] }> = {
  occ: { label: 'Left and right occipital', a: [-0.02, -0.09, 0.0], b: [0.02, -0.09, 0.0], views: ['posterior', 'ventral'] },
  motpar: { label: 'Left motor and parietal', a: [-0.035, -0.02, 0.055], b: [-0.045, -0.05, 0.035], views: ['lateral-left', 'dorsal'] },
  fronttemp: { label: 'Left frontal and temporal', a: [-0.045, 0.02, 0.01], b: [-0.055, -0.02, 0.005], views: ['lateral-left', 'ventral'] },
  aud: { label: 'Left and right auditory', a: [-0.055, -0.02, 0.005], b: [0.055, -0.02, 0.005], views: ['lateral-left', 'lateral-right'] },
};

const corrFromCov = (cxy: number, cxx: number, cyy: number) => cxy / Math.sqrt(cxx * cyy);

/** Everything the demo shows, for a montage, two sources, SNR, coupling and method (exported for tests). */
export function mixingStats(lf: Leadfield, A: number, B: number, snr: number, rho: number, method: MinNormMethod) {
  const n = lf.nChan;
  const N = lf.nSrc;
  const gA = Float64Array.from({ length: n }, (_, c) => lf.G[c * N + A]);
  const gB = Float64Array.from({ length: n }, (_, c) => lf.G[c * N + B]);
  const sig2 = 100; // both sources 10 nA·m RMS
  const C = new Float64Array(n * n);
  let psig = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const v = sig2 * (gA[i] * gA[j] + gB[i] * gB[j] + rho * (gA[i] * gB[j] + gB[i] * gA[j]));
      C[i * n + j] = v;
      if (i === j) psig += v;
    }
  psig /= n;
  // Average-referenced white noise with RMS = signal RMS / snr: σ_n² (1 − 1/n) = psig / snr².
  const sn2 = psig / (snr * snr) / (1 - 1 / n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) C[i * n + j] += sn2 * ((i === j ? 1 : 0) - 1 / n);
  const noiseCov = new Float64Array(n * n);
  for (let i = 0; i < n; i++) noiseCov[i * n + i] = sn2;
  const inv = makeMinNorm({ G: lf.G, nChan: n, nSrc: N }, noiseCov, method);
  // C kᵀ for every source: var and covariance with the seed (source A)
  const CkA = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += C[i * n + j] * inv.K[A * n + j];
    CkA[i] = s;
  }
  const varA = inv.K.subarray(A * n, A * n + n).reduce((acc, k, i) => acc + k * CkA[i], 0);
  const srcCorr = new Float32Array(N);
  const Ck = new Float64Array(n);
  for (let s = 0; s < N; s++) {
    const ks = inv.K.subarray(s * n, s * n + n);
    let cov = 0;
    for (let i = 0; i < n; i++) cov += ks[i] * CkA[i];
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < n; j++) acc += C[i * n + j] * ks[j];
      Ck[i] = acc;
    }
    let vs = 0;
    for (let i = 0; i < n; i++) vs += ks[i] * Ck[i];
    srcCorr[s] = corrFromCov(cov, vs, varA);
  }
  const argmax = (g: Float64Array) => g.reduce((k, v, i, a) => (Math.abs(v) > Math.abs(a[k]) ? i : k), 0);
  const eA = argmax(gA);
  const eB = argmax(gB);
  const elecCorr = Float64Array.from({ length: n }, (_, i) => corrFromCov(C[i * n + eA], C[i * n + i], C[eA * n + eA]));
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < n; i++) {
    ab += gA[i] * gB[i];
    aa += gA[i] * gA[i];
    bb += gB[i] * gB[i];
  }
  return {
    gA,
    gB,
    topoR: ab / Math.sqrt(aa * bb),
    eA,
    eB,
    elecR: elecCorr[eB],
    elecCorr,
    srcR: srcCorr[B],
    srcCorr,
  };
}

export default function WYMixing() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lfAll, setLfAll] = useState<Leadfield | null>(null);
  const [pair, setPair] = useState<PairKey>('fronttemp');
  const [montage, setMontage] = useState<MontageName>('64');
  const [snr, setSnr] = useState(3);
  const [rho, setRho] = useState(0);
  const method: MinNormMethod = 'dSPM';
  const [bPick, setBPick] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(([m, l]) => {
      if (!live) return;
      setMesh(m);
      setLfAll(l);
    });
    return () => {
      live = false;
    };
  }, []);
  const lf = useMemo(() => (lfAll && mesh ? pickMontage(lfAll, montage, { mesh }) : null), [lfAll, mesh, montage]);
  const AB = useMemo(() => {
    if (!mesh) return null;
    const p = PAIRS[pair];
    return { A: nearestVertex(mesh, p.a), B: bPick ?? nearestVertex(mesh, p.b) };
  }, [mesh, pair, bPick]);
  const res = useMemo(() => (lf && AB ? mixingStats(lf, AB.A, AB.B, snr, rho, method) : null), [lf, AB, snr, rho, method]);
  const markers = useMemo(
    () =>
      AB
        ? [
            { vertex: AB.A, color: 'var(--fig-pos)', label: 'A' },
            { vertex: AB.B, color: 'var(--fig-neg)', label: 'B' },
          ]
        : [],
    [AB],
  );

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<PairKey>
          label="Sources"
          value={pair}
          onChange={(v) => {
            setPair(v);
            setBPick(null);
          }}
          options={(Object.keys(PAIRS) as PairKey[]).map((k) => ({ value: k, label: PAIRS[k].label }))}
        />
      </div>
      <div className="demo-controls">
        <Segmented<MontageName> label="Electrodes" value={montage} onChange={setMontage} options={[{ value: '19', label: '19' }, { value: '32', label: '32' }, { value: '64', label: '64' }, { value: 'all', label: '86' }]} />
      </div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio (RMS)" value={snr} min={0.5} max={20} step={0.5} onChange={setSnr} />
        <Slider label="True correlation between A and B" value={rho} min={-0.9} max={0.9} step={0.1} format={(v) => v.toFixed(1)} onChange={setRho} />
      </div>
    </>
  );
  const code = <CodeBlock code={mixingCode(PAIRS[pair], montage, snr, rho, method)} />;
  if (!mesh || !lf || !AB || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the template head model…</p>
        {code}
      </div>
    );
  const dist = vertexDistance(mesh, AB.A, AB.B) * 100;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <ScalpMap mesh={mesh} channels={lf.channels} values={res.gA.map((v) => v * 10)} unit="µV" title="Scalp map of A (10 nA·m)" highlight={[lf.channels[res.eA]]} />
        <ScalpMap mesh={mesh} channels={lf.channels} values={res.gB.map((v) => v * 10)} unit="µV" title="Scalp map of B (10 nA·m)" highlight={[lf.channels[res.eB]]} />
      </div>
      <div className="demo-readout">
        <span>
          sources <b>{fmt(dist, 2)}</b> cm apart
        </span>
        <span>
          correlation of the two scalp maps <b>{res.topoR.toFixed(2)}</b>
        </span>
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <ScalpMap mesh={mesh} channels={lf.channels} values={res.elecCorr} vmax={1} unit="r" title={`Correlation with ${lf.channels[res.eA]} (the electrode where A is largest)`} highlight={[lf.channels[res.eA], lf.channels[res.eB]]} />
        </div>
        <div>
          <div className="demo-panel-title">Correlation with the {method} estimate at A</div>
          <BrainView mesh={mesh} values={res.srcCorr} limits={[-1, 1]} threshold={0.05} views={PAIRS[pair].views} markers={markers} onPick={setBPick} colorbar={{ label: 'r' }} ariaLabel={`Correlation of every source estimate with the estimate at A, ${method}`} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          true correlation <b>{rho.toFixed(1)}</b>
        </span>
        <span>
          electrodes {lf.channels[res.eA]}–{lf.channels[res.eB]} <b>{res.eA === res.eB ? '1 (same electrode)' : res.elecR.toFixed(2)}</b>
        </span>
        <span>
          source estimates A–B <b>{res.srcR.toFixed(2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated on the fsaverage template: two sources with the same strength (10 nA·m RMS) and fixed orientations normal to the cortex, average-referenced white noise. Correlations are the exact values expected over a long recording, and are the same for MNE, dSPM and sLORETA, which differ only by a scaling of each source. Click the cortex to move source B.
      </p>
      {code}
    </div>
  );
}
