/**
 * Simulated, in the spirit of Hipp et al. (2012): A (left postcentral) and B (right postcentral)
 * share a slow amplitude envelope but not their phases. Envelope correlation between a seed and
 * every ico-3 source, plain and after orthogonalizing each signal on the seed (log power, both
 * directions averaged), and both as a function of distance from the seed.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { vertexDistance, type SourceMesh } from '../../../lib/data/sourceModel';
import { envelopeCorrelation, type Complex } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented } from '../ui';
import { hippCode } from './code/sourceConnectivity';
import { SM_ENV, SM_T } from './SCMeasures';
import { useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage, identityCov } from './saShared';
import { CONN_DEFAULT, connSites, projectComplex, simulateConn } from './scConn';

export const HP_STEP = 6; // every 6th sample of the analytic signal (envelopes are slow)
export const HP_BINS = [0, 2, 4, 6, 8, 10, 12, 14];

function nearestIco3(mesh: SourceMesh, v: number): number {
  let best = mesh.ico3[0];
  for (const u of mesh.ico3) if (vertexDistance(mesh, u, v) < vertexDistance(mesh, best, v)) best = u;
  return best;
}

export default function SCClassicHipp() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const [show, setShow] = useState<'plain' | 'orth'>('plain');
  const [seedPick, setSeed] = useState<number | null>(null);

  const base = useMemo(() => {
    if (!ready || !mesh || !lf) return null;
    const lfm = cachedMontage(lf, '64');
    const sites = connSites(mesh);
    const op = cachedMinNorm('64-white-MNE', lfm, identityCov(64), 'MNE');
    const sim = simulateConn(lfm, sites, { ...CONN_DEFAULT, ampA: SM_ENV.ampA, ampB: SM_ENV.ampB }, { nTimes: SM_T, seed: SM_ENV.seed, envelopeOnly: true, sharedEnv: SM_ENV.sharedEnv });
    const sub: Complex[] = sim.sensors.map((s) => ({ re: s.re.filter((_, t) => t % HP_STEP === 0), im: s.im.filter((_, t) => t % HP_STEP === 0) }));
    const ico3 = Array.from(mesh.ico3);
    const est = projectComplex(op.K, 64, ico3, sub);
    return { sites, ico3, est, K: op.K, sub, truth: envelopeCorrelation(sim.zA, sim.zB, { log: true }) };
  }, [ready, mesh, lf]);
  const seed = seedPick ?? base?.sites.A ?? 0;

  const res = useMemo(() => {
    if (!base || !mesh) return null;
    const ks = base.ico3.indexOf(seed); // −1 when the seed is not an ico-3 source
    const [z] = projectComplex(base.K, 64, [seed], base.sub);
    const plain = new Float32Array(base.ico3.length);
    const orth = new Float32Array(base.ico3.length);
    base.est.forEach((y, k) => {
      if (k === ks) return;
      plain[k] = envelopeCorrelation(z, y, { log: true });
      orth[k] = envelopeCorrelation(z, y, { log: true, orthogonalize: true });
    });
    const dist = base.ico3.map((v) => vertexDistance(mesh, seed, v) * 100);
    const binMean = (x: Float32Array) =>
      HP_BINS.slice(0, -1).map((b0, i) => {
        const sel = dist.map((d, k) => (k !== ks && d >= b0 && d < HP_BINS[i + 1] ? k : -1)).filter((k) => k >= 0);
        return sel.length ? sel.reduce((a, k) => a + x[k], 0) / sel.length : NaN;
      });
    const kB = base.ico3.indexOf(nearestIco3(mesh, base.sites.B));
    let peak = -1;
    orth.forEach((v, k) => {
      if (dist[k] > 3 && (peak < 0 || v > orth[peak])) peak = k;
    });
    return { plain, orth, curvePlain: binMean(plain), curveOrth: binMean(orth), atB: { plain: plain[kB], orth: orth[kB] }, peak };
  }, [base, mesh, seed]);
  const markers = useMemo(
    () =>
      base
        ? [
            { vertex: seed, color: 'var(--c-pitfall)', label: 'seed', ghost: false },
            ...(seed !== base.sites.A ? [{ vertex: base.sites.A, color: 'var(--fig-accent)', label: 'A', ghost: false }] : []),
            { vertex: base.sites.B, color: 'var(--fig-accent)', label: 'B', ghost: false },
          ]
        : [],
    [base, seed],
  );
  const name = (v: number) => (mesh && mesh.label[v] >= 0 ? `${mesh.labelNames[mesh.label[v]]} (${mesh.hemi[v] ? 'R' : 'L'})` : 'medial wall');
  const values = res ? (show === 'plain' ? res.plain : res.orth) : null;
  const lim = show === 'plain' ? 0.6 : 0.2;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Map"
          options={[
            { value: 'plain', label: 'envelope correlation' },
            { value: 'orth', label: 'orthogonalized' },
          ]}
          value={show}
          onChange={setShow}
        />
      </div>
      <BrainView
        mesh={mesh}
        values={values}
        colormap="diverging"
        limits={[-lim, lim]}
        threshold={0.1 * lim}
        views={['dorsal', 'lateral-left', 'lateral-right', 'posterior']}
        columns={2}
        markers={markers}
        onPick={setSeed}
        colorbar={{ label: show === 'plain' ? 'envelope correlation' : 'orthogonalized' }}
        ariaLabel="Envelope correlation between the seed and every source, plain or orthogonalized"
      />
      {res && base && mesh ? (
        <>
          <LinePlot
            x={HP_BINS.slice(0, -1).map((b, i) => (b + HP_BINS[i + 1]) / 2)}
            series={[
              { y: res.curvePlain, label: 'plain', color: 'var(--accent)' },
              { y: res.curveOrth, label: 'orthogonalized', color: 'var(--c-pitfall)' },
            ]}
            xLabel="distance from the seed (cm)"
            yLabel="mean correlation"
            yDomain={[-0.05, 0.6]}
            xDomain={[0, 14]}
            height={200}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>plain</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>orthogonalized</span>
          </div>
          <div className="demo-readout">
            <span>
              true A–B envelope correlation: <b>{base.truth.toFixed(2)}</b>
            </span>
            <span>
              at B: plain <b>{res.atB.plain.toFixed(2)}</b>, orthogonalized <b>{res.atB.orth.toFixed(2)}</b>
            </span>
            {res.peak >= 0 && (
              <span>
                orthogonalized peak beyond 3 cm: <b>{res.orth[res.peak].toFixed(2)}</b> in {name(base.ico3[res.peak])}, {(vertexDistance(mesh, base.ico3[res.peak], base.sites.B) * 100).toFixed(1)} cm from B
              </span>
            )}
          </div>
          <p className="demo-note">
            Simulated: A and B 40 nA·m RMS, independent phases, a shared slow amplitude envelope; C 40 nA·m; 300 background sources; white sensor noise; 64 electrodes, MNE
            (λ² = 1/9); log power envelopes of 1000 samples; 1284 ico-3 sources. Click the cortex to move the seed.
          </p>
        </>
      ) : (
        <p className="demo-note">Loading the template…</p>
      )}
      <CodeBlock code={hippCode()} title="MNE-Python: the same maps" />
    </div>
  );
}
