/**
 * Simulated, time domain: the same model as the seed map (A, B, C, background, noise), 6000
 * samples of narrow-band analytic signals at 64 electrodes, minimum-norm source time courses at
 * five sources, and five connectivity measures for four pairs: which ones survive field spread?
 */
import { useMemo, useState } from 'react';
import { coherency, envelopeCorrelation, wpli, type Complex } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { measuresCode } from './code/sourceConnectivity';
import { useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage, identityCov } from './saShared';
import { CONN_DEFAULT, connSites, projectComplex, simulateConn } from './scConn';

export type CouplingKind = 'phase' | 'envelope';
export const SM_T = 6000;
export const SM_ENV = { ampA: 40, ampB: 40, sharedEnv: 0.5, seed: 2 };

export function measureRow(x: Complex, y: Complex) {
  const c = coherency(x, y);
  return {
    coh: Math.hypot(c.re, c.im),
    im: Math.abs(c.im),
    wpli: wpli(x, y),
    aec: envelopeCorrelation(x, y),
    orth: envelopeCorrelation(x, y, { orthogonalize: true }),
  };
}
const COLS = [
  { key: 'coh', label: '|coherency|' },
  { key: 'im', label: '|imag. coherency|' },
  { key: 'wpli', label: 'wPLI' },
  { key: 'aec', label: 'envelope corr.' },
  { key: 'orth', label: 'orthogonalized env. corr.' },
] as const;

export default function SCMeasures() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const [kind, setKind] = useState<CouplingKind>('phase');
  const [lag, setLag] = useState(90);
  const [coupling, setCoupling] = useState(0.6);

  const res = useMemo(() => {
    if (!ready || !mesh || !lf) return null;
    const lfm = cachedMontage(lf, '64');
    const sites = connSites(mesh);
    const op = cachedMinNorm('64-white-MNE', lfm, identityCov(64), 'MNE');
    const cfg = kind === 'phase' ? { ...CONN_DEFAULT, lagDeg: lag, coupling } : { ...CONN_DEFAULT, ampA: SM_ENV.ampA, ampB: SM_ENV.ampB };
    const sim = simulateConn(lfm, sites, cfg, kind === 'phase' ? { nTimes: SM_T, seed: 1 } : { nTimes: SM_T, seed: SM_ENV.seed, envelopeOnly: true, sharedEnv: SM_ENV.sharedEnv });
    const [a, an, b, bn, c] = projectComplex(op.K, 64, [sites.A, sites.An, sites.B, sites.Bn, sites.C], sim.sensors);
    return [
      { pair: 'A–B, the true sources', what: 'coupled', ...measureRow(sim.zA, sim.zB) },
      { pair: 'A–B estimated', what: 'coupled', ...measureRow(a, b) },
      { pair: 'A – 2 cm from A', what: 'not coupled (leakage)', ...measureRow(a, an) },
      { pair: 'A–C', what: 'not coupled', ...measureRow(a, c) },
      { pair: '2 cm from A – 2 cm from B', what: 'not coupled (ghost)', ...measureRow(an, bn) },
    ];
  }, [ready, mesh, lf, kind, lag, coupling]);

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="A and B share"
          options={[
            { value: 'phase', label: 'phase (lagged)' },
            { value: 'envelope', label: 'amplitude envelope only' },
          ]}
          value={kind}
          onChange={setKind}
        />
      </div>
      {kind === 'phase' && (
        <div className="demo-controls">
          <Slider label="Phase lag of B behind A" value={lag} min={0} max={180} step={15} unit="°" onChange={setLag} />
          <Slider label="Coupling (coherence of A and B)" value={coupling} min={0} max={1} step={0.1} onChange={setCoupling} />
        </div>
      )}
      {res ? (
        <>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>pair</th>
                  {COLS.map((c) => (
                    <th key={c.key}>{c.label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {res.map((r) => (
                  <tr key={r.pair}>
                    <td>
                      {r.pair}
                      <br />
                      <span style={{ color: 'var(--text-muted)', fontSize: '0.8em' }}>{r.what}</span>
                    </td>
                    {COLS.map((c) => (
                      <td key={c.key}>{r[c.key].toFixed(2)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-note">
            Simulated: {kind === 'phase' ? `A and B 20 nA·m RMS, coherence ${coupling.toFixed(1)} at a ${lag}° lag` : 'A and B 40 nA·m RMS with independent phases and a shared slow amplitude envelope'}; C
            40 nA·m; 300 background sources; white sensor noise; 64 electrodes, MNE (λ² = 1/9), {SM_T} samples of the analytic signal. Values near 0.05 are the estimation
            noise of uncoupled signals.
          </p>
        </>
      ) : (
        <p className="demo-note">Loading the template…</p>
      )}
      <CodeBlock code={measuresCode(kind, lag, coupling)} title="MNE-Python: the same table" />
    </div>
  );
}
