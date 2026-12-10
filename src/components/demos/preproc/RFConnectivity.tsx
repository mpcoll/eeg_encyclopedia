/**
 * Simulated: 400 independent background sources (radial dipoles 1.5 cm below the scalp) and sensor
 * noise, with no true connectivity at all. Channel correlations then come from volume conduction and
 * from the reference. Left: mean correlation against electrode distance for each scheme. Right: the
 * correlation of one seed electrode with every other electrode under the chosen scheme.
 */
import { useEffect, useMemo, useState } from 'react';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { HEAD_RADIUS } from '../../../lib/dsp/sphereEEG';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { connectivityCode } from './code/referencing';
import { CN_SENSOR2, CN_SIGMA2, FAR_CM } from './rfConstants';
import { backgroundLeadField, capElectrodes, scalpOf, schemeMatrix, transformedCov, unitOf, SCHEME_LABEL, type Scheme } from './rfSim';

const GRID = gridPoints();
export const CN_SCHEMES: Scheme[] = ['infinity', 'cz', 'mastoids', 'average', 'rest', 'csd'];
export const CN_SEEDS = ['O1', 'T7', 'Fz', 'C4'] as const;
type Seed = (typeof CN_SEEDS)[number];
const COLORS: Record<string, string> = {
  infinity: 'var(--text)',
  cz: 'var(--c-pitfall)',
  mastoids: 'var(--c-choose)',
  average: 'var(--accent)',
  rest: 'var(--c-decide)',
  csd: 'var(--c-math)',
};
/** Distance bins (cm, chord distance on a 9 cm head). */
const BIN_W = 2;
const BIN_MAX = 18;

interface Derived {
  names: string[];
  scalpIdx: number[];
  corr: Record<string, Float64Array[]>;
  dist: number[][];
}

function derive(): Derived {
  const names = capElectrodes('64').filter((n) => n !== 'Nose');
  const scalp = scalpOf('64');
  const scalpIdx = scalp.map((n) => names.indexOf(n));
  const L = backgroundLeadField(names);
  const corr: Record<string, Float64Array[]> = {};
  for (const s of CN_SCHEMES) {
    const C = transformedCov(schemeMatrix(s, names, scalp), L, CN_SIGMA2, CN_SENSOR2);
    corr[s] = C.map((row, i) => row.map((c, j) => (C[i][i] > 1e-9 && C[j][j] > 1e-9 ? c / Math.sqrt(C[i][i] * C[j][j]) : NaN)));
  }
  const u = names.map(unitOf);
  const dist = u.map((a) => u.map((b) => 100 * HEAD_RADIUS * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])));
  return { names, scalpIdx, corr, dist };
}

/** Mean correlation per distance bin and mean |r| of distant pairs, over the cap's scalp channels. */
export function summarize(d: Derived, s: Scheme) {
  const nb = BIN_MAX / BIN_W;
  const sum = new Float64Array(nb);
  const cnt = new Float64Array(nb);
  let far = 0;
  let nFar = 0;
  for (const i of d.scalpIdx)
    for (const j of d.scalpIdx) {
      if (j <= i) continue;
      const r = d.corr[s][i][j];
      if (!Number.isFinite(r)) continue;
      const b = Math.min(nb - 1, Math.floor(d.dist[i][j] / BIN_W));
      sum[b] += r;
      cnt[b]++;
      if (d.dist[i][j] >= FAR_CM) {
        far += Math.abs(r);
        nFar++;
      }
    }
  return { curve: Array.from(sum, (v, b) => (cnt[b] ? v / cnt[b] : NaN)), farAbs: far / nFar, nFar };
}

let cached: Derived | null = null;
export function connectivityData(): Derived {
  return (cached ??= derive());
}

export default function RFConnectivity() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [scheme, setScheme] = useState<Scheme>('cz');
  const [seed, setSeed] = useState<Seed>('O1');
  const d = useMemo(() => (ready ? connectivityData() : null), [ready]);
  const summaries = useMemo(() => (d ? Object.fromEntries(CN_SCHEMES.map((s) => [s, summarize(d, s)])) : null), [d]);
  const W = useMemo(() => {
    if (!d) return null;
    const used = scheme === 'csd' ? d.scalpIdx : d.names.map((_, i) => i);
    return { used, W: splineMatrix(used.map((i) => unitOf(d.names[i])), GRID.map((g) => (g && g[2] >= Math.cos((122 * Math.PI) / 180) ? g : null))) };
  }, [d, scheme === 'csd']);

  const controls = (
    <>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Scheme</div>
          <div className="demo-seg" role="group" aria-label="Scheme" style={{ fontSize: '0.8rem' }}>
            {CN_SCHEMES.map((s) => (
              <button key={s} type="button" aria-pressed={s === scheme} onClick={() => setScheme(s)} style={{ padding: '0.3rem 0.5rem' }}>
                {s === 'infinity' ? 'Infinity' : SCHEME_LABEL[s]}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented label="Seed electrode" options={CN_SEEDS.map((s) => ({ value: s, label: s }))} value={seed} onChange={setSeed} />
      </div>
    </>
  );
  const code = <CodeBlock code={connectivityCode(scheme, seed)} title="MNE-Python: the same simulation" />;
  if (!d || !summaries || !W)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  const si = d.names.indexOf(seed);
  const seedVals = W.used.map((i) => (i === si ? 1 : d.corr[scheme][si][i]));
  const finite = seedVals.map((v) => (Number.isFinite(v) ? v : 0));
  const map = interpolate(W.W, finite);
  const x = Array.from({ length: BIN_MAX / BIN_W }, (_, b) => (b + 0.5) * BIN_W);
  const sm = summaries[scheme];
  const si0 = summaries.infinity;
  const refSites = scheme === 'cz' ? ['Cz'] : scheme === 'mastoids' ? ['TP9', 'TP10'] : [];
  const electrodes = W.used.map((i) => ({ u: unitOf(d.names[i]) as Vec3, name: d.names[i], highlight: d.names[i] === seed || refSites.includes(d.names[i]) }));
  const seedFar = W.used.filter((i) => i !== si && d.dist[si][i] >= FAR_CM && Number.isFinite(d.corr[scheme][si][i]));
  const seedFarMean = seedFar.reduce((a, i) => a + d.corr[scheme][si][i], 0) / seedFar.length;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Correlation between channels vs distance</div>
          <LinePlot
            x={x}
            width={400}
            height={260}
            xDomain={[0, BIN_MAX]}
            yDomain={[-0.4, 1]}
            xLabel="Distance between electrodes (cm)"
            yLabel="mean correlation"
            vlines={[{ x: FAR_CM, color: 'var(--text-muted)', label: `${FAR_CM} cm` }]}
            series={CN_SCHEMES.map((s) => ({
              y: summaries[s].curve,
              color: COLORS[s],
              label: s === 'infinity' ? 'infinity' : SCHEME_LABEL[s],
              dashed: s !== scheme && s !== 'infinity',
            }))}
          />
          <div className="demo-legend">
            {CN_SCHEMES.map((s) => (
              <span key={s} style={{ ['--sw' as string]: COLORS[s] }}>
                {s === 'infinity' ? 'infinity' : SCHEME_LABEL[s]}
              </span>
            ))}
          </div>
          <p className="demo-note">Solid: infinity and the chosen scheme. Dashed: the other schemes. Pairs of the 66 scalp channels, in 2 cm bins.</p>
        </div>
        <div>
          <div className="demo-panel-title">
            Correlation with {seed}, {scheme === 'infinity' ? 'relative to infinity' : scheme === 'csd' ? 'CSD' : scheme === 'rest' ? 'REST' : `referenced to ${scheme === 'cz' ? 'Cz' : SCHEME_LABEL[scheme].toLowerCase()}`}
          </div>
          <HeadMap values={map} vmax={1} unit="r" electrodes={electrodes} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          pairs ≥ {FAR_CM} cm apart, mean |r|: <b>{sm.farAbs.toFixed(2)}</b> (infinity {si0.farAbs.toFixed(2)})
        </span>
        <span>
          {seed} with electrodes ≥ {FAR_CM} cm away: mean r <b>{(seedFarMean >= 0 ? '+' : '−') + Math.abs(seedFarMean).toFixed(2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated data: 400 independent radial sources 1.5 cm below the scalp of a four-shell sphere, spread over the upper head, plus independent noise at each
        electrode; no two sources are connected, so every correlation here is produced by volume conduction and the reference. Correlations are exact (computed from
        the covariance, not from a finite recording).{scheme === 'cz' ? ' Cz itself is flat under the Cz reference and is left out.' : ''}
      </p>
      {code}
    </div>
  );
}
