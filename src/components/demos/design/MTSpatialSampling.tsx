/**
 * Spatial sampling: a dipole in a four-shell sphere, its true scalp potential, the same potential
 * sampled by a montage and interpolated with spherical splines (as MNE's interpolate_bads), and the
 * error of the interpolated map inside the 10-20 ring, for montages of 19 to 256 electrodes.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints, GRID, MAX_ANGLE } from '../foundations/HeadMap';
import { WrapSeg } from './designPlots';
import { LogLogPlot } from './hwPlots';
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type Vec3 } from '../../../lib/dsp/sphereEEG';
import {
  applyWeights,
  DENSITY_LABELS,
  loadMontage1005,
  montageNames,
  montageStats,
  splineWeights,
  type DensityName,
  type Montage1005,
} from '../../../lib/dsp/montageSampling';
import { spatialSamplingCode } from './code/montages';

const DENSITIES: DensityName[] = ['19', '32', '64', 'all', 'e128', 'e256'];
const TARGETS = [
  { value: 'C3', label: 'Under C3' },
  { value: 'Pz', label: 'Under Pz' },
  { value: 'FC4', label: 'Under FC4' },
  { value: 'PO8', label: 'Under PO8' },
] as const;
type Target = (typeof TARGETS)[number]['value'];
const DEPTHS = [1.5, 2, 3, 4, 5];

const MAP_PTS = gridPoints();

/** The 46 × 46 evaluation lattice of the same projection (as in the code panel). */
function evalLattice(cz: Vec3, maxTheta: number): Vec3[] {
  const out: Vec3[] = [];
  const n = 46;
  for (let iy = 0; iy < n; iy++)
    for (let ix = 0; ix < n; ix++) {
      const sx = (ix / (n - 1)) * 2 - 1;
      const sy = 1 - (iy / (n - 1)) * 2;
      const rho = Math.hypot(sx, sy);
      if (rho > 1) continue;
      const th = rho * MAX_ANGLE;
      const s = rho > 0 ? Math.sin(th) / rho : 0;
      const p: Vec3 = [sx * s, sy * s, Math.cos(th)];
      const ang = (Math.acos(Math.max(-1, Math.min(1, p[0] * cz[0] + p[1] * cz[1] + p[2] * cz[2]))) * 180) / Math.PI;
      if (ang <= maxTheta + 1e-9) out.push(p);
    }
  return out;
}

const scale = (u: Vec3): Vec3 => [u[0] * HEAD_RADIUS, u[1] * HEAD_RADIUS, u[2] * HEAD_RADIUS];

export default function MTSpatialSampling() {
  const [m, setM] = useState<Montage1005 | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [density, setDensity] = useState<DensityName>('32');
  const [target, setTarget] = useState<Target>('C3');
  const [depth, setDepth] = useState(2);
  const [ori, setOri] = useState<'radial' | 'tangential'>('radial');
  useEffect(() => {
    loadMontage1005().then(setM, (e) => setErr(String(e)));
  }, []);

  const setup = useMemo(() => {
    if (!m) return null;
    const cz = m.u[m.names.indexOf('Cz')];
    const lattice = evalLattice(cz, m.evalMaxTheta);
    // weights from each montage to the lattice (for the error curve), computed once
    const latW = new Map<DensityName, (Float64Array | null)[]>();
    const idx = new Map<DensityName, number[]>();
    for (const d of DENSITIES) {
      const ix = montageNames(m, d).map((n) => m.names.indexOf(n));
      idx.set(d, ix);
      latW.set(d, splineWeights(ix.map((i) => m.u[i]), lattice));
    }
    return { lattice, latW, idx };
  }, [m]);

  const mapW = useMemo(() => {
    if (!m || !setup) return null;
    const ix = setup.idx.get(density)!;
    return splineWeights(ix.map((i) => m.u[i]), MAP_PTS);
  }, [m, setup, density]);

  const dip = useMemo(() => {
    if (!m) return null;
    const d = m.u[m.names.indexOf(target)];
    const r = HEAD_RADIUS - depth / 100;
    const pos: Vec3 = [d[0] * r, d[1] * r, d[2] * r];
    let o: Vec3 = d;
    if (ori === 'tangential') {
      const t: Vec3 = [-d[1] * d[0], 1 - d[1] * d[1], -d[1] * d[2]];
      const nt = Math.hypot(...t);
      o = [t[0] / nt, t[1] / nt, t[2] / nt];
    }
    const q: Vec3 = [o[0] * 10e-9, o[1] * 10e-9, o[2] * 10e-9];
    return { pos, q };
  }, [m, target, depth, ori]);

  const result = useMemo(() => {
    if (!m || !setup || !mapW || !dip) return null;
    const pot = (pts: Vec3[]) => Array.from(spherePotential(dip.pos, dip.q, pts.map(scale), FOUR_SHELL), (v) => v * 1e6);
    const elTrue = pot(m.u);
    const latTrue = pot(setup.lattice);
    const curve = DENSITIES.map((d) => {
      const est = applyWeights(setup.latW.get(d)!, setup.idx.get(d)!.map((i) => elTrue[i]));
      let num = 0;
      let den = 0;
      for (let k = 0; k < latTrue.length; k++) {
        num += (est[k] - latTrue[k]) ** 2;
        den += latTrue[k] ** 2;
      }
      return Math.sqrt(num / den);
    });
    // maps
    const valid = MAP_PTS.map((p) => p !== null);
    const truthMap = new Float64Array(GRID * GRID).fill(NaN);
    const pts = MAP_PTS.filter((p): p is Vec3 => p !== null);
    const tv = pot(pts);
    let j = 0;
    for (let i = 0; i < truthMap.length; i++) if (valid[i]) truthMap[i] = tv[j++];
    const estMap = applyWeights(mapW, setup.idx.get(density)!.map((i) => elTrue[i]));
    for (let i = 0; i < estMap.length; i++) if (!valid[i]) estMap[i] = NaN;
    const diffMap = new Float64Array(GRID * GRID);
    for (let i = 0; i < diffMap.length; i++) diffMap[i] = estMap[i] - truthMap[i];
    let vmax = 0;
    for (const v of tv) vmax = Math.max(vmax, Math.abs(v));
    return { curve, truthMap, estMap, diffMap, vmax };
  }, [m, setup, mapW, dip, density]);

  const stats = useMemo(() => (m ? montageStats(m, montageNames(m, density)) : null), [m, density]);
  const electrodes = useMemo(
    () => (m ? montageNames(m, density).map((n) => ({ u: m.u[m.names.indexOf(n)], name: n, highlight: n === target })) : []),
    [m, density, target],
  );

  if (err) return <p className="demo-readout">Could not load the electrode positions: {err}</p>;
  if (!m || !setup || !result || !stats) return <p className="demo-readout">Loading electrode positions…</p>;

  const k = DENSITIES.indexOf(density);
  const counts = DENSITIES.map((d) => setup.idx.get(d)!.length);
  return (
    <div>
      <WrapSeg label="Montage" options={DENSITIES.map((d) => ({ value: d, label: DENSITY_LABELS[d] }))} value={density} onChange={setDensity} />
      <WrapSeg label="Source" options={TARGETS.map((t) => ({ value: t.value, label: t.label }))} value={target} onChange={setTarget} />
      <WrapSeg
        label="Depth below the scalp"
        options={DEPTHS.map((d) => ({ value: String(d), label: `${d} cm` }))}
        value={String(depth)}
        onChange={(v) => setDepth(Number(v))}
      />
      <WrapSeg
        label="Orientation"
        options={[
          { value: 'radial', label: 'Radial' },
          { value: 'tangential', label: 'Tangential (pointing forward)' },
        ]}
        value={ori}
        onChange={setOri}
      />
      <div className="demo-row" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))' }}>
        <HeadMap values={result.truthMap} vmax={result.vmax} unit="µV" electrodes={[]} title="True potential" />
        <HeadMap values={result.estMap} vmax={result.vmax} unit="µV" electrodes={electrodes} title={`From ${counts[k]} electrodes`} />
        <HeadMap values={result.diffMap} vmax={result.vmax} unit="µV" electrodes={electrodes} title="Interpolated − true" />
      </div>
      <p className="demo-readout">
        <span>peak <b>{fmt(result.vmax, 2)} µV</b></span>
        <span>error inside the 10-20 ring <b>{fmt(100 * result.curve[k], 2)} %</b></span>
        <span>nearest-neighbour spacing <b>{fmt(stats.medianNeighbourMm, 2)} mm</b></span>
        <span>largest gap <b>{fmt(stats.largestGapMm, 2)} mm</b></span>
      </p>
      <p className="demo-sub">Error of the interpolated map for this source, by number of electrodes</p>
      <LogLogPlot
        x={counts}
        series={[{ y: result.curve.map((e) => 100 * e), color: 'var(--accent)' }]}
        xDomain={[16, 300]}
        yDomain={[0.3, 100]}
        xTicks={counts}
        xLabel="electrodes"
        yLabel="relative error (%)"
        height={240}
        dots={counts.map((c, i) => ({ x: c, y: Math.max(100 * result.curve[i], 0.31), color: i === k ? 'var(--c-pitfall)' : 'var(--accent)' }))}
      />
      <CodeBlock
        title="The same comparison with MNE-Python (forward model and interpolate_bads)"
        code={spatialSamplingCode({ montage: montageNames(m, density), label: DENSITY_LABELS[density], target, depthCm: depth, orientation: ori })}
      />
    </div>
  );
}
