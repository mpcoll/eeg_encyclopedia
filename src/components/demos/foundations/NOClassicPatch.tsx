/**
 * Simulated version of Tao et al. (2005): a patch of gyral cortex (a spherical cap of radial dipoles, 1.1 cm
 * below the scalp) becomes synchronously active. The scalp potential above it grows almost in proportion to the
 * patch area, while the width of the scalp peak hardly changes.
 */
import { useEffect, useMemo, useState } from 'react';
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { patchCode, PATCH } from './code/neuralOrigins';

const AREAS = [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]; // cm²
const CURVE = Array.from({ length: 80 }, (_, i) => 0.5 * (i + 1)); // 0.5–40 cm²
const PROFILE_X = Array.from({ length: 81 }, (_, i) => -8 + i * 0.2); // cm along the scalp (coronal plane)

/** Radial dipoles on a spherical cap of the given area (cm²) at radius PATCH.rc, centred under the vertex; weight = area (m²). */
export function capDipoles(areaCm2: number) {
  const { rc, spacing } = PATCH;
  const beta = Math.acos(1 - (areaCm2 * 1e-4) / (2 * Math.PI * rc * rc));
  const nRing = Math.max(3, Math.ceil((rc * beta) / spacing));
  const out: { pos: Vec3; ori: Vec3; w: number }[] = [];
  for (let i = 0; i < nRing; i++) {
    const b0 = (i * beta) / nRing;
    const b1 = ((i + 1) * beta) / nRing;
    const bm = (b0 + b1) / 2;
    const ringArea = 2 * Math.PI * rc * rc * (Math.cos(b0) - Math.cos(b1));
    const nPhi = Math.max(3, Math.round((2 * Math.PI * rc * Math.sin(bm)) / spacing));
    for (let j = 0; j < nPhi; j++) {
      const ph = (2 * Math.PI * (j + 0.5)) / nPhi;
      const ori: Vec3 = [Math.sin(bm) * Math.cos(ph), Math.sin(bm) * Math.sin(ph), Math.cos(bm)];
      out.push({ pos: [rc * ori[0], rc * ori[1], rc * ori[2]], ori, w: ringArea / nPhi });
    }
  }
  return out;
}

/** Scalp potential (V) at the points for a cap with a density of 1 nA·m/mm² (= 1e-3 A·m per m²). */
function capPotential(areaCm2: number, pts: Vec3[]): Float64Array {
  const out = new Float64Array(pts.length);
  for (const d of capDipoles(areaCm2)) {
    const m = 1e-3 * d.w;
    const v = spherePotential(d.pos, [d.ori[0] * m, d.ori[1] * m, d.ori[2] * m], pts, FOUR_SHELL);
    for (let i = 0; i < pts.length; i++) out[i] += v[i];
  }
  return out;
}

/** Full width at half maximum (cm) of a profile peaking at its centre. */
function halfWidth(x: number[], y: ArrayLike<number>) {
  const c = (x.length - 1) / 2;
  const half = y[c] / 2;
  let i = c;
  while (i < x.length - 1 && y[i + 1] > half) i++;
  if (i >= x.length - 1) return NaN;
  const xr = x[i] + ((y[i] - half) / (y[i] - y[i + 1])) * (x[i + 1] - x[i]);
  return 2 * xr;
}

const VERTEX: Vec3 = [0, 0, HEAD_RADIUS];

export default function NOClassicPatch() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [aIdx, setAIdx] = useState(7);
  const [density, setDensity] = useState(0.5);
  const area = AREAS[aIdx];

  const curves = useMemo(() => {
    if (!ready) return null;
    const scalp = CURVE.map((a) => capPotential(a, [VERTEX])[0]);
    const pts = PROFILE_X.map((x) => {
      const th = x / 100 / HEAD_RADIUS;
      return [HEAD_RADIUS * Math.sin(th), 0, HEAD_RADIUS * Math.cos(th)] as Vec3;
    });
    const profMax = capPotential(40, pts);
    return { scalp, pts, profMax };
  }, [ready]);

  const now = useMemo(() => {
    if (!curves) return null;
    const prof = capPotential(area, curves.pts);
    return { prof, scalp: capPotential(area, [VERTEX])[0], width: halfWidth(PROFILE_X, prof) };
  }, [curves, area]);

  const code = <CodeBlock code={patchCode(area, density)} title="MNE-Python equivalent of the current settings" />;
  const controls = (
    <div className="demo-controls">
      <Slider label="Area of synchronous cortex" value={aIdx} min={0} max={AREAS.length - 1} step={1} format={(i) => `${AREAS[i]}`} unit="cm²" onChange={setAIdx} />
      <Slider label="Dipole moment density" value={density} min={0.1} max={2} step={0.05} format={(v) => v.toFixed(2)} unit="nA·m/mm²" onChange={setDensity} />
    </div>
  );
  if (!curves || !now)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const uv = density * 1e6; // V at 1 nA·m/mm² → µV at the chosen density
  const scalpUv = now.scalp * uv;
  const curveMax = Math.max(...curves.scalp) * uv * 1.08;
  const profLim = Math.max(...Array.from(curves.profMax, Math.abs)) * uv * 1.1;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Growth with the area of the patch</div>
          <LinePlot
            x={CURVE}
            xDomain={[0, 40]}
            width={400}
            height={250}
            xLabel="Area of synchronous cortex (cm²)"
            yLabel="Scalp potential (µV)"
            yDomain={[0, curveMax]}
            vlines={[
              { x: 6, label: '6', color: 'var(--text-muted)' },
              { x: 10, label: '10', color: 'var(--text-muted)' },
            ]}
            series={[{ y: curves.scalp.map((v) => v * uv), color: 'var(--accent)' }]}
            dots={[{ x: area, y: scalpUv, color: 'var(--accent)' }]}
          />
          <p className="demo-note">Scalp potential above the centre of the patch. Dashed lines: 6 and 10 cm², the limits reported by Tao et al.</p>
        </div>
        <div>
          <div className="demo-panel-title">Scalp potential across the head</div>
          <LinePlot
            x={PROFILE_X}
            width={400}
            height={250}
            xLabel="Distance along the scalp from the centre (cm)"
            yLabel="µV"
            yDomain={[-profLim * 0.25, profLim]}
            series={[{ y: Array.from(now.prof, (v) => v * uv), color: 'var(--accent)' }]}
          />
          <p className="demo-note">Fixed scale: the largest patch (40 cm²) fills the plot.</p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          total dipole moment <b>{fmt(area * 100 * density, 3)}</b> nA·m
        </span>
        <span>
          scalp potential above the patch <b>{fmt(scalpUv, 3)}</b> µV
        </span>
        <span>
          width of the scalp peak (FWHM) <b>{fmt(now.width, 2)}</b> cm
        </span>
        <span>
          patch diameter <b>{fmt(2 * Math.sqrt(area / Math.PI), 2)}</b> cm
        </span>
      </div>
      <p className="demo-note">
        Simulated, not the original recordings. The patch is a disk of radially oriented dipoles (the crown of a gyrus) 1.1 cm below the scalp, in MNE’s
        four-shell sphere; values are relative to a distant reference. Real patches are folded, so part of their activity cancels and the scalp sees
        even less. The absolute values scale with the assumed density; the shape of the curve does not.
      </p>
      {code}
    </div>
  );
}
