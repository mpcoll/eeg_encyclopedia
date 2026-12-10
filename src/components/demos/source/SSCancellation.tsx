/**
 * Classic result: cancellation of scalp signals from many sources (Ahlfors et al., 2010).
 * I_C = 1 − ‖Σ w_j a_j‖ / Σ |w_j| ‖a_j‖, with a_j the leadfield columns (64 electrodes, average
 * reference) and w_j Gaussian amplitudes (scattered dipoles) or the area of each source (patches).
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { useSourceModel } from '../../source/useSourceModel';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { geodesicDistances, pickMontage, vertexAreas, vertexPlace, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { gaussian, rng } from '../../../lib/dsp/random';
import { cancellationCode } from './code/sourceSpace';

export const NS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5124];
export const RADII = Array.from({ length: 50 }, (_, i) => i + 1); // mm
const DENSITY = 0.5; // nA·m per mm²
type Mode = 'dipoles' | 'patch';

function colNorms(lf: Leadfield): Float64Array {
  const out = new Float64Array(lf.nSrc);
  for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < lf.nSrc; j++) out[j] += lf.G[c * lf.nSrc + j] ** 2;
  return out.map(Math.sqrt);
}

/** One random set of n distinct sources with Gaussian amplitudes. */
function draw(n: number, nSrc: number, rand: () => number, gauss: () => number, perm: Int32Array): { idx: Int32Array; q: Float64Array } {
  for (let i = 0; i < nSrc; i++) perm[i] = i;
  const idx = new Int32Array(n);
  const q = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const j = i + Math.floor(rand() * (nSrc - i));
    [perm[i], perm[j]] = [perm[j], perm[i]];
    idx[i] = perm[i];
    q[i] = gauss();
  }
  return { idx, q };
}

/** Cancellation index of a weighted set of leadfield columns, and the summed map. */
export function cancellationIndex(lf: Leadfield, norms: Float64Array, idx: ArrayLike<number>, w: ArrayLike<number>): { ic: number; map: Float64Array } {
  const map = new Float64Array(lf.nChan);
  let beta = 0;
  for (let k = 0; k < idx.length; k++) {
    const j = idx[k];
    beta += Math.abs(w[k]) * norms[j];
    for (let c = 0; c < lf.nChan; c++) map[c] += w[k] * lf.G[c * lf.nSrc + j];
  }
  const alpha = Math.hypot(...map);
  return { ic: beta > 0 ? Math.max(0, 1 - alpha / beta) : 0, map };
}

/** Mean I_C over `draws` random sets for each n in NS. */
export function dipoleCurve(lf: Leadfield, draws = 200, seed = 1): number[] {
  const norms = colNorms(lf);
  const rand = rng(seed);
  const gauss = gaussian(rand);
  const perm = new Int32Array(lf.nSrc);
  return NS.map((n) => {
    let s = 0;
    for (let d = 0; d < draws; d++) {
      const { idx, q } = draw(n, lf.nSrc, rand, gauss, perm);
      s += cancellationIndex(lf, norms, idx, q).ic;
    }
    return s / draws;
  });
}

/** Sources within a geodesic radius (metres) of the centre, nearest first, with their distances. */
function patchOrder(mesh: SourceMesh, centre: number, radius: number): { v: number[]; d: number[] } {
  const dist = geodesicDistances(mesh, centre, radius);
  const v: number[] = [];
  dist.forEach((d, i) => {
    if (d <= radius) v.push(i);
  });
  v.sort((a, b) => dist[a] - dist[b]);
  return { v, d: v.map((i) => dist[i]) };
}

/** I_C of uniform patches (area-weighted) around each centre, at each radius in RADII (mm). */
export function patchCurves(mesh: SourceMesh, lf: Leadfield, centres: ArrayLike<number>): Float64Array[] {
  const norms = colNorms(lf);
  const area = vertexAreas(mesh);
  const rMax = RADII[RADII.length - 1] / 1000;
  const out: Float64Array[] = [];
  const sum = new Float64Array(lf.nChan);
  for (let i = 0; i < centres.length; i++) {
    const { v, d } = patchOrder(mesh, centres[i], rMax);
    sum.fill(0);
    let beta = 0;
    let k = 0;
    const ic = new Float64Array(RADII.length);
    RADII.forEach((rmm, ri) => {
      const r = rmm / 1000;
      while (k < v.length && d[k] <= r) {
        const j = v[k];
        beta += area[j] * norms[j];
        for (let c = 0; c < lf.nChan; c++) sum[c] += area[j] * lf.G[c * lf.nSrc + j];
        k++;
      }
      ic[ri] = Math.max(0, 1 - Math.hypot(...sum) / beta);
    });
    out.push(ic);
  }
  return out;
}

export default function SSCancellation() {
  const { mesh, fixed } = useSourceModel({ fixed: true });
  const [mode, setMode] = useState<Mode>('dipoles');
  const [nIdx, setNIdx] = useState(2);
  const [radius, setRadius] = useState(10);
  const [centre, setCentre] = useState(1253);
  const [patchMean, setPatchMean] = useState<number[] | null>(null);
  const lf = useMemo(() => (fixed ? pickMontage(fixed, '64') : null), [fixed]);
  const norms = useMemo(() => (lf ? colNorms(lf) : null), [lf]);
  const area = useMemo(() => (mesh ? vertexAreas(mesh) : null), [mesh]);
  const dipMean = useMemo(() => (lf ? dipoleCurve(lf) : null), [lf]);

  // The patch curve takes a moment: compute it after the first paint of the patch mode.
  useEffect(() => {
    if (mode !== 'patch' || patchMean || !mesh || !lf) return;
    const t = setTimeout(() => {
      const curves = patchCurves(mesh, lf, mesh.ico3);
      setPatchMean(RADII.map((_, ri) => curves.reduce((s, c) => s + c[ri], 0) / curves.length));
    }, 30);
    return () => clearTimeout(t);
  }, [mode, patchMean, mesh, lf]);

  const n = NS[nIdx];
  const example = useMemo(() => {
    if (!mesh || !lf || !norms || !area) return null;
    if (mode === 'dipoles') {
      const rand = rng(1000 + n);
      const { idx, q } = draw(n, lf.nSrc, rand, gaussian(rand), new Int32Array(lf.nSrc));
      const w = Float64Array.from(q, (x) => 10 * x); // amplitudes with a SD of 10 nA·m
      const { ic, map } = cancellationIndex(lf, norms, idx, w);
      // Few sources: coloured points (orange positive, blue negative); many: colour on the cortex.
      const values = new Float32Array(mesh.nVertices);
      idx.forEach((j, k) => (values[j] = q[k]));
      const markers = n <= 200 ? Array.from(idx, (j, k) => ({ vertex: j, color: q[k] > 0 ? 'var(--fig-pos)' : 'var(--fig-neg)', size: 0.0015 + 0.0012 * Math.min(2.5, Math.abs(q[k])) })) : [];
      return { ic, map, values: n <= 200 ? null : values, markers, patch: null as number[] | null, info: '' };
    }
    const { v } = patchOrder(mesh, centre, radius / 1000);
    const w = v.map((j) => area[j] * 1e6 * DENSITY);
    const { ic, map } = cancellationIndex(lf, norms, v, w);
    const mm2 = v.reduce((s, j) => s + area[j], 0) * 1e6;
    return { ic, map, values: null, markers: [{ vertex: centre, color: 'var(--fig-ink)', size: 0.002 }], patch: v, info: `${v.length} sources, ${Math.round(mm2)} mm² around the ${vertexPlace(mesh, centre)}` };
  }, [mesh, lf, norms, area, mode, n, centre, radius]);

  const vmax = example ? Math.max(1e-9, ...Array.from(example.map, Math.abs)) : 1;
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="Active sources"
          options={[
            { value: 'dipoles', label: 'Scattered dipoles' },
            { value: 'patch', label: 'One patch' },
          ]}
          value={mode}
          onChange={setMode}
        />
        {mode === 'dipoles' ? (
          <Slider label="Number of simultaneous dipoles" value={nIdx} min={0} max={NS.length - 1} format={(i) => String(NS[i])} onChange={setNIdx} />
        ) : (
          <Slider label="Patch radius (along the cortex)" value={radius} min={1} max={50} format={(r) => `${r} mm`} onChange={setRadius} />
        )}
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <p className="demo-panel-title">{mode === 'dipoles' ? `One random set of ${n} (orange: positive, blue: negative)` : 'The patch (click to move it)'}</p>
          <BrainView
            mesh={mesh}
            values={example?.values ?? null}
            markers={example?.markers}
            colormap="diverging"
            limits={[-2.5, 2.5]}
            threshold={1e-6}
            views={['lateral-left', 'medial-left']}
            columns={1}
            highlights={example?.patch ? [{ vertices: example.patch, mode: 'fill', color: 'var(--fig-pos)' }] : undefined}
            onPick={mode === 'patch' ? setCentre : undefined}
            ariaLabel={mode === 'dipoles' ? 'Randomly placed active sources' : 'A patch of active cortex'}
          />
        </div>
        <div>
          <p className="demo-panel-title">Their summed scalp map</p>
          {mesh && lf && example ? <ScalpMap mesh={mesh} channels={lf.channels} values={example.map} vmax={vmax} unit="µV" /> : <p className="demo-note">Loading…</p>}
          {example && (
            <p className="demo-note">
              {mode === 'patch' ? `${example.info}. ` : ''}I<sub>C</sub> = {fmt(example.ic, 2)}: the scalp map is {Math.round(100 * (1 - example.ic))}% of what it would be if no map cancelled another.
            </p>
          )}
        </div>
      </div>
      {mode === 'dipoles' && dipMean && (
        <LinePlot
          x={NS}
          xLog
          series={[{ y: dipMean, label: 'Mean over 200 random sets' }]}
          dots={[{ x: n, y: dipMean[nIdx] }, { x: 5, y: 0.5, color: 'var(--c-pitfall)' }]}
          xLabel="Number of simultaneous dipoles (log scale)"
          yLabel="Cancellation index"
          yDomain={[0, 1]}
          height={220}
        />
      )}
      {mode === 'patch' &&
        (patchMean ? (
          <LinePlot
            x={RADII}
            series={[{ y: patchMean, label: 'Mean over 1284 patch centres' }]}
            dots={[
              { x: radius, y: patchMean[radius - 1] },
              { x: 10, y: 0.5, color: 'var(--c-pitfall)' },
              { x: 50, y: 0.8, color: 'var(--c-pitfall)' },
            ]}
            xLabel="Patch radius (mm)"
            yLabel="Cancellation index"
            yDomain={[0, 1]}
            height={220}
          />
        ) : (
          <p className="demo-note">Computing the mean over 1284 patch centres…</p>
        ))}
      <p className="demo-note">
        {mode === 'dipoles' && dipMean
          ? `Mean cancellation index: ${fmt(dipMean[2], 2)} for 5 dipoles, ${fmt(dipMean[5], 2)} for 50, ${fmt(dipMean[NS.length - 1], 2)} with every source active. Red: Ahlfors and colleagues’ value of about 0.5 for 5 dipoles.`
          : mode === 'patch' && patchMean
            ? `Mean cancellation index: ${fmt(patchMean[4], 2)} at 5 mm, ${fmt(patchMean[9], 2)} at 10 mm, ${fmt(patchMean[49], 2)} at 50 mm. Red: Ahlfors and colleagues’ EEG values (0.5 at 10 mm, about 0.8 at 50 mm).`
            : ''}
      </p>
      <CodeBlock code={cancellationCode({ mode, centre, radius })} />
    </div>
  );
}
