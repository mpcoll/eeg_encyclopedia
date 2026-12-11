/**
 * One topography, three colour maps, five kinds of vision: rainbow (jet) invents boundaries and
 * loses its order in greyscale and for colour-blind readers; a diverging map needs limits centred
 * on zero. Real data: the ERP CORE N170 effect (faces − cars, 110–150 ms, 37 participants).
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { Checkbox, LinePlot } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import VZTopoView from './VZTopoView';
import { VZ_MAPS, VZ_MAP_LABEL, VISION_LABEL, lightnessProfile, simulateLut, type Vision, type VzMap } from './vzColor';
import { makeLayout, topoGrid, windowMean, type Vec3 } from './vzTopo';
import { colormapCode } from './code/visualization';

type DataKind = 'n170' | 'ramp';

/** Grand-average N170 effect (faces − cars) per channel, mean over 110–150 ms (exported for tests). */
export function n170Effect(avg: ErpcoreAverages): Float64Array {
  const nS = avg.meta.subjects.length;
  const nC = avg.meta.channels.length;
  const ga = Array.from({ length: nC }, (_, c) =>
    Float64Array.from(avg.times, (_, t) => {
      let s = 0;
      for (let k = 0; k < nS; k++) s += avg.data[0][k][c][t] - avg.data[1][k][c][t];
      return s / nS;
    }),
  );
  return windowMean(ga, avg.times, 0.11, 0.15);
}

export default function VZColormaps() {
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [map, setMap] = useState<VzMap>('jet');
  const [vision, setVision] = useState<Vision>('normal');
  const [kind, setKind] = useState<DataKind>('n170');
  const [centred, setCentred] = useState(true);
  useEffect(() => {
    loadErpcoreAverages('n170').then(setAvg, (e: Error) => setError(e.message));
  }, []);

  const layout = useMemo(() => (avg ? makeLayout(avg.meta.u as Vec3[]) : null), [avg]);
  const values = useMemo(() => {
    if (!avg || !layout) return null;
    if (kind === 'n170') return n170Effect(avg);
    // A linear ramp from the back (−) to the front (+) of the head, in µV-like units.
    return Float64Array.from(layout.pos, (p) => 2 * p[1]);
  }, [avg, layout, kind]);
  const grid = useMemo(() => {
    if (!layout || !values) return null;
    if (kind === 'ramp') return Float64Array.from(layout.gy, (y, i) => (layout.mask.head[i] ? 2 * y : NaN));
    return topoGrid(layout, values, 'spline', 'head');
  }, [layout, values, kind]);
  const [vmin, vmax] = useMemo(() => {
    if (!values) return [-1, 1];
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of values) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    const a = Math.max(Math.abs(lo), Math.abs(hi));
    return centred ? [-a, a] : [lo, hi];
  }, [values, centred]);
  const lut = useMemo(() => simulateLut(VZ_MAPS[map], vision), [map, vision]);
  const profiles = useMemo(
    () => (['jet', 'viridis', 'rdbu'] as VzMap[]).map((m) => ({ m, y: lightnessProfile(simulateLut(VZ_MAPS[m], vision), 65) })),
    [vision],
  );
  const x = Array.from({ length: 65 }, (_, i) => i / 64);
  const zeroAt = (0 - vmin) / (vmax - vmin || 1);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  return (
    <div>
      <VZControls>
        <VZSeg label="Colour map" options={(['jet', 'viridis', 'rdbu'] as VzMap[]).map((m) => ({ value: m, label: VZ_MAP_LABEL[m] }))} value={map} onChange={setMap} />
        <VZSeg wide label="Seen with" options={(Object.keys(VISION_LABEL) as Vision[]).map((v) => ({ value: v, label: VISION_LABEL[v] }))} value={vision} onChange={setVision} />
        <VZSeg label="Data" options={[{ value: 'n170', label: 'N170 effect (real)' }, { value: 'ramp', label: 'Linear ramp' }]} value={kind} onChange={setKind} />
        <Checkbox label="Centre the colour limits on 0" checked={centred} onChange={setCentred} />
      </VZControls>
      <div className="demo-row" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '0.8rem', alignItems: 'start' }}>
        {layout && grid ? (
          <VZTopoView
            layout={layout}
            grid={grid}
            lut={lut}
            vmin={vmin}
            vmax={vmax}
            unit={kind === 'n170' ? 'µV' : 'a.u.'}
            title={kind === 'n170' ? 'Faces − cars, 110–150 ms' : 'Values rising linearly from back to front'}
          />
        ) : (
          <p className="demo-note">Loading the ERP CORE N170…</p>
        )}
        <LinePlot
          x={x}
          series={profiles.map((p) => ({ y: p.y, label: VZ_MAP_LABEL[p.m], color: p.m === map ? 'var(--accent)' : 'var(--fig-muted)', dashed: p.m !== map }))}
          xLabel="Position along the colour bar"
          yLabel="Lightness L*"
          yDomain={[0, 100]}
          xDomain={[0, 1]}
          vlines={map === 'rdbu' && !centred ? [{ x: zeroAt, label: '0 µV' }, { x: 0.5, label: 'white' }] : undefined}
          title={`Lightness along each map (${VISION_LABEL[vision].toLowerCase()})`}
          width={420}
          height={260}
        />
      </div>
      <div className="demo-readout">
        {values && (
          <span>
            Colour limits {vmin.toFixed(2)} to {vmax.toFixed(2)} {kind === 'n170' ? 'µV' : ''}
            {map === 'rdbu' && !centred ? ` · the white midpoint of the map is at ${((vmin + vmax) / 2).toFixed(2)}, not at 0` : ''}
          </span>
        )}
      </div>
      <p className="demo-note">
        Real data by default: the N170 effect of the ERP CORE (faces − cars), grand average of the authors’ averages for 37 participants, mean over 110–150 ms, 28
        electrodes, average reference, interpolated with spherical splines out to a head outline that encloses every electrode. Solid line: the selected map; dashed:
        the other two. Lightness is CIELAB L*; colour-vision deficiencies are simulated for complete dichromacy with the matrices of Machado et al. (2009).
      </p>
      {avg && <CodeBlock code={colormapCode({ subjects: avg.meta.subjects, map, centred })} title="MNE-Python: colour maps and limits" />}
    </div>
  );
}
