/**
 * Butterfly plot, global field power and a topographic map of ERP CORE grand averages, with the
 * choices that change what a topomap seems to show: extent, interpolation, electrodes, reference,
 * time window, colour limits and contours.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { colormaps } from '../../../lib/dsp/colormaps';
import { Checkbox, LinePlot, Slider, niceTicks } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import VZTopoView from './VZTopoView';
import { gfp, makeLayout, rereference, topoGrid, windowMean, type Extent, type Interp, type Vec3 } from './vzTopo';
import { topoCode } from './code/visualization';

type Para = 'n170' | 'p3' | 'n400' | 'mmn';
type Wave = 'diff' | 'c1' | 'c2';
type Ref = 'provided' | 'average' | 'Cz';
type Montage = 'all' | '1020';
type Limits = 'map' | 'epoch';
type Show = Interp | 'dots';

export const PARA: Record<Para, { label: string; t: number; c1: string; c2: string; chan: string }> = {
  n170: { label: 'N170', t: 0.13, c1: 'Faces', c2: 'Cars', chan: 'PO8' },
  p3: { label: 'P3', t: 0.45, c1: 'Rare', c2: 'Frequent', chan: 'Pz' },
  n400: { label: 'N400', t: 0.4, c1: 'Unrelated', c2: 'Related', chan: 'CPz' },
  mmn: { label: 'MMN', t: 0.175, c1: 'Deviants', c2: 'Standards', chan: 'FCz' },
};
/** The 10-20 positions among the 28 ERP CORE electrodes (17; T7 and T8 were not recorded). */
export const SUBSET_1020 = ['FP1', 'FP2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'C3', 'Cz', 'C4', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2'];

/** Grand average (participants) of one wave, channels × times. */
export function grandWave(avg: ErpcoreAverages, wave: Wave): Float64Array[] {
  const nS = avg.meta.subjects.length;
  return avg.meta.channels.map((_, c) =>
    Float64Array.from(avg.times, (_, t) => {
      let s = 0;
      for (let k = 0; k < nS; k++) {
        const a = avg.data[0][k][c][t];
        const b = avg.data[1][k][c][t];
        s += wave === 'diff' ? a - b : wave === 'c1' ? a : b;
      }
      return s / nS;
    }),
  );
}

export default function VZTopoExplorer() {
  const [para, setPara] = useState<Para>('n170');
  const [cache, setCache] = useState<Partial<Record<Para, ErpcoreAverages>>>({});
  const [error, setError] = useState<string | null>(null);
  const [wave, setWave] = useState<Wave>('diff');
  const [time, setTime] = useState(PARA.n170.t);
  const [win, setWin] = useState(40);
  const [extent, setExtent] = useState<Extent>('head');
  const [show, setShow] = useState<Show>('spline');
  const [montage, setMontage] = useState<Montage>('all');
  const [ref, setRef] = useState<Ref>('provided');
  const [limits, setLimits] = useState<Limits>('map');
  const [contours, setContours] = useState(true);
  const dTime = useDeferredValue(time);
  const dWin = useDeferredValue(win);

  useEffect(() => {
    if (cache[para]) return;
    loadErpcoreAverages(para as ErpcoreParadigm).then(
      (a) => setCache((c) => ({ ...c, [para]: a })),
      (e: Error) => setError(e.message),
    );
  }, [para, cache]);
  const avg = cache[para] ?? null;

  const chosen = useMemo(() => {
    if (!avg) return null;
    const names = avg.meta.channels;
    const idx = montage === 'all' ? names.map((_, i) => i) : SUBSET_1020.map((n) => names.indexOf(n)).filter((i) => i >= 0);
    return { idx, names: idx.map((i) => names[i]), u: idx.map((i) => avg.meta.u[i] as Vec3) };
  }, [avg, montage]);
  const layout = useMemo(() => (chosen ? makeLayout(chosen.u) : null), [chosen]);

  const data = useMemo(() => {
    if (!avg || !chosen) return null;
    const full = grandWave(avg, wave);
    const sub = chosen.idx.map((i) => full[i]);
    if (ref === 'provided') return sub;
    if (ref === 'average') return rereference(sub, sub.map((_, i) => i));
    const cz = chosen.names.indexOf('Cz');
    return rereference(sub, [cz]);
  }, [avg, chosen, wave, ref]);

  const g = useMemo(() => (data ? gfp(data) : null), [data]);
  const values = useMemo(() => (data && avg ? windowMean(data, avg.times, dTime - dWin / 2000, dTime + dWin / 2000) : null), [data, avg, dTime, dWin]);
  const grid = useMemo(() => {
    if (!layout || !values) return null;
    if (show === 'dots') return new Float64Array(layout.n * layout.n).fill(NaN);
    return topoGrid(layout, values, show, extent);
  }, [layout, values, show, extent]);
  const vmax = useMemo(() => {
    if (!values || !data) return 1;
    if (limits === 'map') return Math.max(...Array.from(values, Math.abs)) || 1;
    let m = 0;
    for (const r of data) for (const v of r) m = Math.max(m, Math.abs(v));
    return m || 1;
  }, [values, data, limits]);
  const levels = useMemo(() => (contours && show !== 'dots' ? niceTicks(-vmax, vmax, 6).filter((v) => Math.abs(v) < vmax * 0.999) : undefined), [contours, show, vmax]);

  const times = avg ? Array.from(avg.times) : [];
  const tIdx = avg ? avg.times.reduce((b, t, i) => (Math.abs(t - dTime) < Math.abs(avg.times[b] - dTime) ? i : b), 0) : 0;
  const yAll = data ? data.flatMap((r) => Array.from(r)) : [0];
  const yDom: [number, number] = [Math.min(...yAll), Math.max(...yAll)];
  const hl = chosen ? chosen.names.indexOf(PARA[para].chan) : -1;
  const p = PARA[para];
  const waveLabel = wave === 'diff' ? `${p.c1} − ${p.c2}` : wave === 'c1' ? p.c1 : p.c2;

  const changePara = (v: Para) => {
    setPara(v);
    setTime(PARA[v].t);
  };

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  return (
    <div>
      <VZControls>
        <VZSeg label="Paradigm" options={(Object.keys(PARA) as Para[]).map((k) => ({ value: k, label: PARA[k].label }))} value={para} onChange={changePara} />
        <VZSeg label="Wave" options={[{ value: 'diff', label: `${p.c1} − ${p.c2}` }, { value: 'c1', label: p.c1 }, { value: 'c2', label: p.c2 }]} value={wave} onChange={setWave} />
        <Slider label="Time" value={Math.round(time * 1000)} min={-100} max={700} step={4} unit="ms" onChange={(v) => setTime(v / 1000)} />
        <Slider label="Averaging window" value={win} min={0} max={200} step={4} unit="ms" onChange={setWin} />
      </VZControls>
      <VZControls>
        <VZSeg label="Map extent" options={[{ value: 'local', label: 'Between the electrodes' }, { value: 'head', label: 'To the head outline' }, { value: 'box', label: 'Whole box' }]} value={extent} onChange={setExtent} />
        <VZSeg label="Between electrodes" options={[{ value: 'spline', label: 'Spherical spline' }, { value: 'nearest', label: 'Nearest electrode' }, { value: 'dots', label: 'Electrodes only' }]} value={show} onChange={setShow} />
        <VZSeg label="Electrodes" options={[{ value: 'all', label: 'All 28' }, { value: '1020', label: '17 of the 10-20 system' }]} value={montage} onChange={setMontage} />
        <VZSeg label="Reference" options={[{ value: 'provided', label: para === 'n170' ? 'As provided (average)' : 'As provided (P9/P10)' }, { value: 'average', label: 'Average' }, { value: 'Cz', label: 'Cz' }]} value={ref} onChange={setRef} />
        <VZSeg label="Colour limits" options={[{ value: 'map', label: '± max of this map' }, { value: 'epoch', label: '± max of the whole epoch' }]} value={limits} onChange={setLimits} />
        <Checkbox label="Contour lines" checked={contours} onChange={setContours} />
      </VZControls>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '0.8rem', alignItems: 'start' }}>
        <div>
          {data && avg ? (
            <>
              <LinePlot
                x={times}
                series={data.map((r, c) => ({ y: Array.from(r), color: c === hl ? 'var(--fig-pos)' : 'var(--fig-muted)' }))}
                yDomain={yDom}
                xLabel="Time (s)"
                yLabel="µV"
                spans={[{ x0: dTime - dWin / 2000, x1: dTime + dWin / 2000 }]}
                vlines={[{ x: 0 }]}
                title={`Butterfly plot: ${waveLabel} (orange: ${p.chan})`}
                width={460}
                height={220}
              />
              <LinePlot
                x={times}
                series={[{ y: Array.from(g ?? []), color: 'var(--accent)' }]}
                xLabel="Time (s)"
                yLabel="GFP (µV)"
                spans={[{ x0: dTime - dWin / 2000, x1: dTime + dWin / 2000 }]}
                vlines={[{ x: 0 }]}
                dots={g ? [{ x: avg.times[tIdx], y: g[tIdx], color: 'var(--accent)' }] : undefined}
                title="Global field power (spatial SD across electrodes)"
                width={460}
                height={170}
              />
            </>
          ) : (
            <p className="demo-note">Loading the ERP CORE {p.label} averages…</p>
          )}
        </div>
        {layout && grid && values && chosen && (
          <VZTopoView
            layout={layout}
            grid={grid}
            lut={colormaps.rdbu}
            vmin={-vmax}
            vmax={vmax}
            dotValues={show === 'dots' ? values : undefined}
            names={chosen.names}
            highlight={[p.chan]}
            contours={levels}
            title={`${waveLabel}, ${Math.round((dTime - dWin / 2000) * 1000)} to ${Math.round((dTime + dWin / 2000) * 1000)} ms`}
          />
        )}
      </div>
      <div className="demo-readout">
        {values && g && avg && (
          <span>
            GFP at {Math.round(avg.times[tIdx] * 1000)} ms: {g[tIdx].toFixed(2)} µV · electrode values from {Math.min(...values).toFixed(2)} to {Math.max(...values).toFixed(2)} µV · colour
            limits ±{vmax.toFixed(2)} µV
            {extent === 'box' && show !== 'dots' ? ' · the corners of the box are far from any electrode: their colours are extrapolated' : ''}
          </span>
        )}
      </div>
      <p className="demo-note">
        Real data: grand averages of the ERP CORE authors’ per-participant averages (N170: 37 participants, P3: 34, N400: 39, MMN: 39), 28 electrodes at template
        positions. The N170 files are average-referenced, the others referenced to the mean of P9 and P10 (not among the 28). Maps are interpolated with spherical
        splines (Perrin et al., 1989); ‘Between the electrodes’ masks the map half a median electrode spacing outside the outermost electrodes, as MNE’s
        extrapolate=‘local’ does. Dashed contours are negative, the thick one is 0 µV.
      </p>
      {avg && <CodeBlock code={topoCode({ paradigm: p.label, subjects: avg.meta.subjects, wave, c1: p.c1, c2: p.c2, t0: dTime - dWin / 2000, t1: dTime + dWin / 2000, extent, show, montage, ref, limits, vmax, contours })} title="MNE-Python: the same map" />}
    </div>
  );
}
