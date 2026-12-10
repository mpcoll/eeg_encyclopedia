/**
 * Real ERP CORE N170 data (28 channels, 37 participants) under six references. Left: faces minus cars
 * at PO8 and Cz. Right: the faces-minus-cars map at a chosen latency, on a colour scale shared by the
 * five voltage references so that the zero line can be seen to move while the shape stays the same.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, meanInWindow, type ErpcoreAverages } from '../../../lib/data/erpcore';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { explorerCode, REAL_REF_LABEL, type RealRef } from './code/referencing';
import { REAL_REFS, realRefMatrix, refUnit, rerefChannel, rerefSample } from './rfReal';

const GRID = gridPoints();
const WIN: [number, number] = [110, 150];
export const RF_EXPLORER_DEFAULT_MS = 130;

/** Spline weights for the map, blank more than 10° below the lowest electrode (as in the ERP atlas). */
function maskedSpline(u: Vec3[]) {
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2] / Math.hypot(e[0], e[1], e[2]))));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (10 * Math.PI) / 180));
  return splineMatrix(u, GRID.map((g) => (g && g[2] >= lim ? g : null)));
}

function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) (ma += a[i] / n), (mb += b[i] / n);
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/** Grand-average faces − cars, all channels × times, published reference. */
function grandDiff(avg: ErpcoreAverages): Float64Array[] {
  const nS = avg.meta.subjects.length;
  return avg.meta.channels.map((_, c) => {
    const out = new Float64Array(avg.meta.n_times);
    for (let s = 0; s < nS; s++) {
      const a = avg.data[0][s][c];
      const b = avg.data[1][s][c];
      for (let t = 0; t < out.length; t++) out[t] += (a[t] - b[t]) / nS;
    }
    return out;
  });
}

export default function RFExplorer() {
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState('');
  const [ref, setRef] = useState<RealRef>('published');
  const [mapMs, setMapMs] = useState(RF_EXPLORER_DEFAULT_MS);
  useEffect(() => {
    loadErpcoreAverages('n170').then(setAvg, (e) => setError(String(e?.message ?? e)));
  }, []);

  const base = useMemo(() => {
    if (!avg) return null;
    const m = avg.meta;
    return {
      diff: grandDiff(avg),
      W: maskedSpline(m.u as Vec3[]),
      tMs: Array.from(avg.times, (t) => t * 1000),
      iPO8: m.channels.indexOf('PO8'),
      iCz: m.channels.indexOf('Cz'),
    };
  }, [avg]);

  const view = useMemo(() => {
    if (!avg || !base) return null;
    const M = realRefMatrix(avg, ref);
    const po8 = rerefChannel(M, base.diff, base.iPO8);
    const cz = rerefChannel(M, base.diff, base.iCz);
    let k = 0;
    base.tMs.forEach((t, i) => {
      if (Math.abs(t - mapMs) < Math.abs(base.tMs[k] - mapMs)) k = i;
    });
    const chan = rerefSample(M, base.diff, k);
    const published = rerefSample(realRefMatrix(avg, 'published'), base.diff, k);
    // colour scale shared by the five voltage references at this latency; its own for the CSD
    let vmax = 0;
    for (const r of REAL_REFS.filter((x) => (ref === 'csd' ? x === 'csd' : x !== 'csd'))) {
      const v = rerefSample(realRefMatrix(avg, r), base.diff, k);
      for (const x of v) vmax = Math.max(vmax, Math.abs(x));
    }
    // per-participant effect at PO8 (faces − cars, 110–150 ms)
    const nS = avg.meta.subjects.length;
    const scores: number[] = [];
    for (let s = 0; s < nS; s++) {
      const a = rerefChannel(M, avg.data[0][s], base.iPO8);
      const b = rerefChannel(M, avg.data[1][s], base.iPO8);
      scores.push(meanInWindow(a.map((v, i) => v - b[i]), avg.times, WIN));
    }
    const mean = scores.reduce((x, y) => x + y, 0) / nS;
    const sd = Math.sqrt(scores.reduce((x, y) => x + (y - mean) ** 2, 0) / (nS - 1));
    const lo = Math.min(...po8, ...cz);
    const hi = Math.max(...po8, ...cz);
    return {
      po8: Array.from(po8),
      cz: Array.from(cz),
      yDomain: [lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)] as [number, number],
      mPO8: meanInWindow(po8, avg.times, WIN),
      mCz: meanInWindow(cz, avg.times, WIN),
      at: base.tMs[k],
      map: interpolate(base.W, chan),
      chan,
      r: pearson(chan, published),
      vmax: vmax * 1.02,
      dz: mean / sd,
      n: nS,
    };
  }, [avg, base, ref, mapMs]);

  const controls = (
    <>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Reference</div>
          <div className="demo-seg" role="group" aria-label="Reference" style={{ fontSize: '0.8rem' }}>
            {REAL_REFS.map((r) => (
              <button key={r} type="button" aria-pressed={r === ref} onClick={() => setRef(r)} style={{ padding: '0.3rem 0.5rem' }}>
                {REAL_REF_LABEL[r]}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Latency of the map" value={mapMs} min={-100} max={500} step={10} unit="ms" onChange={setMapMs} />
      </div>
    </>
  );
  const code = (
    <CodeBlock
      code={explorerCode(ref, mapMs)}
      note="Downloads five participants’ epochs from OSF (about 40 MB); the demo averages all 37 included participants, so its numbers differ."
    />
  );
  if (!avg || !base || !view)
    return (
      <div>
        {controls}
        <p className="demo-readout">{error ? `Could not load the data: ${error}` : 'Loading ERP CORE data…'}</p>
        {code}
      </div>
    );
  const unit = refUnit(ref);
  const m = avg.meta;
  const electrodes = m.channels_mne.map((name, i) => ({
    u: m.u[i] as Vec3,
    name,
    highlight: name === 'PO8' || name === 'Cz' || (ref === 'oz' && name === 'Oz') || (ref === 'fp' && (name === 'Fp1' || name === 'Fp2')),
  }));
  const dig = ref === 'csd' ? 3 : 2;
  const v = (x: number) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(dig);
  const minC = Math.min(...view.chan);
  const maxC = Math.max(...view.chan);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Faces minus cars, grand average ({view.n} participants)</div>
          <LinePlot
            x={base.tMs}
            width={400}
            height={260}
            xDomain={[-100, 500]}
            xLabel="Time from the stimulus (ms)"
            yLabel={`${unit}, positive up`}
            yDomain={view.yDomain}
            spans={[{ x0: WIN[0], x1: WIN[1], label: 'N170', color: 'var(--c-decide)' }]}
            vlines={[{ x: view.at, color: 'var(--text-muted)' }]}
            series={[
              { y: view.po8, color: 'var(--accent)', label: 'PO8' },
              { y: view.cz, color: 'var(--c-pitfall)', label: 'Cz' },
            ]}
          />
          <p className="demo-note">Blue: PO8 (where the N170 is measured). Red: Cz (where the vertex positive potential, VPP, appears). Shaded: 110–150 ms.</p>
        </div>
        <div>
          <div className="demo-panel-title">
            Faces minus cars at {fmt(view.at, 3)} ms, {ref === 'published' ? 'as published' : ref === 'csd' ? 'CSD' : `referenced to ${REAL_REF_LABEL[ref].replace('Average', 'the average')}`}
          </div>
          <HeadMap values={view.map} vmax={view.vmax} unit={unit} electrodes={electrodes} />
          <p className="demo-note">
            {ref === 'csd'
              ? 'The CSD is in different units and has its own colour scale.'
              : 'Colour scale shared by the five voltage references at this latency: only the position of zero (white) moves.'}
          </p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          faces − cars, 110–150 ms: PO8 <b>{v(view.mPO8)}</b>, Cz <b>{v(view.mCz)}</b> {unit}
        </span>
        <span>
          PO8 − Cz <b>{v(view.mPO8 - view.mCz)}</b> {unit}
        </span>
        <span>
          effect at PO8 across participants: d<sub>z</sub> <b>{view.dz.toFixed(2)}</b>
        </span>
        <span>
          map vs as published: r = <b>{view.r.toFixed(3)}</b>; range {v(minC)} to {v(maxC)} {unit}
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE N170 task, the authors’ per-participant averages (ICA-corrected, flagged trials removed), published against the average of 33 sites. The files
        hold 28 scalp channels, so every reference here is built from those 28 (the average of 28 is close to, but not the same as, the authors’ average of 33). CSD:
        spherical splines (m = 4, λ = 10⁻⁵) on a 9.5 cm sphere.
      </p>
      {code}
    </div>
  );
}
