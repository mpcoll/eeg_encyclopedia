/**
 * preprocessing/referencing: why the surface Laplacian (CSD) sharpens maps. Two radial sources in the
 * toy head's four-shell sphere, electrodes evenly spaced on the scalp arc; the potential (under a chosen
 * reference) and minus its second difference between neighbouring electrodes (along the arc only),
 * with the continuous curves behind them. Computation in src/lib/dsp/csdToy.ts.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { SCALP_RADIUS, electrodeDeg } from '../../../lib/dsp/toyInverse';
import { dipBetween, electrodePotentials, electrodeSpacingCm, fwhm, laplacian, potentialAt, referenceOffset, type RadialSource, type RefKind } from '../../../lib/dsp/csdToy';
import { ToyHead } from '../source/ipShared';
import { laplacianToyCode } from './code/referencing';

const AMP = 10;
const DENSE_DEG = Array.from({ length: 641 }, (_, i) => -80 + 0.25 * i);
const cmOf = (deg: number) => ((deg * Math.PI) / 180) * SCALP_RADIUS * 100;
const degOf = (cm: number) => ((cm / 100 / SCALP_RADIUS) * 180) / Math.PI;
const DENSE_CM = DENSE_DEG.map(cmOf);
const DENSE_H = cmOf(0.25);
const COL_SRC = 'var(--c-decide)';
type Show = 'potential' | 'csd';
type NElec = '9' | '17' | '33';

function describeDip(d: number): string {
  if (!Number.isFinite(d) || d < 0.01) return 'one peak';
  if (d > 1.005) return 'two peaks, with a sign change between them';
  return `two peaks, dipping ${Math.round(100 * d)}% between them`;
}

export default function RFLaplacian() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [nKey, setNKey] = useState<NElec>('17');
  const [ref, setRef] = useState<RefKind>('average');
  const [show, setShow] = useState<Show>('csd');
  const [sepCm, setSep] = useState(5);
  const [depthCm, setDepth] = useState(2.5);
  const nElec = Number(nKey);

  const res = useMemo(() => {
    if (!ready) return null;
    const src: RadialSource[] = [
      { deg: degOf(-sepCm / 2), depth: depthCm / 100, amp: AMP },
      { deg: degOf(sepCm / 2), depth: depthCm / 100, amp: AMP },
    ];
    const h = electrodeSpacingCm(nElec);
    const xe = electrodeDeg(nElec).map(cmOf);
    const vInf = electrodePotentials(nElec, src);
    const off = referenceOffset(vInf, ref);
    const v = Float64Array.from(vInf, (x) => x - off);
    const csd = laplacian(v, h);
    const vDense = Float64Array.from(potentialAt(DENSE_DEG, src), (x) => x - off);
    const csdDense = laplacian(vDense, DENSE_H);
    const one = potentialAt(DENSE_DEG, [{ deg: 0, depth: depthCm / 100, amp: AMP }]);
    const oneCsd = Array.from(laplacian(one, DENSE_H), (x) => (Number.isFinite(x) ? x : 0));
    return {
      h,
      xe,
      v,
      csd,
      vDense,
      csdDense,
      dipV: dipBetween(xe, v, 0),
      dipC: dipBetween(xe, csd, 0),
      peakV: Math.max(...v),
      peakC: Math.max(...Array.from(csd).filter(Number.isFinite)),
      widthV: fwhm(DENSE_CM, one),
      widthC: fwhm(DENSE_CM, oneCsd),
    };
  }, [ready, nElec, ref, sepCm, depthCm]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<NElec>
          label="Electrodes on the arc"
          value={nKey}
          onChange={setNKey}
          options={(['9', '17', '33'] as NElec[]).map((n) => ({ value: n, label: n }))}
        />
        <Segmented<RefKind>
          label="Reference"
          value={ref}
          onChange={setRef}
          options={[
            { value: 'infinity', label: 'Infinity' },
            { value: 'average', label: 'Average' },
            { value: 'left', label: 'Left edge' },
          ]}
        />
        <Segmented<Show>
          label="Colour the electrodes by"
          value={show}
          onChange={setShow}
          options={[
            { value: 'potential', label: 'Potential' },
            { value: 'csd', label: 'CSD' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Distance between the sources" value={sepCm} min={2} max={12} step={0.5} unit="cm" format={(v) => v.toFixed(1)} onChange={setSep} />
        <Slider label="Depth below the scalp" value={depthCm} min={1.2} max={5} step={0.1} unit="cm" format={(v) => v.toFixed(1)} onChange={setDepth} />
      </div>
    </>
  );
  const code = <CodeBlock title="The toy CSD with MNE’s spherical head" code={laplacianToyCode({ nElec, sepCm, depthCm, ref })} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const elecValues = show === 'potential' ? Array.from(res.v) : Array.from(res.csd, (x) => (Number.isFinite(x) ? x : 0));
  const vlines = [
    { x: -sepCm / 2, color: COL_SRC },
    { x: sepCm / 2, color: COL_SRC },
  ];
  const dotsOf = (y: ArrayLike<number>) =>
    Array.from(y)
      .map((v, i) => ({ x: res.xe[i], y: v, color: 'var(--fig-ink)' }))
      .filter((d) => Number.isFinite(d.y));
  const range = (a: ArrayLike<number>, b: ArrayLike<number>): [number, number] => {
    const all = [...Array.from(a), ...Array.from(b)].filter(Number.isFinite);
    const lo = Math.min(0, ...all);
    const hi = Math.max(0, ...all);
    const pad = 0.08 * (hi - lo || 1);
    return [lo - pad, hi + pad];
  };
  // The continuous CSD is shown only where the electrodes have a value.
  const xMin = res.xe[1];
  const xMax = res.xe[res.xe.length - 2];
  const csdDense = Array.from(res.csdDense, (c, i) => (DENSE_CM[i] >= xMin - 1e-9 && DENSE_CM[i] <= xMax + 1e-9 ? c : NaN));
  const csdElec = Array.from(res.csd);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <ToyHead
            nElec={nElec}
            elecValues={elecValues}
            title={show === 'potential' ? 'Electrodes coloured by the potential' : 'Electrodes coloured by the CSD'}
            ariaLabel={`Cross-section of the toy head with two radial sources ${sepCm.toFixed(1)} cm apart, ${depthCm.toFixed(1)} cm below the scalp, and ${nElec} electrodes coloured by the ${show === 'potential' ? 'potential' : 'CSD'}.`}
          >
            {(sx, sz) => (
              <>
                {[-1, 1].map((s) => {
                  const th = (degOf((s * sepCm) / 2) * Math.PI) / 180;
                  const r = SCALP_RADIUS - depthCm / 100;
                  const x = r * Math.sin(th);
                  const z = r * Math.cos(th);
                  const r2 = r + 0.012;
                  return (
                    <g key={s}>
                      <line x1={sx(x)} y1={sz(z)} x2={sx(r2 * Math.sin(th))} y2={sz(r2 * Math.cos(th))} stroke={COL_SRC} strokeWidth={2.2} />
                      <circle cx={sx(x)} cy={sz(z)} r={4} fill={COL_SRC} />
                    </g>
                  );
                })}
              </>
            )}
          </ToyHead>
          <p className="demo-note" style={{ marginTop: 0 }}>
            Two radial sources of {AMP} nA·m (arrows); electrodes {res.h.toFixed(2)} cm apart, orange positive, blue negative, stronger colour for a larger value. The edge electrodes have no CSD.
          </p>
        </div>
        <div>
          <LinePlot
            x={DENSE_CM}
            series={[{ y: Array.from(res.vDense), color: 'var(--text-muted)', label: 'continuous' }]}
            dots={dotsOf(res.v)}
            vlines={vlines}
            yDomain={range(res.vDense, res.v)}
            xLabel="Position along the scalp (cm from the vertex)"
            yLabel="µV"
            width={400}
            height={200}
            title="Potential"
          />
          <LinePlot
            x={DENSE_CM}
            series={[
              { y: csdDense, color: 'var(--text-muted)', dashed: true, label: 'continuous' },
              { y: DENSE_CM.map((x) => interpolate(res.xe, csdElec, x)), color: 'var(--fig-ink)', label: 'from the electrodes' },
            ]}
            dots={dotsOf(res.csd)}
            vlines={vlines}
            yDomain={range(csdDense, res.csd)}
            xLabel="Position along the scalp (cm from the vertex)"
            yLabel="µV/cm²"
            width={400}
            height={200}
            title="CSD (minus the second derivative)"
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          Potential: <b>{describeDip(res.dipV)}</b>
        </span>
        <span>
          CSD: <b>{describeDip(res.dipC)}</b>
        </span>
        <span>
          Peaks: <b>{res.peakV.toFixed(2)}</b> µV, <b>{res.peakC.toFixed(3)}</b> µV/cm²
        </span>
        <span>
          Width of one source at half maximum: potential <b>{res.widthV.toFixed(1)}</b> cm, CSD <b>{res.widthC.toFixed(1)}</b> cm
        </span>
      </div>
      <p className="demo-note">
        Grey: the continuous curves; dots: the {nElec} electrodes. The CSD at an electrode is its potential minus the mean of its two
        neighbours, times 2/{res.h.toFixed(2)}² (minus the second difference): a constant added to every electrode, which is all a change of reference does, cancels, so
        the lower plot does not move when you change the reference. The surface Laplacian of a real cap also adds the second derivative across this line.
      </p>
      {code}
    </div>
  );
}

/** Linear interpolation of electrode values (NaN outside the electrodes that have one). */
function interpolate(x: number[], y: number[], t: number): number {
  for (let i = 0; i < x.length - 1; i++) {
    if (t >= x[i] && t <= x[i + 1]) {
      if (!Number.isFinite(y[i]) || !Number.isFinite(y[i + 1])) return NaN;
      const f = (t - x[i]) / (x[i + 1] - x[i]);
      return y[i] + f * (y[i + 1] - y[i]);
    }
  }
  return NaN;
}
