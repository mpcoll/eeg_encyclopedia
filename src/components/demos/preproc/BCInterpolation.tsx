/**
 * Real data: how well does spherical-spline interpolation recover a channel? Drop a good channel of
 * the typical ERP CORE participant (and optionally its nearest neighbours), interpolate it from the
 * rest, and compare with the recorded signal. The bars repeat the test for every channel.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { bandpass, corr } from '../../../lib/dsp/badChannels';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import MetricBars from './bcMetricBars';
import { nearest, scalpOf, type Scalp } from './bcReal';
import { splineMatrix } from '../erp/ecTopo';
import { bcInterpCode } from './code/badChannels';

const WIN: [number, number] = [100, 102]; // s shown

export interface InterpResult {
  r: number;
  /** RMS(interpolated − recorded) / RMS(recorded). */
  relErr: number;
  est: Float64Array;
  truth: Float64Array;
  removed: number[];
}

/**
 * Interpolate channel i from all channels except i and its k nearest neighbours. Both signals are
 * referenced to the average of the channels kept (the reference cancels in the error itself).
 */
export function interpOne(x: Float64Array[], s: Scalp, i: number, k: number): InterpResult {
  const removed = nearest(s.ui, i, k);
  const out = new Set([i, ...removed]);
  const keep = x.map((_, j) => j).filter((j) => !out.has(j));
  const w = splineMatrix(keep.map((j) => s.ui[j]), [s.ui[i]])[0]!;
  const n = x[0].length;
  const ref = new Float64Array(n);
  const est = new Float64Array(n);
  keep.forEach((j, q) => {
    const xj = x[j];
    for (let t = 0; t < n; t++) {
      ref[t] += xj[t] / keep.length;
      est[t] += w[q] * xj[t];
    }
  });
  const truth = new Float64Array(n);
  let se = 0;
  let st = 0;
  for (let t = 0; t < n; t++) {
    truth[t] = x[i][t] - ref[t];
    est[t] -= ref[t];
    se += (est[t] - truth[t]) ** 2;
    st += truth[t] ** 2;
  }
  return { r: corr(est, truth), relErr: Math.sqrt(se / st), est, truth, removed };
}

export default function BCInterpolation() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [target, setTarget] = useState('C3');
  const [k, setK] = useState(0);
  useEffect(() => {
    if (ready) loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const base = useMemo(() => {
    if (!raw) return null;
    const s = scalpOf(raw);
    const x = s.x.map((c) => bandpass(c, s.fs, 0, 1, 40, 50));
    return { s, x };
  }, [raw]);
  const all = useMemo(() => (base ? base.s.names.map((_, i) => interpOne(base.x, base.s, i, k)) : null), [base, k]);

  const controls = (
    <div className="demo-controls">
      <Slider
        label="Channel to interpolate"
        value={base ? base.s.names.indexOf(target) : 4}
        min={0}
        max={29}
        format={(i) => (base ? base.s.names[i] : target)}
        onChange={(i) => base && setTarget(base.s.names[i])}
      />
      <Slider label="Nearest neighbours also bad" value={k} min={0} max={5} onChange={setK} />
    </div>
  );
  const code = <CodeBlock code={bcInterpCode({ target, k })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!base || !all)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data…</p>
        {code}
      </div>
    );

  const { s } = base;
  const ti = s.names.indexOf(target);
  const res = all[ti];
  const i0 = Math.round(WIN[0] * s.fs);
  const i1 = Math.round(WIN[1] * s.fs);
  const tx = Array.from(s.times.subarray(i0, i1));
  const sortedErr = all.map((a) => a.relErr).sort((a, b) => a - b);
  const medErr = (sortedErr[14] + sortedErr[15]) / 2;
  const worst = all.reduce((b, a, i) => (a.relErr > all[b].relErr ? i : b), 0);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ alignItems: 'center' }}>
        <div>
          <HeadDots
            title="Electrodes used"
            onSelect={setTarget}
            dots={s.names.map((n, i) => ({
              name: n,
              u: s.u[i],
              fill: i === ti ? 'var(--accent)' : res.removed.includes(i) ? 'var(--c-pitfall)' : 'var(--bg-elev)',
              emphasis: i === ti,
            }))}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>interpolated</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>also bad (not used)</span>
          </div>
        </div>
        <p className="demo-readout"><span>
          {target}, from {29 - k} channels: correlation with the recording <b>r = {res.r.toFixed(2)}</b>, relative error{' '}
          <b>{(100 * res.relErr).toFixed(0)}%</b> of its RMS. Across all 30 channels: median error <b>{(100 * medErr).toFixed(0)}%</b>,
          worst <b>{s.names[worst]}</b> ({(100 * all[worst].relErr).toFixed(0)}%). Click an electrode to choose it.
        </span></p>
      </div>
      <LinePlot
        x={tx}
        height={200}
        xLabel="Time in the excerpt (s)"
        yLabel="µV"
        series={[
          { y: Array.from(res.truth.subarray(i0, i1)), color: 'var(--text-muted)' },
          { y: Array.from(res.est.subarray(i0, i1)), color: 'var(--accent)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>recorded {target}</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>interpolated {target}</span>
      </div>
      <MetricBars
        names={s.names}
        values={all.map((a) => 100 * a.relErr)}
        flagged={s.names.map((_, i) => i === ti)}
        thresholds={[]}
        yDomain={[0, 150]}
        yLabel="%"
        title={`Relative error when each channel is interpolated (${k} nearest neighbours also removed)`}
        selected={target}
        flagColor="var(--c-decide)"
      />
      {code}
    </div>
  );
}
