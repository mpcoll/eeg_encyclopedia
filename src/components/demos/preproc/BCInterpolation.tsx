/**
 * Real data: how well does spherical-spline interpolation recover a channel? Drop a good channel of
 * the typical ERP CORE participant (and optionally its nearest neighbours), interpolate it from the
 * rest, and compare with the recorded signal. The bars repeat the test for every channel.
 */
import { useEffect, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import MetricBars from './bcMetricBars';
import type { BcRequest, InterpOut } from './bcCompute';
import { bcInterpCode } from './code/badChannels';

const WIN: [number, number] = [100, 102]; // s shown

export default function BCInterpolation() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [target, setTarget] = useState('C3');
  const [k, setK] = useState(0);
  // Interpolating all 30 channels from 150 s of data takes seconds on a phone: computed in a Web
  // Worker (bcCompute.ts), which keeps the filtered data; the previous result stays (dimmed) meanwhile.
  const { result: out, busy, error } = useWorkerResult<BcRequest, InterpOut>(
    () => new Worker(new URL('./bc.worker.ts', import.meta.url), { type: 'module' }),
    ready ? { kind: 'interp', k, target, win: WIN } : null,
    'bc', // one worker for the page's four demos: the data and filtered copies are loaded once
  );
  const base = out ? { s: out } : null;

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
  if (!out)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data…</p>
        {code}
      </div>
    );

  // While a new channel is computed, `out` still holds the previous one: label with its target.
  const s = out;
  const all = out.all;
  const shown = out.target;
  const ti = s.names.indexOf(shown);
  const res = { ...all[ti], truth: out.truth, est: out.est };
  const tx = Array.from(out.times);
  const sortedErr = all.map((a) => a.relErr).sort((a, b) => a - b);
  const medErr = (sortedErr[14] + sortedErr[15]) / 2;
  const worst = all.reduce((b, a, i) => (a.relErr > all[b].relErr ? i : b), 0);

  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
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
            {shown}, from {29 - out.k} channels: correlation with the recording <b>r = {res.r.toFixed(2)}</b>, relative error{' '}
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
            { y: Array.from(res.truth), color: 'var(--text-muted)' },
            { y: Array.from(res.est), color: 'var(--accent)' },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>recorded {shown}</span>
          <span style={{ ['--sw' as string]: 'var(--accent)' }}>interpolated {shown}</span>
        </div>
        <MetricBars
          names={s.names}
          values={all.map((a) => 100 * a.relErr)}
          flagged={s.names.map((_, i) => i === ti)}
          thresholds={[]}
          yDomain={[0, 150]}
          yLabel="%"
          title={`Relative error when each channel is interpolated (${out.k} nearest neighbours also removed)`}
          selected={shown}
          flagColor="var(--c-decide)"
        />
      </div>
      {code}
    </div>
  );
}
