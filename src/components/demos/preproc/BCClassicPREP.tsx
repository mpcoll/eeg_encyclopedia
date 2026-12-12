/**
 * Classic result, Bigdely-Shamlo et al. (2015), on real data: the plain average reference carries
 * the noise of bad channels into every channel; PREP's robust reference (detect noisy channels,
 * interpolate them, then average) does not. ERP CORE participant 31, whose F3 and C4 carry strong
 * 60 Hz noise; an extra channel can be made bad by adding intermittent noise.
 */
import { useEffect, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import MetricBars from './bcMetricBars';
import { PREP_EXTRA as EXTRA, type BcRequest, type PrepExtra as Extra, type PrepResult, type PrepWhich as Which } from './bcCompute';
import { bcPrepCode } from './code/badChannels';

export default function BCClassicPREP() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [extra, setExtra] = useState<Extra>('none');
  const [amp, setAmp] = useState(100);
  const [view, setView] = useState('Cz');
  const [which, setWhich] = useState<Which>('detect');
  // Filtering, the robust reference (several detection passes) and the spectra of 30 channels take
  // seconds on a phone: computed in a Web Worker (bcCompute.ts). While new settings are computed,
  // the previous result stays (dimmed).
  const { result: res, busy, error } = useWorkerResult<BcRequest, PrepResult>(
    () => new Worker(new URL('./bc.worker.ts', import.meta.url), { type: 'module' }),
    ready ? { kind: 'prep', extra, amp, which } : null,
    'bc', // one worker for the page's four demos: the data and filtered copies are loaded once
  );

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Channels interpolated for the robust reference"
        options={[
          { value: 'detect', label: 'Detected (PREP-style)' },
          { value: 'authors', label: 'The authors’ (F3, C4)' },
        ]}
        value={which}
        onChange={setWhich}
      />
      <Segmented label="Make another channel bad" options={EXTRA.map((e) => ({ value: e, label: e === 'none' ? 'No' : e }))} value={extra} onChange={setExtra} />
      {extra !== 'none' && <Slider label="Burst noise (RMS)" value={amp} min={10} max={300} step={10} format={(v) => `${v} µV`} onChange={setAmp} />}
    </div>
  );
  const code = <CodeBlock code={bcPrepCode({ extra: extra === 'none' ? null : extra, amp, authors: which === 'authors' })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data and computing both references…</p>
        {code}
      </div>
    );

  const s = res;
  const vi = s.names.indexOf(view);
  const pa = { freqs: res.freqs, psd: res.psdA[vi] };
  const pr = { freqs: res.freqs, psd: res.psdR[vi] };
  const keep = Array.from(pa.freqs).map((_, i) => i).filter((i) => pa.freqs[i] >= 1 && pa.freqs[i] <= 100);
  const db = (p: ArrayLike<number>) => keep.map((i) => 10 * Math.log10(p[i]));
  const k60 = Array.from(pa.freqs).findIndex((f) => f >= 60);
  const ratio60 = pa.psd[k60] / pr.psd[k60];
  const robBad = s.names.filter((_, i) => res.rob.bad[i]);
  const goodMed = (v: number[]) => {
    const g = v.filter((_, i) => !res.rob.bad[i]).sort((a, b) => a - b);
    return (g[(g.length - 1) >> 1] + g[g.length >> 1]) / 2;
  };

  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        <div className="demo-pair" style={{ alignItems: 'center' }}>
          <div>
            <HeadDots
              title="Interpolated before averaging (robust)"
              onSelect={setView}
              dots={s.names.map((n, i) => ({
                name: n,
                u: s.u[i],
                fill: res.rob.bad[i] ? 'var(--c-pitfall)' : 'var(--bg-elev)',
                emphasis: n === view,
                ring: n === view ? 'var(--accent)' : undefined,
              }))}
            />
            <div className="demo-legend">
              <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>noisy, interpolated</span>
              <span style={{ ['--sw' as string]: 'var(--accent)' }}>ring: spectrum shown (click to change)</span>
            </div>
          </div>
          <div>
            <LinePlot
              x={keep.map((i) => pa.freqs[i])}
              width={400}
              height={250}
              xDomain={[0, 100]}
              xLabel="Frequency (Hz)"
              yLabel="dB re 1 µV²/Hz"
              title={`Power spectrum at ${view}`}
              series={[
                { y: db(pa.psd), color: 'var(--c-pitfall)' },
                { y: db(pr.psd), color: 'var(--accent)' },
              ]}
            />
            <div className="demo-legend">
              <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>average reference</span>
              <span style={{ ['--sw' as string]: 'var(--accent)' }}>robust reference</span>
            </div>
          </div>
        </div>
        <MetricBars
          names={s.names}
          values={res.lineA.map((v, i) => v - res.lineR[i])}
          flagged={res.rob.bad}
          thresholds={[]}
          yDomain={[-1, 3]}
          yLabel="µV"
          title="Extra 60 Hz RMS (57–63 Hz) with the average reference, minus the robust reference"
          selected={view}
        />
        <p className="demo-readout"><span>
          Robust reference: interpolated <b>{robBad.join(', ') || 'none'}</b>
          {res.rob.passes > 0 ? ` (${res.rob.passes} detection passes)` : ' (chosen by hand)'}.
          Correlation between the two reference signals: <b>r = {res.r.toFixed(3)}</b>. 60 Hz power at {view}: <b>{ratio60.toFixed(1)}×</b> higher
          with the average reference. Median 60 Hz RMS over the other channels: <b>{goodMed(res.lineA).toFixed(2)} µV</b> (average) vs{' '}
          <b>{goodMed(res.lineR).toFixed(2)} µV</b> (robust).
        </span></p>
      </div>
      {code}
    </div>
  );
}
