/**
 * Classic result, Bigdely-Shamlo et al. (2015), on real data: the plain average reference carries
 * the noise of bad channels into every channel; PREP's robust reference (detect noisy channels,
 * interpolate them, then average) does not. ERP CORE participant 31, whose F3 and C4 carry strong
 * 60 Hz noise; an extra channel can be made bad by adding intermittent noise.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { corr, bandpass } from '../../../lib/dsp/badChannels';
import { welch } from '../../../lib/dsp/spectrum';
import { rng, gaussian } from '../../../lib/dsp/random';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import MetricBars from './bcMetricBars';
import { prepFilter, robustReference, scalpOf, subtract } from './bcReal';
import { bcPrepCode } from './code/badChannels';

const EXTRA = ['none', 'Pz', 'O2', 'Fz'] as const;
type Extra = (typeof EXTRA)[number];
type Which = 'detect' | 'authors';

/** Intermittent noise: 2 s bursts of broadband noise every 10 s (µV, RMS during a burst = amp). */
export function burstNoise(n: number, fs: number, amp: number, seed = 5): Float64Array {
  const g = gaussian(rng(seed));
  const y = new Float64Array(n);
  for (let t = 0; t < n; t++) if ((t / fs) % 10 < 2) y[t] = amp * g();
  return y;
}

function lineRms(x: Float64Array, fs: number): number {
  const y = bandpass(x, fs, 57, 58, 62, 63);
  let s = 0;
  for (let t = 0; t < y.length; t++) s += y[t] * y[t];
  return Math.sqrt(s / y.length);
}

export default function BCClassicPREP() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [extra, setExtra] = useState<Extra>('none');
  const [amp, setAmp] = useState(100);
  const [view, setView] = useState('Cz');
  const [which, setWhich] = useState<Which>('detect');
  useEffect(() => {
    if (ready) loadErpcoreRaw('badchan').then(setRaw, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const base = useMemo(() => {
    if (!raw) return null;
    const s = scalpOf(raw);
    return { s, ...prepFilter(s) };
  }, [raw]);
  const res = useMemo(() => {
    if (!base) return null;
    const { s } = base;
    let { hp, lp } = base;
    if (extra !== 'none') {
      const e = s.names.indexOf(extra);
      const noise = burstNoise(hp[0].length, s.fs, amp);
      hp = hp.slice();
      lp = lp.slice();
      hp[e] = Float64Array.from(hp[e], (v, t) => v + noise[t]);
      // the low-passed copy gets the noise below 50 Hz
      const nl = bandpass(noise, s.fs, 0, 0, 45, 50);
      lp[e] = Float64Array.from(lp[e], (v, t) => v + nl[t]);
    }
    const n = hp[0].length;
    const avg = new Float64Array(n);
    for (const c of hp) for (let t = 0; t < n; t++) avg[t] += c[t] / hp.length;
    const authors = (raw?.meta.authors_interpolated ?? []).map((c) => c.replace('FP', 'Fp'));
    const fixed = which === 'authors' ? s.names.map((n) => authors.includes(n) || n === extra) : undefined;
    const rob = robustReference(hp, lp, s.ui, s.fs, undefined, fixed);
    const A = subtract(hp, avg);
    const R = subtract(hp, rob.ref);
    return {
      A,
      R,
      rob,
      r: corr(avg, rob.ref),
      lineA: A.map((c) => lineRms(c, s.fs)),
      lineR: R.map((c) => lineRms(c, s.fs)),
    };
  }, [base, extra, amp, which, raw]);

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
  if (!base || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data and computing both references…</p>
        {code}
      </div>
    );

  const { s } = base;
  const vi = s.names.indexOf(view);
  const nfft = 2 * s.fs;
  const pa = welch(res.A[vi], s.fs, { nFft: nfft, nPerSeg: nfft, nOverlap: nfft / 2, window: 'hann' });
  const pr = welch(res.R[vi], s.fs, { nFft: nfft, nPerSeg: nfft, nOverlap: nfft / 2, window: 'hann' });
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
      {code}
    </div>
  );
}
