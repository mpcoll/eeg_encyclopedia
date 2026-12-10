/**
 * Classic result (Clayson, Baldwin & Larson, 2013), simulated: the same true P3 measured from
 * averages with more and more background noise. Bias and SD of mean amplitude, adaptive mean, peak
 * amplitude, peak latency and centroid latency, relative to the noise-free scores.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { CMP_TIMES, expectedAverage, simulateAverage, type CmpSimParams } from './cmpSim';
import { MEASURES, finite, mean, sd, type MeasureId } from './cmpMeasures';
import { CMP_WINDOWS, type CmpWinKey } from './CMArena';
import { classicCode } from './code/compareErp';

const NOISE = [0, 5, 10, 15, 20, 25, 30, 35, 40];
const NS = [10, 20, 30, 40, 60];
const R = 200;
const AMP: MeasureId[] = ['mean', 'adaptive', 'peak'];
const LAT: MeasureId[] = ['peakLat', 'centroid'];
const COLORS: Record<string, string> = {
  mean: 'var(--accent)',
  adaptive: 'var(--c-choose)',
  peak: 'var(--c-pitfall)',
  peakLat: 'var(--c-pitfall)',
  centroid: 'var(--c-decide)',
};

export default function CMClassicNoise() {
  const [ready, setReady] = useState(false);
  const [nIdx, setNIdx] = useState(2);
  const [win, setWin] = useState<CmpWinKey>('std');
  const [lowpass, setLowpass] = useState(false);
  useEffect(() => setReady(true), []);

  const nTrials = NS[nIdx];
  const sim = useDeferredValue(useMemo(() => ({ nTrials, win, lowpass }), [nTrials, win, lowpass]));

  const res = useMemo(() => {
    if (!ready) return null;
    const w = CMP_WINDOWS[sim.win];
    const base: CmpSimParams = { amp: 10, lat: 0.4, width: 0.07, slow: 0, jitter: 0, nTrials: sim.nTrials, noise: 0, lowpass: sim.lowpass ? 20 : 0 };
    const ref = expectedAverage(base);
    const ids = [...AMP, ...LAT];
    const nf = Object.fromEntries(ids.map((id) => [id, MEASURES[id].f(ref, CMP_TIMES, w)]));
    const out: Record<string, { bias: number[]; sd: number[] }> = Object.fromEntries(ids.map((id) => [id, { bias: [], sd: [] }]));
    NOISE.forEach((noise, k) => {
      const randn = gaussian(rng(5000 + 97 * k));
      const vals: Record<string, number[]> = Object.fromEntries(ids.map((id) => [id, []]));
      for (let r = 0; r < R; r++) {
        const y = simulateAverage({ ...base, noise }, randn);
        for (const id of ids) vals[id].push(MEASURES[id].f(y, CMP_TIMES, w));
      }
      for (const id of ids) {
        const v = finite(vals[id]);
        out[id].bias.push(mean(v) - nf[id]);
        out[id].sd.push(v.length > 1 ? sd(v) : 0);
      }
    });
    return { out, nf };
  }, [ready, sim]);

  const plot = (ids: MeasureId[], key: 'bias' | 'sd', title: string, yLabel: string, base: [number, number]) => {
    if (!res) return null;
    // widen the fixed axis if a curve leaves it (e.g. the wide window), in steps of 5
    const top = Math.max(base[1], Math.ceil(Math.max(...ids.flatMap((id) => res.out[id][key])) / 5) * 5);
    const yDomain: [number, number] = [base[0], top];
    return (
      <LinePlot
        x={NOISE}
        width={400}
        height={230}
        title={title}
        xLabel="Single-trial noise SD (µV)"
        yLabel={yLabel}
        yDomain={yDomain}
        series={ids.map((id) => ({ y: res.out[id][key], color: COLORS[id], label: MEASURES[id].label }))}
      />
    );
  };

  const legend = (ids: MeasureId[]) => (
    <div className="demo-readout" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem 1rem' }}>
      {res &&
        ids.map((id) => (
          <span key={id}>
            <span style={{ color: COLORS[id] }}>■</span> {MEASURES[id].label}: bias <b>{res.out[id].bias[6].toFixed(MEASURES[id].kind === 'latency' ? 0 : 1)}</b>, SD{' '}
            <b>{res.out[id].sd[6].toFixed(MEASURES[id].kind === 'latency' ? 0 : 1)}</b>{' '}
            {MEASURES[id].unit} at 30 µV
          </span>
        ))}
    </div>
  );

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Trials per average" value={nIdx} min={0} max={NS.length - 1} step={1} format={(i) => `${NS[i]}`} onChange={setNIdx} />
        <Segmented<CmpWinKey>
          label="Measurement window"
          value={win}
          onChange={setWin}
          options={(Object.keys(CMP_WINDOWS) as CmpWinKey[]).map((k) => ({ value: k, label: CMP_WINDOWS[k].label }))}
        />
        <Checkbox label="Low-pass the averages at 20 Hz" checked={lowpass} onChange={setLowpass} />
      </div>
      {res ? (
        <>
          <div className="demo-pair">
            <div>{plot(AMP, 'bias', 'Amplitude: bias', 'Bias (µV)', [-1, 9])}</div>
            <div>{plot(AMP, 'sd', 'Amplitude: SD', 'SD (µV)', [0, 9])}</div>
          </div>
          {legend(AMP)}
          <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
            <div>{plot(LAT, 'bias', 'Latency: bias', 'Bias (ms)', [-10, 30])}</div>
            <div>{plot(LAT, 'sd', 'Latency: SD', 'SD (ms)', [0, 80])}</div>
          </div>
          {legend(LAT)}
          <p className="demo-note">
            Simulated: a P3 of 10 µV at 400 ms in EEG-like noise; {R} simulated averages per noise level. Bias and SD are relative to the noise-free
            scores (mean amplitude {fmt(res.nf.mean, 2)} µV, centroid latency {fmt(res.nf.centroid, 3)} ms in this window).
          </p>
        </>
      ) : (
        <p className="demo-note">Computing…</p>
      )}
      <CodeBlock code={classicCode({ R, nTrials, noiseLevels: NOISE, win: CMP_WINDOWS[win], lowpass })} />
    </div>
  );
}
