/**
 * Real data: the seven ERP CORE components (Kappenman et al., 2021). For the chosen component, the
 * grand-average waveforms of both conditions and their difference at the authors' electrode, with the
 * recommended measurement window, and a scalp map of the difference at a chosen latency.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { contraIpsi, grandAverage, loadErpcoreAverages, meanInWindow, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { interpolate, splineMatrix } from './ecTopo';
import { atlasCode } from './code/erpComponents';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

const COMPONENTS: { value: ErpcoreParadigm; label: string; task: string }[] = [
  { value: 'n170', label: 'N170', task: 'faces vs cars' },
  { value: 'mmn', label: 'MMN', task: 'deviant vs standard tones, ignored' },
  { value: 'n2pc', label: 'N2pc', task: 'visual search, target left or right' },
  { value: 'n400', label: 'N400', task: 'unrelated vs related word pairs' },
  { value: 'p3', label: 'P3', task: 'rare vs frequent letters (oddball)' },
  { value: 'lrp', label: 'LRP', task: 'flanker task, left or right hand' },
  { value: 'ern', label: 'ERN', task: 'flanker task, incorrect vs correct responses' },
];
const LATERAL = new Set<ErpcoreParadigm>(['n2pc', 'lrp']);
const GRID = gridPoints();
const pretty = (s: string) => s.replace(/_/g, ' ');

/** Interpolation matrix, with the map left blank more than 10° beyond the lowest electrode. */
function maskedSpline(u: Vec3[]) {
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2] / Math.hypot(e[0], e[1], e[2]))));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (10 * Math.PI) / 180));
  return splineMatrix(u, GRID.map((g) => (g && g[2] >= lim ? g : null)));
}

interface Derived {
  t: number[];
  a: number[];
  b: number[];
  diff: number[];
  labels: [string, string];
  /** Difference map data: [channel][time] (condition 1 − condition 2). */
  mapData: Float64Array[];
  vmax: number;
  W: (Float64Array | null)[];
  meanDiff: number;
  authorsMean: number;
  peak: { lat: number; amp: number };
}

function derive(avg: ErpcoreAverages, paradigm: ErpcoreParadigm): Derived {
  const m = avg.meta;
  const nS = m.subjects.length;
  const nT = m.n_times;
  const meas = m.measurement;
  const t = Array.from(avg.times, (s) => s * 1000);
  let a: Float64Array;
  let b: Float64Array;
  let labels: [string, string];
  if (LATERAL.has(paradigm)) {
    const left = meas.channel.split('/')[0];
    a = new Float64Array(nT);
    b = new Float64Array(nT);
    for (let s = 0; s < nS; s++) {
      const ci = contraIpsi(avg, s, left);
      for (let i = 0; i < nT; i++) {
        a[i] += ci.contra[i] / nS;
        b[i] += ci.ipsi[i] / nS;
      }
    }
    labels = ['contralateral', 'ipsilateral'];
  } else {
    a = grandAverage(avg, 0, meas.channel);
    b = grandAverage(avg, 1, meas.channel);
    labels = [pretty(m.conditions[0]), pretty(m.conditions[1])];
  }
  const diff = Array.from(a, (v, i) => v - b[i]);
  // Map: grand-average condition 1 − condition 2 at every channel.
  const mapData = m.channels.map((ch) => {
    const x = grandAverage(avg, 0, ch);
    const y = grandAverage(avg, 1, ch);
    return Float64Array.from(x, (v, i) => v - y[i]);
  });
  const [w0, w1] = meas.window_ms;
  let vmax = 0;
  for (const x of mapData) for (let i = 0; i < nT; i++) if (t[i] >= w0 && t[i] <= w1) vmax = Math.max(vmax, Math.abs(x[i]));
  const sign = meas.area_latency_polarity === 'positive' ? 1 : -1;
  let peak = { lat: NaN, amp: NaN };
  for (let i = 0; i < nT; i++)
    if (t[i] >= w0 && t[i] <= w1 && (!Number.isFinite(peak.amp) || sign * diff[i] > sign * peak.amp)) peak = { lat: t[i], amp: diff[i] };
  const scores = m.authors_scores.mean_amp_diff;
  return {
    t,
    a: Array.from(a),
    b: Array.from(b),
    diff,
    labels,
    mapData,
    vmax: Math.max(0.5, Math.ceil(vmax * 1.1 * 2) / 2),
    W: maskedSpline(m.u as Vec3[]),
    meanDiff: meanInWindow(diff, avg.times, meas.window_ms),
    authorsMean: scores.reduce((s, v) => s + v, 0) / scores.length,
    peak,
  };
}

export default function ECAtlas() {
  const [paradigm, setParadigm] = useState<ErpcoreParadigm>('p3');
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState('');
  const [mapMs, setMapMs] = useState<number | null>(null);

  useEffect(() => {
    let alive = true;
    setAvg(null);
    setError('');
    loadErpcoreAverages(paradigm)
      .then((d) => {
        if (!alive) return;
        setAvg(d);
        const [w0, w1] = d.meta.measurement.window_ms;
        setMapMs(Math.round((w0 + w1) / 2 / 10) * 10);
      })
      .catch((e) => alive && setError(String(e.message ?? e)));
    return () => {
      alive = false;
    };
  }, [paradigm]);

  const d = useMemo(() => (avg && avg.meta.paradigm.toLowerCase() === paradigm ? derive(avg, paradigm) : null), [avg, paradigm]);
  const info = COMPONENTS.find((c) => c.value === paradigm)!;

  const mapValues = useMemo(() => {
    if (!d || mapMs === null) return null;
    let k = 0;
    for (let i = 1; i < d.t.length; i++) if (Math.abs(d.t[i] - mapMs) < Math.abs(d.t[k] - mapMs)) k = i;
    return { values: interpolate(d.W, d.mapData.map((x) => x[k])), at: d.t[k] };
  }, [d, mapMs]);

  const code = <CodeBlock code={atlasCode(paradigm, mapMs ?? 0)} title="MNE-Python: the same analysis on the ERP CORE files" />;
  // Seven options: the shared Segmented with tighter padding so that it fits a phone screen.
  const selector = (
    <div>
      <div className="demo-sub">Component</div>
      <div className="demo-seg" role="group" aria-label="Component" style={{ fontSize: '0.8rem' }}>
        {COMPONENTS.map((c) => (
          <button key={c.value} type="button" aria-pressed={c.value === paradigm} onClick={() => setParadigm(c.value)} style={{ padding: '0.3rem 0.5rem' }}>
            {c.label}
          </button>
        ))}
      </div>
    </div>
  );

  if (!avg || !d || mapMs === null || !mapValues)
    return (
      <div>
        <div className="demo-controls">{selector}</div>
        <p className="demo-readout">{error ? `Could not load the data: ${error}` : 'Loading ERP CORE data…'}</p>
        {code}
      </div>
    );

  const m = avg.meta;
  const meas = m.measurement;
  const [w0, w1] = meas.window_ms;
  const lo = Math.min(...d.a, ...d.b, ...d.diff);
  const hi = Math.max(...d.a, ...d.b, ...d.diff);
  const pad = (hi - lo) * 0.08;
  const lateral = LATERAL.has(paradigm);
  const highlight = new Set(meas.channel.split('/'));
  const electrodes = m.channels_mne.map((name, i) => ({ u: m.u[i] as Vec3, name, highlight: highlight.has(m.channels[i]) }));
  const lockWord = m.lock === 'response' ? 'response' : 'stimulus';
  return (
    <div>
      <div className="demo-controls">{selector}</div>
      <div className="demo-controls">
        <Slider label="Latency of the scalp map" value={mapMs} min={Math.ceil(d.t[0] / 10) * 10} max={Math.floor(d.t[d.t.length - 1] / 10) * 10} step={10} unit="ms" onChange={setMapMs} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">
            {info.label} at {meas.channel}: {info.task}
          </div>
          <LinePlot
            x={d.t}
            width={400}
            height={260}
            xLabel={`Time from the ${lockWord} (ms)`}
            yLabel="µV, positive up"
            yDomain={[lo - pad, hi + pad]}
            spans={[{ x0: w0, x1: w1, label: 'window', color: 'var(--c-decide)' }]}
            vlines={[{ x: mapValues.at, color: 'var(--text-muted)' }]}
            series={[
              { y: d.a, color: 'var(--accent)', label: d.labels[0] },
              { y: d.b, color: 'var(--text-muted)', label: d.labels[1] },
              { y: d.diff, color: 'var(--c-pitfall)', label: 'difference' },
            ]}
          />
          <p className="demo-note">
            Blue: {d.labels[0]}. Grey: {d.labels[1]}. Red: the difference ({meas.difference.replace(' - ', ' minus ')}). Shaded: the recommended measurement window.
          </p>
        </div>
        <div>
          <div className="demo-panel-title">
            {lateral ? `${pretty(m.conditions[0])} minus ${pretty(m.conditions[1])}` : meas.difference.replace(' - ', ' minus ')} at {mapMs} ms
          </div>
          <HeadMap values={mapValues.values} vmax={d.vmax} unit="µV" electrodes={electrodes} />
          <p className="demo-note">
            {lateral
              ? 'For a lateralized component, left minus right shows it as a negativity over one hemisphere and its mirror image over the other.'
              : 'Spherical-spline interpolation between 28 electrodes (P9 and P10 are not in the files); the highlighted electrode is the one used for measurement.'}{' '}
            The map uses the sample nearest to the chosen latency ({fmt(mapValues.at, 1)} ms; data at 256 Hz).
          </p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          participants <b>{m.subjects.length}</b>
        </span>
        <span>
          reference <b>{m.reference}</b>
        </span>
        <span>
          mean of the difference, {w0} to {w1} ms <b>{d.meanDiff.toFixed(2)}</b> µV (published: {d.authorsMean.toFixed(2)} µV)
        </span>
        <span>
          peak of the grand-average difference <b>{fmt(d.peak.amp, 3)}</b> µV at <b>{fmt(d.peak.lat, 3)}</b> ms
        </span>
      </div>
      <p className="demo-note">
        Real data: per-participant averages from the ERP CORE authors’ own processing (ICA-corrected, artifact trials removed), averaged across
        participants here. Published value: the mean of the authors’ per-participant scores.
      </p>
      {code}
    </div>
  );
}
