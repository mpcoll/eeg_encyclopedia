/**
 * What a DC-coupled, single-ended amplifier actually records: electrode offsets and drift, and the
 * spectrum before and after re-referencing, in the 40 raw ERP CORE P3 recordings (BioSemi ActiveTwo).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { Histogram } from './designPlots';
import { LogLogPlot, Legend } from './hwPlots';
import { sincResponse } from '../../../lib/dsp/hardware';
import { realAmpCode } from './code/hardware';

interface Band {
  median: number[];
  q25: number[];
  q75: number[];
}
interface AmpData {
  channels: string[];
  subjects: number[];
  duration_s: number[];
  offset_mv: number[][];
  drift_mv: number[][];
  line_60hz_asd: { single_ended: number[]; average: number[] };
  freqs: number[];
  asd_single_ended: Band;
  asd_average: Band;
  drift_subject: number;
  drift_trace_mv: number[][];
}

let cache: Promise<AmpData> | null = null;
function load(): Promise<AmpData> {
  const base = (import.meta.env.BASE_URL ?? '/').replace(/\/?$/, '/');
  cache ??= fetch(`${base}data/hw_erpcore_amp.json`).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  });
  return cache;
}

const median = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
};
const quantile = (a: number[], q: number) => {
  const s = [...a].sort((x, y) => x - y);
  const h = (s.length - 1) * q;
  const i = Math.floor(h);
  return s[i] + (h - i) * ((s[i + 1] ?? s[i]) - s[i]);
};

/** ±full scale of a 24-bit converter with BioSemi's 31.25 nV least significant bit, mV. */
const RANGE_MV = 2 ** 23 * 31.25e-6;

export default function HWRealAmp() {
  const [d, setD] = useState<AmpData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [view, setView] = useState<'both' | 'se' | 'avg'>('both');
  useEffect(() => {
    load().then(setD, (e) => setErr(String(e)));
  }, []);

  const stats = useMemo(() => {
    if (!d) return null;
    const off = d.offset_mv.flat();
    const abs = off.map(Math.abs);
    const drift = d.drift_mv.flat();
    return {
      off,
      absMed: median(abs),
      absP90: quantile(abs, 0.9),
      absMax: Math.max(...abs),
      driftMed: median(drift),
      driftP90: quantile(drift, 0.9),
      driftOver20: drift.filter((v) => v > 20).length,
      nCh: drift.length,
      lineSe: median(d.line_60hz_asd.single_ended),
      lineAvg: median(d.line_60hz_asd.average),
    };
  }, [d]);

  const drift = useMemo(() => {
    if (!d) return null;
    const n = d.drift_trace_mv[0].length;
    const t = Array.from({ length: n }, (_, i) => i + 0.5);
    const all = d.drift_trace_mv.flat();
    return { t, lo: Math.min(...all), hi: Math.max(...all) };
  }, [d]);

  const filt = useMemo(() => {
    if (!d) return null;
    const i300 = d.freqs.indexOf(300);
    const scale = d.asd_single_ended.median[i300] / sincResponse(300, 1024, 5);
    return d.freqs.map((f) => sincResponse(f, 1024, 5) * scale);
  }, [d]);

  if (err) return <p className="demo-readout">Could not load the data: {err}</p>;
  if (!d || !stats || !drift || !filt) return <p className="demo-readout">Loading ERP CORE amplifier statistics…</p>;

  const se = d.asd_single_ended;
  const av = d.asd_average;
  const series = [
    ...(view !== 'avg' ? [{ y: se.median, lo: se.q25, hi: se.q75, color: 'var(--c-pitfall)' }] : []),
    ...(view !== 'se' ? [{ y: av.median, lo: av.q25, hi: av.q75, color: 'var(--accent)' }] : []),
    { y: filt, color: 'var(--text-muted)', dashed: true, width: 1.4 },
  ];
  const colors = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-math)', 'var(--c-choose)'];

  return (
    <div>
      <div className="demo-row">
        <div>
          <p className="demo-sub">Offset of each channel (median over the recording), 40 participants × 30 channels</p>
          <Histogram
            values={stats.off}
            binWidth={2.5}
            xDomain={[-50, 50]}
            xLabel="DC offset, single-ended (mV)"
            width={420}
            height={230}
            color="var(--c-pitfall)"
          />
          <p className="demo-readout">
            <span>|offset| median <b>{fmt(stats.absMed, 2)} mV</b></span>
            <span>90th percentile <b>{fmt(stats.absP90, 2)} mV</b></span>
            <span>largest <b>{fmt(stats.absMax, 2)} mV</b></span>
            <span>converter range <b>±{Math.round(RANGE_MV)} mV</b></span>
          </p>
        </div>
        <div>
          <p className="demo-sub">Drift: 1-s means of the 30 channels of participant {d.drift_subject}, single-ended</p>
          <LinePlot
            x={drift.t}
            series={d.drift_trace_mv.map((y, i) => ({ y, color: colors[i % colors.length] }))}
            yDomain={[Math.floor(drift.lo / 5) * 5, Math.ceil(drift.hi / 5) * 5]}
            xLabel="time in the recording (s)"
            yLabel="mV"
            width={420}
            height={230}
          />
          <p className="demo-readout">
            <span>drift (range of 1-s means) median <b>{fmt(stats.driftMed, 2)} mV</b></span>
            <span>90th percentile <b>{fmt(stats.driftP90, 2)} mV</b></span>
            <span>channels above 20 mV <b>{stats.driftOver20} of {stats.nCh}</b></span>
          </p>
        </div>
      </div>
      <p className="demo-sub">Amplitude spectrum: median over channels, then median (line) and quartiles (band) over the 40 participants</p>
      <Segmented
        options={[
          { value: 'both', label: 'Both' },
          { value: 'se', label: 'Single-ended' },
          { value: 'avg', label: 'Average reference' },
        ]}
        value={view}
        onChange={setView}
      />
      <LogLogPlot
        x={d.freqs}
        series={series}
        xDomain={[0.5, 512]}
        yDomain={[0.003, 30]}
        xTicks={[1, 10, 60, 100, 512]}
        xLabel="frequency (Hz)"
        yLabel="µV/√Hz"
        height={300}
        vlines={[{ x: 204.8, label: '204.8 Hz' }]}
      />
      <Legend
        items={[
          ...(view !== 'avg' ? [{ label: 'single-ended (vs CMS)', color: 'var(--c-pitfall)' }] : []),
          ...(view !== 'se' ? [{ label: 'average reference', color: 'var(--accent)' }] : []),
          { label: 'shape of a 5th-order sinc filter (scaled to the single-ended median at 300 Hz)', color: 'var(--text-muted)' },
        ]}
      />
      <p className="demo-readout">
        <span>60 Hz, median over participants: single-ended <b>{fmt(stats.lineSe, 2)} µV/√Hz</b></span>
        <span>average reference <b>{fmt(stats.lineAvg, 2)} µV/√Hz</b></span>
      </p>
      <CodeBlock title="The same statistics with MNE-Python and SciPy, on the authors’ files" code={realAmpCode()} />
    </div>
  );
}
