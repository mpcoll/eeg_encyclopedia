/**
 * Real data, classic result: the P3 to rare letters follows each trial's response time (ERP CORE,
 * Pz). ERP image of all participants' rare trials sorted by RT, and averages of RT bins.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { stSubjects } from './stData';
import { BandPlot, MatrixImage } from './stPlots';
import { WrapSeg } from './glmShared';
import { kutasCode } from './code/singleTrialModels';

const BIN_COLORS = ['#3f8fd2', '#5b74cc', '#7759bd', '#923fa5', '#a82d82', '#b8285f', '#c0353d', '#c4501f'];

export default function STClassicKutas() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [smooth, setSmooth] = useState(40);
  const [nBins, setNBins] = useState('5');

  const pooled = useMemo(() => {
    if (!data) return null;
    const trials: { x: Float64Array; rt: number }[] = [];
    for (const s of stSubjects(data)) s.trials.forEach((x, i) => s.cond[i] > 0 && trials.push({ x, rt: s.rt[i] }));
    // stable sort by RT (ties keep participant / recording order, as NumPy's stable argsort)
    const idx = trials.map((_, i) => i).sort((a, b) => trials[a].rt - trials[b].rt || a - b);
    return { x: idx.map((i) => trials[i].x), rt: idx.map((i) => trials[i].rt), nSub: data.subjects.length };
  }, [data]);

  const image = useMemo(() => {
    if (!pooled) return null;
    const n = pooled.x.length;
    const nT = pooled.x[0].length;
    const step = Math.max(1, Math.floor(n / 240));
    const rows: Float64Array[] = [];
    const rts: number[] = [];
    for (let r = 0; r < n; r += step) {
      const a = Math.max(0, r - Math.floor(smooth / 2));
      const b = Math.min(n, a + smooth);
      const row = new Float64Array(nT);
      for (let i = a; i < b; i++) for (let t = 0; t < nT; t++) row[t] += pooled.x[i][t] / (b - a);
      rows.push(row);
      rts.push(pooled.rt[r]);
    }
    // fastest trials at the bottom
    return { rows: rows.reverse(), rts: rts.reverse() };
  }, [pooled, smooth]);

  const bins = useMemo(() => {
    if (!pooled || !data) return null;
    const n = pooled.x.length;
    const nb = Number(nBins);
    const nT = data.times.length;
    const tMs = Array.from(data.times, (t) => t * 1000);
    const out: { avg: Float64Array; medRt: number; peakLat: number; peakAmp: number }[] = [];
    // as numpy.array_split: the first n % nb bins get one extra trial
    let start = 0;
    for (let b = 0; b < nb; b++) {
      const size = Math.floor(n / nb) + (b < n % nb ? 1 : 0);
      const avg = new Float64Array(nT);
      for (let i = start; i < start + size; i++) for (let t = 0; t < nT; t++) avg[t] += pooled.x[i][t] / size;
      const r = pooled.rt.slice(start, start + size);
      const medRt = size % 2 ? r[(size - 1) / 2] : (r[size / 2 - 1] + r[size / 2]) / 2;
      let k = -1;
      for (let t = 0; t < nT; t++) if (tMs[t] >= 200 && tMs[t] <= 700 && (k < 0 || avg[t] > avg[k])) k = t;
      out.push({ avg, medRt, peakLat: tMs[k], peakAmp: avg[k] });
      start += size;
    }
    // least-squares slope of peak latency on median RT across bins
    const mx = out.reduce((a, b) => a + b.medRt, 0) / nb;
    const my = out.reduce((a, b) => a + b.peakLat, 0) / nb;
    let sxy = 0;
    let sxx = 0;
    for (const b of out) {
      sxy += (b.medRt - mx) * (b.peakLat - my);
      sxx += (b.medRt - mx) ** 2;
    }
    return { out, slope: sxy / sxx, tMs };
  }, [pooled, data, nBins]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Smoothing (trials)" value={smooth} min={1} max={120} step={1} onChange={setSmooth} />
      <WrapSeg<string>
        label="RT bins"
        options={['3', '5', '8'].map((v) => ({ value: v, label: v }))}
        value={nBins}
        onChange={setNBins}
      />
    </div>
  );
  const code = <CodeBlock title="MNE-Python equivalent (all participants)" code={kutasCode({ subjects: data ? data.subjects.map((s) => s.subject) : [1], nBins: Number(nBins) })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!pooled || !image || !bins || !data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );
  const xr: [number, number] = [bins.tMs[0], bins.tMs[bins.tMs.length - 1]];
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        {pooled.x.length} rare-letter trials of {pooled.nSub} participants at Pz, sorted by response time (fastest at the bottom); black line: the response
      </div>
      <MatrixImage
        rows={image.rows}
        vmax={20}
        xRange={xr}
        overlay={image.rts}
        vlines={[0]}
        xLabel="Time from the letter (ms)"
        yLabel="trials, by RT"
        height={260}
        label="ERP image of rare trials sorted by response time"
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'rgb(214,96,31)' }}>positive (to +20 µV)</span>
        <span style={{ ['--sw' as string]: 'rgb(44,110,190)' }}>negative</span>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Averages of the RT bins
      </div>
      <BandPlot
        x={bins.tMs}
        series={bins.out.map((b, i) => ({ y: b.avg, color: BIN_COLORS[Math.round((i * (BIN_COLORS.length - 1)) / Math.max(1, bins.out.length - 1))] }))}
        yDomain={[-5, 20]}
        zero
        vlines={[{ x: 0 }]}
        xLabel="Time from the letter (ms)"
        yLabel="µV at Pz"
        height={220}
        label="Averages of rare trials binned by response time"
      />
      <div className="demo-legend">
        {bins.out.map((b, i) => (
          <span key={i} style={{ ['--sw' as string]: BIN_COLORS[Math.round((i * (BIN_COLORS.length - 1)) / Math.max(1, bins.out.length - 1))] }}>
            median RT {Math.round(b.medRt)} ms: peak at {Math.round(b.peakLat)} ms
          </span>
        ))}
      </div>
      <div className="demo-readout">
        <span>
          P3 peak latency moves <b>{fmt(bins.slope, 2)}</b> ms per ms of median RT across bins; peak amplitude {fmt(bins.out[0].peakAmp, 3)} µV in the fastest
          bin, {fmt(bins.out[bins.out.length - 1].peakAmp, 3)} µV in the slowest
        </span>
      </div>
      <p className="demo-note">
        Trials are pooled across participants, so the image mixes between-participant differences (a slow responder contributes mostly to the top
        rows) with within-participant ones; the regression demos above keep the two apart by centring RT within each participant. The peak is the
        largest value between 200 and 700 ms of each bin average.
      </p>
      {code}
    </div>
  );
}
