/**
 * Showing uncertainty in a group ERP: between-participant bands, within-participant bands
 * (Cousineau–Morey), individual participants, and the difference wave with its own interval.
 * Real data: the ERP CORE N170 at PO8, faces vs cars.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { Checkbox, Slider } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import VZBandPlot, { type BandSeries } from './VZBandPlot';
import { betweenCI, differences, excludesZero, withinCI } from './vzErp';
import { uncertaintyCode } from './code/visualization';

type Band = 'none' | 'between' | 'within' | 'subjects';
const CHAN = 'PO8';

/** Contiguous time spans (s) where `flags` is true. */
export function spansOf(times: ArrayLike<number>, flags: boolean[]): [number, number][] {
  const out: [number, number][] = [];
  let start = -1;
  const dt = times[1] - times[0];
  for (let i = 0; i <= flags.length; i++) {
    if (i < flags.length && flags[i]) {
      if (start < 0) start = i;
    } else if (start >= 0) {
      out.push([times[start] - dt / 2, times[i - 1] + dt / 2]);
      start = -1;
    }
  }
  return out;
}

export default function VZErpUncertainty() {
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [band, setBand] = useState<Band>('between');
  const [n, setN] = useState(37);
  const [diff, setDiff] = useState(true);
  const [negUp, setNegUp] = useState(false);
  useEffect(() => {
    loadErpcoreAverages('n170').then(setAvg, (e: Error) => setError(e.message));
  }, []);

  const res = useMemo(() => {
    if (!avg) return null;
    const c = avg.meta.channels.indexOf(CHAN);
    const nn = Math.min(n, avg.meta.subjects.length);
    const faces = avg.data[0].slice(0, nn).map((s) => s[c]);
    const cars = avg.data[1].slice(0, nn).map((s) => s[c]);
    const bf = betweenCI(faces);
    const bc = betweenCI(cars);
    const [wf, wc] = withinCI([faces, cars]);
    const d = betweenCI(differences(faces, cars));
    const ex = excludesZero(d);
    const i130 = avg.times.reduce((b, t, i) => (Math.abs(t - 0.13) < Math.abs(avg.times[b] - 0.13) ? i : b), 0);
    return { faces, cars, bf, bc, wf, wc, d, ex, i130, nn };
  }, [avg, n]);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  if (!avg || !res) return <p className="demo-note">Loading the ERP CORE N170…</p>;
  const x = avg.times;
  const F = 'var(--fig-pos)';
  const C = 'var(--fig-neg)';
  const series: BandSeries[] = [];
  if (band === 'subjects') {
    res.faces.forEach((y) => series.push({ y, color: F, width: 0.7, opacity: 0.25 }));
    res.cars.forEach((y) => series.push({ y, color: C, width: 0.7, opacity: 0.25 }));
  }
  const bandOf = (b: { lo: Float64Array; hi: Float64Array }, w: { lo: Float64Array; hi: Float64Array }) => (band === 'between' ? b : band === 'within' ? w : null);
  const bfx = bandOf(res.bf, res.wf);
  const bcx = bandOf(res.bc, res.wc);
  series.push({ y: res.bf.mean, lo: bfx?.lo, hi: bfx?.hi, color: F, label: 'Faces', width: 2 });
  series.push({ y: res.bc.mean, lo: bcx?.lo, hi: bcx?.hi, color: C, label: 'Cars', width: 2 });
  const all = series.flatMap((s) => [...Array.from(s.y), ...(s.lo ? Array.from(s.lo) : []), ...(s.hi ? Array.from(s.hi) : [])]);
  const dom: [number, number] = [Math.min(...all), Math.max(...all)];
  const dAll = [...Array.from(res.d.lo), ...Array.from(res.d.hi), 0];
  const spans = spansOf(x, res.ex);
  const i = res.i130;
  const half = (b: { half: Float64Array }) => b.half[i].toFixed(2);
  const overlap = res.bf.lo[i] <= res.bc.hi[i] && res.bc.lo[i] <= res.bf.hi[i];

  return (
    <div>
      <VZControls>
        <VZSeg
          label="Uncertainty shown"
          options={[
            { value: 'none', label: 'None' },
            { value: 'between', label: 'Between-participant 95% CI' },
            { value: 'within', label: 'Within-participant 95% CI' },
            { value: 'subjects', label: 'Every participant' },
          ]}
          value={band}
          onChange={setBand}
        />
        <Slider label="Participants" value={n} min={6} max={avg.meta.subjects.length} onChange={setN} />
        <Checkbox label="Show the difference wave" checked={diff} onChange={setDiff} />
        <Checkbox label="Negative up" checked={negUp} onChange={setNegUp} />
      </VZControls>
      <VZBandPlot x={x} series={series} yDomain={dom} negativeUp={negUp} xLabel="Time (s)" yLabel="µV" title={`${CHAN}, grand average of ${res.nn} participants`} height={270} />
      {diff && (
        <VZBandPlot
          x={x}
          series={[{ y: res.d.mean, lo: res.d.lo, hi: res.d.hi, color: 'var(--fig-accent)', label: 'Faces − cars, 95% CI', width: 2 }]}
          yDomain={[Math.min(...dAll), Math.max(...dAll)]}
          negativeUp={negUp}
          xLabel="Time (s)"
          yLabel="µV"
          spans={spans}
          spanLabel="shaded: the CI excludes 0 (uncorrected)"
          title="Difference wave"
          height={210}
        />
      )}
      <div className="demo-readout">
        <span>
          At {Math.round(x[i] * 1000)} ms: faces {res.bf.mean[i].toFixed(2)} µV, cars {res.bc.mean[i].toFixed(2)} µV · 95% CI half-widths between participants ±{half(res.bf)} and ±{half(res.bc)}{' '}
          (the two intervals {overlap ? 'overlap' : 'do not overlap'}), within participants ±{half(res.wf)} · difference {res.d.mean[i].toFixed(2)} ± {half(res.d)} µV
          ({res.ex[i] ? 'excludes 0' : 'includes 0'}).
        </span>
      </div>
      <p className="demo-note">
        Real data: the ERP CORE authors’ averages at PO8 for the first {res.nn} of 37 participants (no low-pass filter, baseline −200 to 0 ms). Between-participant
        intervals: mean ± t × SD / √n at each time. Within-participant intervals: each participant’s mean over the two conditions is replaced by the grand mean before
        computing the interval, which is then widened by √2 (Cousineau, 2005; Morey, 2008). The shading marks single time points and is not corrected for the
        number of time points tested.
      </p>
      <CodeBlock code={uncertaintyCode({ subjects: avg.meta.subjects.slice(0, res.nn), band, negUp })} title="MNE-Python: plot_compare_evokeds with these intervals" />
    </div>
  );
}
