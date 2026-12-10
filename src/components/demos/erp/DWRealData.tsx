/**
 * Difference waves in real data: ERP CORE (Kappenman et al., 2021) N2pc, LRP and MMN. Parent
 * waveforms (contralateral and ipsilateral, or deviant and standard), the difference with ±1 SE
 * across participants, and the authors' measurement window. One participant can be shown instead
 * of the grand average.
 */
import { useEffect, useMemo, useState } from 'react';
import { contraIpsi, loadErpcoreAverages, meanInWindow, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { sub, windowSd } from './dwShared';
import { realDataCode, type DWParadigm } from './code/differenceWaves';

const SPEC: Record<DWParadigm, { key: 'n2pc' | 'lrp' | 'mmn'; labels: [string, string]; diffLabel: string; yDomain: [number, number]; dDomain: [number, number] }> = {
  N2pc: { key: 'n2pc', labels: ['contralateral to the target', 'ipsilateral to the target'], diffLabel: 'contra − ipsi', yDomain: [-4, 10], dDomain: [-4, 2] },
  LRP: { key: 'lrp', labels: ['contralateral to the hand', 'ipsilateral to the hand'], diffLabel: 'contra − ipsi', yDomain: [-8, 6], dDomain: [-5, 2] },
  MMN: { key: 'mmn', labels: ['deviants (70 dB, p = .2)', 'standards (80 dB) after a standard'], diffLabel: 'deviant − standard', yDomain: [-6, 6], dDomain: [-4, 2] },
};

/** Parent waveforms of one participant: [condition 1, condition 2]. */
function parents(avg: ErpcoreAverages, p: DWParadigm, s: number): [Float64Array, Float64Array] {
  if (p === 'MMN') {
    const c = avg.meta.channels.indexOf('FCz');
    return [avg.data[0][s][c], avg.data[1][s][c]];
  }
  const { contra, ipsi } = contraIpsi(avg, s, p === 'N2pc' ? 'PO7' : 'C3');
  return [contra, ipsi];
}

export default function DWRealData() {
  const [paradigm, setParadigm] = useState<DWParadigm>('N2pc');
  const [who, setWho] = useState(0); // 0 = grand average, otherwise index + 1
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setAvg(null);
    setError(null);
    loadErpcoreAverages(SPEC[paradigm].key)
      .then((a) => alive && setAvg(a))
      .catch((e) => alive && setError(String(e.message ?? e)));
    return () => {
      alive = false;
    };
  }, [paradigm]);

  const nSubj = avg?.meta.subjects.length ?? 0;
  const whoClamped = Math.min(who, nSubj);

  const res = useMemo(() => {
    if (!avg) return null;
    const m = avg.meta.measurement;
    const t = avg.times;
    const n = avg.meta.subjects.length;
    const per = Array.from({ length: n }, (_, s) => parents(avg, paradigm, s));
    const diffs = per.map(([a, b]) => sub(a, b));
    const scores = diffs.map((d) => meanInWindow(d, t, m.window_ms));
    const meanScore = scores.reduce((x, y) => x + y, 0) / n;
    const sdScore = Math.sqrt(scores.reduce((x, y) => x + (y - meanScore) ** 2, 0) / (n - 1));
    const nNeg = scores.filter((v) => v < 0).length;
    const mean = (xs: Float64Array[]) => Array.from(t, (_, i) => xs.reduce((acc, x) => acc + x[i], 0) / xs.length);
    let a: number[];
    let b: number[];
    let d: number[];
    let lo: number[] | null = null;
    let hi: number[] | null = null;
    if (whoClamped === 0) {
      a = mean(per.map((x) => x[0]));
      b = mean(per.map((x) => x[1]));
      d = mean(diffs);
      const se = Array.from(t, (_, i) => {
        const v = diffs.reduce((acc, x) => acc + (x[i] - d[i]) ** 2, 0) / (n - 1);
        return Math.sqrt(v / n);
      });
      lo = d.map((v, i) => v - se[i]);
      hi = d.map((v, i) => v + se[i]);
    } else {
      const s = whoClamped - 1;
      a = Array.from(per[s][0]);
      b = Array.from(per[s][1]);
      d = Array.from(diffs[s]);
    }
    const base: [number, number] = [m.baseline_ms[0] / 1000, m.baseline_ms[1] / 1000];
    const authors = avg.meta.authors_scores.mean_amp_diff;
    return {
      t: Array.from(t),
      a,
      b,
      d,
      lo,
      hi,
      win: m.window_ms,
      base,
      score: meanInWindow(d, t, m.window_ms),
      meanScore,
      sdScore,
      dz: meanScore / sdScore,
      nNeg,
      n,
      authorsMean: authors.reduce((x, y) => x + y, 0) / authors.length,
      sdA: windowSd(t, a, ...base),
      sdB: windowSd(t, b, ...base),
      sdD: windowSd(t, d, ...base),
      subject: whoClamped === 0 ? null : avg.meta.subjects[whoClamped - 1],
      lock: avg.meta.lock,
    };
  }, [avg, paradigm, whoClamped]);

  const controls = (
    <div>
      <Segmented<DWParadigm>
        label="Component"
        options={[
          { value: 'N2pc', label: 'N2pc' },
          { value: 'LRP', label: 'LRP' },
          { value: 'MMN', label: 'MMN' },
        ]}
        value={paradigm}
        onChange={setParadigm}
      />
      <div className="demo-controls" style={{ marginTop: '0.6rem' }}>
        <Slider
          label="Participant"
          value={whoClamped}
          min={0}
          max={Math.max(nSubj, 1)}
          step={1}
          format={(v) => (v === 0 ? 'grand average' : avg ? `#${avg.meta.subjects[v - 1]}` : String(v))}
          onChange={setWho}
        />
      </div>
    </div>
  );
  if (error) return <div>{controls}<p className="demo-readout">Could not load the data: {error}</p></div>;
  if (!res) return <div>{controls}<p className="demo-readout">Loading ERP CORE averages…</p></div>;

  const spec = SPEC[paradigm];
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const D = 'var(--c-decide)';
  const M = 'var(--text-muted)';
  const zero = res.t.map(() => 0);
  const xLabel = res.lock === 'response' ? 'Time from response (s)' : 'Time from stimulus (s)';
  const span = [{ x0: res.win[0] / 1000, x1: res.win[1] / 1000, color: M }];
  const dSeries = [{ y: zero, color: M, dashed: true }, { y: res.d, color: D }];
  if (res.lo && res.hi) dSeries.push({ y: res.lo, color: D, dashed: true }, { y: res.hi, color: D, dashed: true });
  const ch = paradigm === 'N2pc' ? 'PO7/PO8' : paradigm === 'LRP' ? 'C3/C4' : 'FCz';
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Parent waveforms, {ch}</div>
          <LinePlot x={res.t} series={[{ y: res.a, color: A }, { y: res.b, color: B }, { y: zero, color: M, dashed: true }]} yDomain={spec.yDomain} xLabel={xLabel} yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} spans={span} height={230} width={420} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: A }}>{spec.labels[0]}</span>
            <span style={{ ['--sw' as string]: B }}>{spec.labels[1]}</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Difference: {spec.diffLabel}</div>
          <LinePlot x={res.t} series={dSeries} yDomain={spec.dDomain} xLabel={xLabel} yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} spans={span} height={230} width={420} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: D }}>{res.subject === null ? `mean of ${res.n} participants (dashed: ±1 SE)` : `participant ${res.subject}`}</span>
            <span>shaded: ERP CORE window, {res.win[0]} to {res.win[1]} ms</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          mean in window, {res.subject === null ? 'grand average' : `participant ${res.subject}`}: <b>{fmt(res.score, 2)}</b> µV
        </span>
        <span>
          across participants: <b>{fmt(res.meanScore, 2)}</b> ± <b>{fmt(res.sdScore, 2)}</b> µV (SD), d<sub>z</sub> = <b>{Math.abs(res.dz).toFixed(2)}</b>, negative in <b>{res.nNeg}</b> of {res.n}
        </span>
        <span>
          baseline noise (SD): parents <b>{res.sdA.toFixed(2)}</b> and <b>{res.sdB.toFixed(2)}</b>, difference <b>{res.sdD.toFixed(2)}</b> µV
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE by Emily S. Kappenman and Steven J. Luck, CC BY-SA 4.0; the authors’ own per-participant averages (ICA-corrected,
        artifactual trials excluded, referenced to the average of P9 and P10). Mean amplitudes use the authors’ windows; their published mean is{' '}
        {fmt(res.authorsMean, 2)} µV. Positive is plotted up.
      </p>
      <CodeBlock
        code={realDataCode(paradigm, res.subject ?? avg!.meta.subjects[0])}
        title={`MNE-Python: the ${paradigm} difference for participant ${res.subject ?? avg!.meta.subjects[0]}`}
        note="Downloads the authors' epoched files for one participant from OSF (about 8 MB) and computes the same difference wave and mean amplitude as the demo."
      />
    </div>
  );
}
