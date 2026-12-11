/**
 * Real data: building time-resolved RDMs from the ERP CORE N170 category averages (four categories,
 * 37 participants), with four distance measures. Shows the RDM at one time point and the time course
 * of each pairwise distance, including what each measure reads when the patterns do not differ
 * (the baseline).
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg, Legend } from '../glm/glmShared';
import { loadRsaN170, type RsaN170 } from '../../../lib/data/rsaN170';
import type { Distance } from '../../../lib/dsp/rsa';
import { CAT_SHORT, PAIRS, allRdms, groupMean, windowMean } from './rsaReal';
import { BandPlot, RdmMatrix, nearestIndex } from './rsaPlots';
import { rsaBuildCode } from './code/rsa';

export const PAIR_COLORS = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-choose)', 'var(--c-math)', 'var(--text-muted)'];

export const DIST_OPTIONS: { value: Distance; label: string }[] = [
  { value: 'correlation', label: 'Correlation (1 − r)' },
  { value: 'euclidean', label: 'Euclidean²' },
  { value: 'mahalanobis', label: 'Mahalanobis²' },
  { value: 'crossnobis', label: 'Crossnobis' },
];

export const DIST_UNIT: Record<Distance, string> = {
  correlation: '1 − r',
  euclidean: 'µV² per channel',
  mahalanobis: 'per channel (noise units)',
  crossnobis: 'per channel (noise units)',
};

export default function RSABuild() {
  const [data, setData] = useState<RsaN170 | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadRsaN170().then(setData, (e) => setError(String(e)));
  }, []);
  const [distance, setDistance] = useState<Distance>('crossnobis');
  const [tMs, setTMs] = useState(148);
  const [who, setWho] = useState(0); // 0 = all participants, k = k-th participant

  const rdms = useMemo(() => (data ? allRdms(data, distance) : null), [data, distance]);
  const view = useMemo(() => {
    if (!data || !rdms) return null;
    const times = data.times;
    const ti = nearestIndex(times, tMs / 1000);
    const single = who > 0 ? rdms[who - 1] : null;
    const g = groupMean(rdms);
    const mean = single ?? g.mean;
    const pairsT = PAIRS.map((_, p) => Float64Array.from(mean, (m) => m[p]));
    const semT = single ? null : PAIRS.map((_, p) => Float64Array.from(g.sem, (m) => m[p]));
    const avgT = Float64Array.from(mean, (m) => m.reduce((a, b) => a + b, 0) / m.length);
    const base = windowMean(times, avgT, -0.1, 0);
    // Peak of the mean distance; for the correlation distance, its minimum (most similar patterns)
    const sign = distance === 'correlation' ? -1 : 1;
    let pk = 0;
    for (let t = 0; t < times.length; t++) if (sign * avgT[t] > sign * avgT[pk]) pk = t;
    // Colour scale over the whole time course, so that matrices at different times can be compared
    let lo = Infinity;
    let hi = -Infinity;
    for (const m of mean)
      for (const v of m) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    if (distance !== 'correlation') lo = Math.min(lo, 0);
    return { ti, rdm: mean[ti], pairsT, semT, base, peak: { t: times[pk], v: avgT[pk] }, lo, hi, now: avgT[ti] };
  }, [data, rdms, tMs, who, distance]);

  const nS = data?.subjects.length ?? 37;
  const controls = (
    <div className="demo-controls">
      <WrapSeg<Distance> label="Distance between two condition patterns" options={DIST_OPTIONS} value={distance} onChange={setDistance} />
      <Slider label="Time of the RDM" value={tMs} min={-100} max={398} step={4} unit="ms" onChange={setTMs} />
      <Slider
        label={who === 0 ? `Participants: mean of all ${nS}` : `Participant: ERP CORE #${data?.subjects[who - 1].subject ?? ''}`}
        value={who}
        min={0}
        max={nS}
        step={1}
        onChange={setWho}
      />
    </div>
  );
  const code = <CodeBlock title="MNE-Python + rsatoolbox: the same RDMs from the authors’ epochs (participant 2 shown)" code={rsaBuildCode(distance)} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !view)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE N170 category averages…</p>
      </div>
    );
  const tShown = Math.round(data.times[view.ti] * 1000);
  const x = data.times.map((t) => Math.round(t * 10000) / 10);
  const digits = distance === 'euclidean' || distance === 'correlation' ? 2 : 3;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">
            RDM at {tShown} ms ({who === 0 ? `mean of ${nS} participants` : `participant ${data.subjects[who - 1].subject}`})
          </div>
          <RdmMatrix n={4} values={view.rdm} labels={CAT_SHORT} vmin={view.lo} vmax={view.hi} digits={digits} colorbarLabel={DIST_UNIT[distance]} size={260} />
        </div>
        <div>
          <div className="demo-panel-title">Each pair of categories over time{who === 0 ? ' (± standard error over participants)' : ''}</div>
          <BandPlot
            x={x}
            height={300}
            width={460}
            xLabel="Time from image onset (ms)"
            yLabel={DIST_UNIT[distance]}
            spans={[{ x0: -100, x1: 0, color: 'var(--text-muted)' }]}
            vlines={[{ x: tShown }]}
            series={view.pairsT.map((y, p) => ({ y, err: view.semT?.[p], color: PAIR_COLORS[p] }))}
          />
          <Legend items={PAIRS.map(([a, b], p) => ({ label: `${CAT_SHORT[a]}–${CAT_SHORT[b]}`, color: PAIR_COLORS[p] }))} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          mean of the six distances: baseline (−100 to 0 ms) <b>{Math.abs(view.base) < 0.01 ? view.base.toFixed(4) : fmt(view.base, 3)}</b>, at {tShown} ms <b>{fmt(view.now, 3)}</b>, {distance === 'correlation' ? 'minimum' : 'peak'}{' '}
          <b>{fmt(view.peak.v, 3)}</b> at <b>{Math.round(view.peak.t * 1000)}</b> ms
        </span>
        <span>
          {distance === 'correlation' ? 'minimum' : 'peak'} ÷ baseline{' '}
          <b>{distance === 'crossnobis' ? 'undefined (the baseline is ≈ 0)' : fmt(view.peak.v / view.base, 3)}</b>
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE N170 task, 37 participants. F faces, C cars, SF scrambled faces, SC scrambled cars. Each participant’s artifact-free trials
        were averaged per category, separately for the first and second showing of each image (the two folds), on 28 scalp channels (the authors’
        average reference and ICA correction, 40 Hz low-pass, 128 Hz). Correlation, Euclidean and Mahalanobis distances use the average of both folds; Mahalanobis and crossnobis
        whiten the patterns with the participant’s noise covariance (Ledoit–Wolf, from single-trial residuals); crossnobis multiplies the difference
        in fold 1 by the difference in fold 2. Squared distances are divided by the number of channels, as in rsatoolbox. Grey: the baseline, where
        the categories cannot differ.
      </p>
      {code}
    </div>
  );
}
