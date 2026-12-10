/**
 * Real data: two-stage (LIMO-style) single-trial regression on the ERP CORE P3 trials at Pz.
 * First level: one OLS per participant and time point on condition, response time and their
 * interaction. Second level: mean or 20% trimmed mean of each coefficient across participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { groupMean, groupTrimmed, olsMany } from '../../../lib/dsp/mixedModel';
import { MODEL_TERMS, stDesign, stSubjects, type StModel } from './stData';
import { BandPlot } from './stPlots';
import { WrapSeg } from './glmShared';
import { twoStageCode } from './code/singleTrialModels';

const MODELS: { value: StModel; label: string }[] = [
  { value: 'cond', label: 'condition' },
  { value: 'cond+rt', label: 'condition + RT' },
  { value: 'cond*rt', label: 'condition × RT' },
];

export default function STTwoStage() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [model, setModel] = useState<StModel>('cond*rt');
  const [term, setTerm] = useState(2);
  const [trimmed, setTrimmed] = useState(false);
  const terms = MODEL_TERMS[model];
  const k = Math.min(term, terms.length - 1);

  const subs = useMemo(() => (data ? stSubjects(data) : null), [data]);
  // betas[participant][time][predictor]
  const betas = useMemo(() => {
    if (!subs) return null;
    return subs.map((s) => {
      const { X, p } = stDesign(s, model);
      return olsMany(X, s.trials, p);
    });
  }, [subs, model]);

  const view = useMemo(() => {
    if (!data || !subs || !betas) return null;
    const nT = data.times.length;
    const est = new Float64Array(nT);
    const lo = new Float64Array(nT);
    const hi = new Float64Array(nT);
    const tv = new Float64Array(nT);
    let df = 0;
    for (let t = 0; t < nT; t++) {
      const b = betas.map((B) => B[t][k]);
      const g = trimmed ? groupTrimmed(b, 0.2) : groupMean(b);
      est[t] = g.estimate;
      lo[t] = g.ci[0];
      hi[t] = g.ci[1];
      tv[t] = g.t;
      df = g.df;
    }
    let peak = 0;
    for (let t = 1; t < nT; t++) if (Math.abs(tv[t]) > Math.abs(tv[peak])) peak = t;
    const faint = betas.map((B) => Float64Array.from(B, (row) => row[k]));
    const nTrials = subs.map((s) => s.cond.length);
    return { est, lo, hi, tv, df, peak, faint, nTrials };
  }, [data, subs, betas, k, trimmed]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<StModel> label="First-level model" options={MODELS} value={model} onChange={setModel} />
      <WrapSeg<string>
        label="Coefficient shown"
        options={terms.map((t, i) => ({ value: String(i), label: t }))}
        value={String(k)}
        onChange={(v) => setTerm(Number(v))}
      />
      <WrapSeg<'mean' | 'trim'>
        label="Second level"
        options={[
          { value: 'mean', label: 'mean' },
          { value: 'trim', label: '20% trimmed mean' },
        ]}
        value={trimmed ? 'trim' : 'mean'}
        onChange={(v) => setTrimmed(v === 'trim')}
      />
    </div>
  );
  const code = (
    <CodeBlock
      title="MNE-Python equivalent (all participants)"
      code={twoStageCode({ subjects: subs ? subs.map((s) => s.subject) : [1], model, term: k, termName: terms[k], trimmed })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!view || !data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );
  const tMs = Array.from(data.times, (t) => t * 1000);
  const C = 'var(--accent)';
  const unit = k === 0 ? 'µV' : k === 1 ? 'µV (rare − frequent)' : k === 2 ? 'µV per 100 ms' : 'µV per 100 ms (rare − frequent)';
  const yd: [number, number] = k === 0 ? [-6, 22] : k === 1 ? [-8, 22] : [-12, 12];
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        ‘{terms[k]}’ coefficient at Pz over time: {view.faint.length} participants (thin) and the group {trimmed ? '20% trimmed mean' : 'mean'} with its 95% CI
      </div>
      <BandPlot
        x={tMs}
        faint={view.faint}
        bands={[{ lo: view.lo, hi: view.hi, color: C }]}
        series={[{ y: view.est, color: C, width: 2.2 }]}
        yDomain={yd}
        zero
        vlines={[{ x: 0 }]}
        xLabel="Time from the letter (ms)"
        yLabel={unit}
        height={260}
        label={`Group ${terms[k]} coefficient over time`}
      />
      <div className="demo-readout">
        <span>
          largest |t|: t({view.df}) = <b>{fmt(view.tv[view.peak], 3)}</b> at <b>{Math.round(tMs[view.peak])}</b> ms, estimate <b>{fmt(view.est[view.peak], 3)}</b> [
          {fmt(view.lo[view.peak], 3)}, {fmt(view.hi[view.peak], 3)}]
        </span>
        <span>
          at that time, <b>{view.faint.filter((f) => Math.sign(f[view.peak]) === Math.sign(view.est[view.peak])).length}</b> of {view.faint.length} participants have a
          coefficient of the same sign; trials per participant: {Math.min(...view.nTrials)} to {Math.max(...view.nTrials)}
        </span>
      </div>
      <p className="demo-note">
        Each participant’s artifact-free trials with a response inside the epoch (rare letters and frequent letters together) enter one regression per
        time point. Condition is coded +0.5 / −0.5, so its coefficient is the rare − frequent difference; RT is centred within each participant and
        condition and expressed per 100 ms, so the intercept and condition coefficients stay those of a typical trial. The band is a 95% confidence
        interval at each time point separately, not corrected for testing 128 time points.
      </p>
      {code}
    </div>
  );
}
