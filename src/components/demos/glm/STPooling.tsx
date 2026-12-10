/**
 * Real data: per-participant response-time slopes of the P3-window amplitude (ERP CORE, Pz), from
 * a subset of each participant's trials. No pooling (one regression per participant), complete
 * pooling (one regression on all trials, ignoring participants) and partial pooling (a linear mixed
 * model with a random intercept and a random RT slope; the slopes are its BLUPs).
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, meanInWindow, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { fitLmm, groupMean, ols } from '../../../lib/dsp/mixedModel';
import { rng } from '../../../lib/dsp/random';
import { stDesign, stLmmGroups, stSplit, type StSubject } from './stData';
import { DotColumns } from './stPlots';
import { Legend, WrapSeg } from './glmShared';
import { poolingCode } from './code/singleTrialModels';

const WIN: [number, number] = [250, 350];
type K = '5' | '10' | '20' | 'all';

function slopeOf(s: StSubject, times: Float64Array): number {
  const { X, p } = stDesign(s, 'cond*rt');
  return ols(X, s.trials.map((x) => meanInWindow(x, times, WIN)), p).beta[2];
}

export default function STPooling() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [k, setK] = useState<K>('10');
  const [seed, setSeed] = useState(1);

  const full = useMemo(() => {
    if (!data) return null;
    const subs = stSplit(data).map((x) => x.sample);
    const slopes = subs.map((s) => slopeOf(s, data.times));
    const order = slopes.map((_, i) => i).sort((a, b) => slopes[a] - slopes[b]);
    return { subs, slopes, order };
  }, [data]);

  const view = useMemo(() => {
    if (!data || !full) return null;
    const split = k === 'all' ? stSplit(data) : stSplit(data, { perCondition: Number(k), rand: rng(1000 + seed) });
    const subs = split.map((x) => x.sample);
    const none = subs.map((s) => slopeOf(s, data.times));
    const fit = fitLmm(stLmmGroups(subs, data.times, WIN, 'cond*rt', 'rt'), 4, 2);
    const partial = fit.blup.map((b) => fit.beta[2] + b[1]);
    // complete pooling: all trials in one regression
    const X: number[] = [];
    const y: number[] = [];
    for (const s of subs) {
      const d = stDesign(s, 'cond*rt');
      X.push(...d.X);
      s.trials.forEach((x) => y.push(meanInWindow(x, data.times, WIN)));
    }
    const pooled = ols(X, y, 4);
    const twoStage = groupMean(none);
    // distance to each participant's estimate from the trials left out of the subset
    let rmsNone = NaN;
    let rmsPartial = NaN;
    if (k !== 'all') {
      let a = 0;
      let b = 0;
      let n = 0;
      split.forEach((x, i) => {
        if (!x.rest) return;
        const ref = slopeOf(x.rest, data.times);
        a += (none[i] - ref) ** 2;
        b += (partial[i] - ref) ** 2;
        n++;
      });
      rmsNone = Math.sqrt(a / n);
      rmsPartial = Math.sqrt(b / n);
    }
    const nTr = subs.map((s) => s.cond.length);
    return { none, partial, fit, pooled, twoStage, rmsNone, rmsPartial, nTr };
  }, [data, full, k, seed]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<K>
        label="Trials per condition and participant"
        options={[
          { value: '5', label: '5' },
          { value: '10', label: '10' },
          { value: '20', label: '20' },
          { value: 'all', label: 'all' },
        ]}
        value={k}
        onChange={setK}
      />
      <div>
        <div className="demo-sub">Subset</div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)} disabled={k === 'all'}>
          Draw other trials
        </button>
      </div>
    </div>
  );
  const code = <CodeBlock title="statsmodels equivalent (all trials, all participants)" code={poolingCode({ subjects: full ? full.subs.map((s) => s.subject) : [1], win: WIN })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!view || !full)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );
  const o = full.order;
  const NP = 'var(--c-pitfall)';
  const PP = 'var(--accent)';
  const CP = 'var(--c-decide)';
  const sd = Math.sqrt(view.fit.D[3]);
  const allV = [...full.slopes, ...view.none, ...view.partial];
  const yDom: [number, number] = [Math.max(-25, Math.min(-12, Math.floor(Math.min(...allV)) - 1)), Math.min(20, Math.max(6, Math.ceil(Math.max(...allV)) + 1))];
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        RT slope of the {WIN[0]}–{WIN[1]} ms amplitude at Pz, one column per participant (sorted by the slope from all their trials)
      </div>
      <DotColumns
        values={[
          { y: o.map((i) => full.slopes[i]), color: 'var(--text-muted)', r: 2 },
          { y: o.map((i) => view.none[i]), color: NP, hollow: true },
          { y: o.map((i) => view.partial[i]), color: PP },
        ]}
        hlines={[
          { y: view.fit.beta[2], color: PP },
          { y: view.pooled.beta[2], color: CP, dashed: true },
        ]}
        yDomain={yDom}
        yLabel="µV per 100 ms"
        xLabel="participants"
        height={280}
        label="Per-participant RT slopes: no pooling, partial pooling and all trials"
      />
      <Legend
        items={[
          { label: 'no pooling (own trials only)', color: NP },
          { label: 'partial pooling (mixed model)', color: PP },
          { label: 'complete pooling', color: CP, dashed: true },
          { label: 'all of the participant’s trials, no pooling', color: 'var(--text-muted)' },
        ]}
      />
      <div className="demo-readout">
        <span>
          group RT slope: two-stage <b>{fmt(view.twoStage.estimate, 3)}</b> (SE {fmt(view.twoStage.se, 2)}), mixed model <b>{fmt(view.fit.beta[2], 3)}</b> (SE{' '}
          {fmt(view.fit.se[2], 2)}), complete pooling <b>{fmt(view.pooled.beta[2], 3)}</b> (naive SE {fmt(view.pooled.se[2], 2)}) µV per 100 ms
        </span>
        <span>
          mixed model: SD of the slopes across participants <b>{fmt(sd, 2)}</b>, residual SD {fmt(Math.sqrt(view.fit.sigma2), 3)} µV;{' '}
          {Math.min(...view.nTr) === Math.max(...view.nTr) ? Math.min(...view.nTr) : `${Math.min(...view.nTr)} to ${Math.max(...view.nTr)}`} trials per participant
        </span>
        {k !== 'all' && (
          <span>
            distance to the slope from each participant’s left-out trials (RMS): no pooling <b>{fmt(view.rmsNone, 2)}</b>, partial pooling{' '}
            <b>{fmt(view.rmsPartial, 2)}</b>
          </span>
        )}
      </div>
      <p className="demo-note">
        Every model is amplitude ~ condition × RT, with RT centred within participant and condition, so the RT slope is the average of the rare and
        frequent slopes whatever the mix of trials. The mixed model (REML) adds a random intercept and
        a random RT slope per participant and pulls each participant’s slope towards the group slope, more so when that participant has few trials or
        the slopes vary little across participants. The left-out trials (with 5–20 per condition, the remaining frequent trials and, for most
        participants, rare ones) give an independent estimate to compare with; with fewer than two left-out rare trials a participant is skipped.
      </p>
      {code}
    </div>
  );
}
