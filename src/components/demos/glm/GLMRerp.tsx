/**
 * Real data: regression ERPs on the ERP CORE P3 single trials at Pz. Dummy coding reproduces the
 * averages; treatment and effect coding re-express them; a centred RT predictor adds a slope
 * waveform. First level per participant, second level (t across participants).
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { LinePlot, Slider, fmt, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { row, type Coding } from '../../../lib/dsp/glm';
import { conditionAverages, groupFit, terciles, type Model } from './glmData';
import { DesignImage, Legend, WrapSeg, peakIn } from './glmShared';
import { rerpCode } from './code/glm';

type View = 'betas' | 't' | 'check';

export default function GLMRerp() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [model, setModel] = useState<Model>('cond');
  const [coding, setCoding] = useState<Coding>('dummy');
  const [who, setWho] = useState(0); // 0 = all participants (second level), k = participant k
  const [view, setView] = useState<View>('betas');

  const g = useMemo(() => (data ? groupFit(data, model, coding) : null), [data, model, coding]);
  const tc = useMemo(() => (g && view === 'check' ? terciles(g) : null), [g, view]);

  const res = useMemo(() => {
    if (!g || !data) return null;
    const T = data.times.length;
    const tMs = Array.from(data.times, (t) => t * 1000);
    const one = who > 0 ? who - 1 : 0;
    const series = g.names.map((_, j) => (who === 0 ? g.second[j].mean : row(g.fits[one].beta, j, T)));
    const tvals = g.names.map((_, j) => (who === 0 ? g.second[j].t : row(g.fits[one].t, j, T)));
    // regression = averaging check (dummy coding)
    let maxDiff = NaN;
    if (coding === 'dummy' && model === 'cond') {
      maxDiff = 0;
      g.designs.forEach((d, si) => {
        const av = conditionAverages(d);
        const f = g.fits[si];
        for (let k = 0; k < T; k++) {
          maxDiff = Math.max(maxDiff, Math.abs(f.beta[k] - av.rare[k]), Math.abs(f.beta[T + k] - av.frequent[k]));
        }
      });
    }
    const rtj = g.names.findIndex((n) => n.startsWith('RT'));
    const rtPeaks =
      rtj >= 0
        ? { pos: peakIn(series[rtj], data.times, 0, 0.8, 1), neg: peakIn(series[rtj], data.times, 0, 0.8, -1), t: tvals[rtj] }
        : null;
    return { tMs, series, tvals, maxDiff, rtj, rtPeaks, one, df: who === 0 ? g.designs.length - 1 : g.fits[one].df };
  }, [g, data, who, coding, model]);

  const nSub = data?.subjects.length ?? 34;
  const controls = (
    <div className="demo-controls">
      <WrapSeg<Model>
        label="Model"
        options={[
          { value: 'cond', label: 'Condition' },
          { value: 'cond+rt', label: 'Condition + RT' },
          { value: 'cond*rt', label: 'Condition × RT' },
        ]}
        value={model}
        onChange={setModel}
      />
      <WrapSeg<Coding>
        label="Coding of the condition"
        options={[
          { value: 'dummy', label: 'Dummy (cell means)' },
          { value: 'treatment', label: 'Treatment' },
          { value: 'effect', label: 'Effect (±1)' },
        ]}
        value={coding}
        onChange={setCoding}
      />
      <Slider
        label={who === 0 ? `Participants: all ${nSub} (second level)` : `Participant: ${data?.subjects[who - 1].subject ?? who} (first level)`}
        value={who}
        min={0}
        max={nSub}
        step={1}
        onChange={setWho}
      />
      <WrapSeg<View>
        label="Show"
        options={[
          { value: 'betas', label: 'Beta waveforms' },
          { value: 't', label: 't-values' },
          { value: 'check', label: 'Model check (RT terciles)' },
        ]}
        value={view}
        onChange={setView}
      />
    </div>
  );
  const code = <CodeBlock title="MNE-Python: the same regression for every participant, then a t-test across participants" code={rerpCode({ subjects: data ? data.subjects.map((s) => s.subject) : [1], model, coding })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!g || !res || !data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );
  const d = g.designs[res.one];
  const colors = g.names.map((_, j) => seriesColors[j % seriesColors.length]);
  let plot: ReactNode;
  if (view === 'check') {
    const cols = ['var(--accent)', 'var(--c-decide)', 'var(--c-pitfall)'];
    plot = (
      <>
        <div className="demo-panel-title">Rare trials split by RT tercile: averages (solid) and the model’s predictions (dashed), mean of {nSub} participants</div>
        <LinePlot
          x={res.tMs}
          height={240}
          xLabel="Time from the stimulus (ms)"
          yLabel="µV at Pz"
          vlines={[{ x: 0 }]}
          series={[0, 1, 2].flatMap((b) => [
            { y: Array.from(tc!.observed[b]), color: cols[b] },
            { y: Array.from(tc!.predicted[b]), color: cols[b], dashed: true },
          ])}
        />
        <Legend items={[0, 1, 2].map((b) => ({ label: `${['fast', 'middle', 'slow'][b]} third (mean RT ${Math.round(tc!.meanRt[b])} ms)`, color: cols[b] }))} />
      </>
    );
  } else {
    const ys = view === 'betas' ? res.series : res.tvals;
    plot = (
      <>
        <div className="demo-panel-title">
          {view === 'betas' ? 'Beta waveforms' : 't-values'} at Pz,{' '}
          {who === 0 ? `mean of ${nSub} participants${view === 't' ? ' (t across participants)' : ''}` : `participant ${data.subjects[who - 1].subject} (${d.n} trials)`}
        </div>
        <LinePlot
          x={res.tMs}
          height={240}
          xLabel="Time from the stimulus (ms)"
          yLabel={view === 'betas' ? 'µV (slopes: µV per 100 ms)' : 't'}
          vlines={[{ x: 0 }]}
          series={ys.map((y, j) => ({ y: Array.from(y), color: colors[j] }))}
        />
        <Legend items={g.names.map((nm, j) => ({ label: nm, color: colors[j] }))} />
      </>
    );
  }
  return (
    <div>
      {controls}
      <div style={{ marginTop: '0.8rem', display: 'flex', flexWrap: 'wrap', gap: '0.8rem 1.2rem' }}>
        <div style={{ flex: '1 1 180px', minWidth: 0, maxWidth: '300px' }}>
          <div className="demo-panel-title">Design matrix, participant {data.subjects[res.one].subject}</div>
          <DesignImage X={d.X} n={d.n} p={d.p} names={d.names} />
        </div>
        <div style={{ flex: '2.2 1 300px', minWidth: 0 }}>{plot}</div>
      </div>
      <div className="demo-readout">
        {coding === 'dummy' && model === 'cond' ? (
          <span>
            largest difference between the betas and the condition averages, all participants and time points: <b>{res.maxDiff.toExponential(1)}</b> µV
          </span>
        ) : null}
        {res.rtPeaks ? (
          <span>
            RT slope{who === 0 ? ' (mean)' : ''}: <b>{fmt(res.rtPeaks.neg.value, 2)}</b> µV per 100 ms at <b>{Math.round(res.rtPeaks.neg.time * 1000)}</b> ms, <b>+{fmt(res.rtPeaks.pos.value, 2)}</b> at{' '}
            <b>{Math.round(res.rtPeaks.pos.time * 1000)}</b> ms
          </span>
        ) : null}
        <span>
          {who === 0 ? `${g.designs.reduce((s, x) => s + x.n, 0)} trials from ${nSub} participants` : `${d.n} trials, ${d.p} predictors, df = ${res.df}`}
        </span>
      </div>
      <p className="demo-note">
        Each participant’s artifact-free rare and frequent trials with a response inside the epoch (the ERP CORE authors’ processed epochs at Pz, 128 Hz).
        RT is centred on each participant’s mean and expressed per 100 ms, so in the Condition + RT model the condition betas are the ERPs at that
        participant’s mean RT. The second level is the mean of the first-level betas and a one-sample t-test across participants. The design-matrix
        image scales each column to its largest absolute value (orange positive, blue negative); rows are trials, rare first.
      </p>
      {code}
    </div>
  );
}
