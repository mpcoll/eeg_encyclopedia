/**
 * Real data: six classifiers on the same ERP CORE N170 decoding problem (faces vs cars, one
 * participant), as a function of the number of training trials and of the number of features.
 * Each point: random subsamples of trials, stratified 5-fold cross-validation, averaged.
 */
import { useEffect, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg, Legend } from '../glm/glmShared';
import { loadN170Live, type N170Live } from '../../../lib/data/mvDecoding';
import { stratifiedKFold } from '../../../lib/dsp/decoding';
import { crossValScoreAny } from '../../../lib/dsp/classifiers';
import { BandPlot } from './rsaPlots';
import { CLASSIFIERS, Progress, mean, subsample, useSliced } from './ccShared';
import { arenaCode } from './code/compareClassifiers';

export type FeatKey = '8' | '16' | '28' | '84';
export const FEATURE_SETS: { value: FeatKey; label: string }[] = [
  { value: '8', label: '8 channels' },
  { value: '16', label: '16 channels' },
  { value: '28', label: '28 channels' },
  { value: '84', label: '28 channels × 3 times' },
];
/** Occipitotemporal and parietal channels first (where the N170 is), then the rest. */
export const CH8 = ['P7', 'P8', 'PO7', 'PO8', 'O1', 'O2', 'P3', 'P4'];
export const CH16 = [...CH8, 'PO3', 'PO4', 'Oz', 'Pz', 'C5', 'C6', 'CPz', 'Cz'];
export const ARENA_TIMES_MS = [140, 160, 180];
export const ARENA_NPER = [10, 15, 20, 30, 40, 50, 60];
export const ARENA_REPEATS = 6;

/** Feature rows for one participant: chosen channels at 160 ms, or at 140, 160 and 180 ms. */
export function arenaFeatures(d: N170Live, s: number, feat: FeatKey): Float64Array[] {
  const sub = d.subjects[s];
  const ep = sub.ep;
  const norm = (c: string) => c.toUpperCase();
  const names = feat === '8' ? CH8 : feat === '16' ? CH16 : d.channels;
  const chIdx = names.map((c) => d.channels.findIndex((x) => norm(x) === norm(c)));
  if (chIdx.some((i) => i < 0)) throw new Error('channel missing');
  const near = (ms: number) => d.timesMs.reduce((b, t, i) => (Math.abs(t - ms) < Math.abs(d.timesMs[b] - ms) ? i : b), 0);
  const tIdx = feat === '84' ? ARENA_TIMES_MS.map(near) : [near(160)];
  return Array.from({ length: ep.nTrials }, (_, i) => {
    const row = new Float64Array(chIdx.length * tIdx.length);
    let k = 0;
    for (const t of tIdx) for (const c of chIdx) row[k++] = ep.data[(i * ep.nChan + c) * ep.nTimes + t];
    return row;
  });
}

export default function CCArena() {
  const [data, setData] = useState<N170Live | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadN170Live().then(setData, (e) => setError(String(e)));
  }, []);
  const [who, setWho] = useState('0');
  const [feat, setFeat] = useState<FeatKey>('28');
  const [scoring, setScoring] = useState<'accuracy' | 'roc_auc'>('accuracy');

  const [res, progress] = useSliced(
    function* () {
      if (!data) return null;
      const s = Number(who);
      const X = arenaFeatures(data, s, feat);
      const y = data.subjects[s].y;
      const nMax = Math.min(y.reduce((a, v) => a + v, 0), y.length - y.reduce((a, v) => a + v, 0));
      const nPers = [...ARENA_NPER.filter((n) => n < nMax), nMax];
      const scores = CLASSIFIERS.map(() => new Float64Array(nPers.length));
      const total = nPers.length * ARENA_REPEATS;
      let done = 0;
      for (let a = 0; a < nPers.length; a++) {
        for (let r = 0; r < ARENA_REPEATS; r++) {
          const idx = subsample(y, nPers[a], 1000 * r + nPers[a]);
          const Xs = idx.map((i) => X[i]);
          const ys = idx.map((i) => y[i]);
          const folds = stratifiedKFold(ys, 5, { shuffle: true, seed: r });
          CLASSIFIERS.forEach((c, k) => {
            scores[k][a] += mean(crossValScoreAny(Xs, ys, c.make(), folds, scoring)) / ARENA_REPEATS;
          });
          done++;
          yield done / total;
        }
      }
      return { nPers, scores, p: X[0].length, nMax };
    },
    [data, who, feat, scoring],
  );

  const controls = (
    <div className="demo-controls">
      <WrapSeg<string>
        label="Participant"
        options={(data?.subjects ?? []).map((s, i) => ({ value: String(i), label: `#${s.subject}` }))}
        value={who}
        onChange={setWho}
      />
      <WrapSeg<FeatKey> label="Features" options={FEATURE_SETS} value={feat} onChange={setFeat} />
      <WrapSeg<'accuracy' | 'roc_auc'>
        label="Score"
        options={[
          { value: 'accuracy', label: 'Accuracy' },
          { value: 'roc_auc', label: 'ROC AUC' },
        ]}
        value={scoring}
        onChange={setScoring}
      />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data) return <p className="demo-readout">Loading the ERP CORE N170 trials…</p>;
  const subject = data.subjects[Number(who)].subject;
  return (
    <div>
      {controls}
      {!res ? (
        <Progress value={progress} label="Cross-validating 6 classifiers on every subsample…" />
      ) : (
        <>
          <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
            Faces vs cars, participant {subject}, {res.p} features: cross-validated {scoring === 'accuracy' ? 'accuracy' : 'AUC'} against the number of trials per class
          </div>
          <BandPlot
            x={res.nPers}
            height={280}
            xLabel="Trials per class (training + test, 5-fold)"
            yLabel={scoring === 'accuracy' ? 'accuracy' : 'ROC AUC'}
            yDomain={[0.45, 1]}
            vlines={[]}
            series={[{ y: res.nPers.map(() => 0.5), color: 'var(--text-muted)', dashed: true, width: 1 }, ...CLASSIFIERS.map((c, k) => ({ y: res.scores[k], color: c.color }))]}
          />
          <Legend items={CLASSIFIERS.map((c) => ({ label: c.label, color: c.color }))} />
          <div className="demo-readout">
            {CLASSIFIERS.map((c, k) => (
              <span key={c.key}>
                {c.label}: <b>{fmt(res.scores[k][0], 2)}</b> with {res.nPers[0]} trials per class, <b>{fmt(res.scores[k][res.nPers.length - 1], 2)}</b> with {res.nMax}
              </span>
            ))}
          </div>
        </>
      )}
      <p className="demo-note">
        Real data: ERP CORE N170 task, non-flagged trials of faces and cars from one participant (the decoding page’s data: 28 channels, 50 Hz,
        baseline −200 to 0 ms). Features: the voltage at 160 ms on 8 occipitotemporal and parietal channels, 16 channels or all 28, or all 28 at
        140, 160 and 180 ms (84 features). Each point averages {ARENA_REPEATS} random subsamples of that many trials per class, each scored by
        stratified 5-fold cross-validation. The first four classifiers see standardized features (StandardScaler fitted on the training folds); naive
        Bayes and the correlation classifier see µV. The dashed line is chance. Plain LDA uses the pseudo-inverse of the covariance; when that
        covariance is singular or nearly so (about as many features as training trials, or more) its results depend on the numerical cutoff, and scikit-learn’s
        can differ from the browser’s there.
      </p>
      <CodeBlock title="scikit-learn: the same comparison for this participant and feature set" code={arenaCode({ subject, feat, scoring })} />
    </div>
  );
}
