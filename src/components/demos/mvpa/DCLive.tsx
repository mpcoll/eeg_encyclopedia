/**
 * Real data, decoded in the browser: one ERP CORE participant's faces vs cars trials (28 channels,
 * 50 Hz), a classifier at every time point, cross-validated. Options show what the choices do:
 * classifier, score, folds (or none), pseudo-trials, and a label-permutation null.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Checkbox, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import {
  binomialChanceLevel,
  makeLda,
  makeLogistic,
  meanRows,
  permutedLabels,
  slidingScoresByFold,
  slidingScoresPseudo,
  stratifiedKFold,
  withScaler,
  type Classifier,
  type Fold,
} from '../../../lib/dsp/decoding';
import { loadN170Live, type N170Live } from '../../../lib/data/mvDecoding';
import { CurvePlot, Legend, WrapSeg, useChunkedRun } from './mvShared';
import { liveCode, type ClfKey, type CvKey, type ScoringKey } from './code/decoding';

const N_PERM = 100;

export function makeClf(k: ClfKey): Classifier {
  if (k === 'logreg') return withScaler(makeLogistic({ alpha: 1 }));
  return withScaler(makeLda({ shrinkage: k === 'lda' ? 'auto' : null }));
}

export default function DCLive() {
  const [data, setData] = useState<N170Live | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadN170Live().then(setData, (e) => setError(String(e)));
  }, []);
  const [who, setWho] = useState('0');
  const [clfKey, setClf] = useState<ClfKey>('lda');
  const [cv, setCv] = useState<CvKey>('5');
  const [scoring, setScoring] = useState<ScoringKey>('roc_auc');
  const [pseudo, setPseudo] = useState('1');
  const [perm, setPerm] = useState(false);

  const subj = data?.subjects[Number(who)];
  const size = Number(pseudo);
  const setup = useMemo(() => {
    if (!subj) return null;
    const n = subj.y.length;
    const all = Array.from({ length: n }, (_, i) => i);
    const folds: Fold[] = cv === 'none' ? [{ train: all, test: all }] : stratifiedKFold(subj.y, Number(cv), { shuffle: true, seed: subj.subject });
    const clf = makeClf(clfKey);
    const run = (y: ArrayLike<number>) =>
      meanRows(size > 1 ? slidingScoresPseudo(subj.ep, y, clf, folds, size, scoring, subj.subject) : slidingScoresByFold(subj.ep, y, clf, folds, scoring));
    return { folds, run, n };
  }, [subj, cv, clfKey, scoring, size]);

  const [obs, setObs] = useState<{ score: Float64Array; ms: number } | null>(null);
  useEffect(() => {
    if (!setup || !subj) return;
    setObs(null);
    const id = setTimeout(() => {
      const t0 = performance.now();
      const score = setup.run(subj.y);
      setObs({ score, ms: performance.now() - t0 });
    }, 30);
    return () => clearTimeout(id);
  }, [setup, subj]);

  const nullRef = useRef<Float64Array[]>([]);
  const done = useChunkedRun(
    N_PERM,
    (p) => {
      if (p === 0) nullRef.current = [];
      if (setup && subj) nullRef.current.push(setup.run(permutedLabels(subj.y, 1000 + p)));
    },
    [setup, subj],
    perm && !!setup,
  );

  const nul = useMemo(() => {
    if (!perm || done < N_PERM || nullRef.current.length < N_PERM || !obs) return null;
    const rows = nullRef.current;
    const T = rows[0].length;
    const lo = new Float64Array(T);
    const hi = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      const col = rows.map((r) => r[t]).sort((a, b) => a - b);
      lo[t] = col[Math.floor(0.025 * (N_PERM - 1))];
      hi[t] = col[Math.ceil(0.975 * (N_PERM - 1))];
    }
    const maxes = rows.map((r) => Math.max(...r)).sort((a, b) => a - b);
    const thr = maxes[Math.ceil(0.95 * (N_PERM - 1))];
    const above = Array.from(obs.score, (v) => v > thr);
    return { lo, hi, thr, above };
  }, [perm, done, obs]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg
        label="Participant"
        options={(data?.subjects ?? [{ subject: 36 }, { subject: 39 }]).map((s, i) => ({ value: String(i), label: `${s.subject} (${i === 0 ? 'best' : 'median'})` }))}
        value={who}
        onChange={setWho}
      />
      <WrapSeg<ClfKey>
        label="Classifier (after z-scoring each channel)"
        options={[
          { value: 'lda', label: 'Shrinkage LDA' },
          { value: 'lda0', label: 'LDA, no shrinkage' },
          { value: 'logreg', label: 'Logistic' },
        ]}
        value={clfKey}
        onChange={setClf}
      />
      <WrapSeg<CvKey>
        label="Cross-validation"
        options={[
          { value: '5', label: '5-fold' },
          { value: '10', label: '10-fold' },
          { value: '2', label: '2-fold' },
          { value: 'none', label: 'None (test = train)' },
        ]}
        value={cv}
        onChange={setCv}
      />
      <WrapSeg<ScoringKey>
        label="Score"
        options={[
          { value: 'roc_auc', label: 'ROC AUC' },
          { value: 'accuracy', label: 'Accuracy' },
        ]}
        value={scoring}
        onChange={setScoring}
      />
      <WrapSeg
        label="Pseudo-trials (trials averaged per sample)"
        options={[
          { value: '1', label: 'None' },
          { value: '5', label: '5' },
          { value: '10', label: '10' },
        ]}
        value={pseudo}
        onChange={setPseudo}
      />
      <div>
        <div className="demo-sub">Null distribution</div>
        <Checkbox label={`Shuffle the labels ${N_PERM} times`} checked={perm} onChange={setPerm} />
      </div>
    </div>
  );
  const code = (
    <CodeBlock
      title="MNE-Python: the same decoding (the browser’s folds, pseudo-trials and shuffles, ported)"
      note="The browser’s copy of the trials is stored as 16-bit integers, so scores agree with this code to about four decimals."
      code={liveCode({ subject: subj?.subject ?? 36, clf: clfKey, cv, scoring, pseudo: size, nPerm: perm ? N_PERM : 0 })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !subj || !setup)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
      </div>
    );
  const tMs = data.timesMs;
  const chanceAcc = scoring === 'accuracy' && cv !== 'none' ? binomialChanceLevel(Math.round(setup.n / Math.max(1, size))) : null;
  const peak = obs ? obs.score.reduce((b, v, i) => (v > obs.score[b] ? i : b), 0) : 0;
  const base = obs ? Math.max(...Array.from(obs.score).filter((_, i) => tMs[i] < 0)) : NaN;
  const sigOnset = nul ? nul.above.findIndex((a, i) => a && tMs[i] >= -100) : -1;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">
        Participant {subj.subject}: {subj.y.reduce((s, v) => s + v, 0)} faces and {subj.y.length - subj.y.reduce((s, v) => s + v, 0)} cars trials, 28 channels
        {size > 1 ? `, averaged in groups of ${size}` : ''}
      </div>
      <CurvePlot
        x={tMs}
        yDomain={[0.3, 1]}
        xLabel="Time from the stimulus (ms)"
        yLabel={scoring === 'roc_auc' ? 'ROC AUC' : 'Accuracy'}
        vlines={[{ x: 0 }]}
        hlines={[
          { y: 0.5, label: 'theoretical chance' },
          ...(chanceAcc ? [{ y: chanceAcc, label: `binomial p < .05 (n = ${Math.round(setup.n / Math.max(1, size))})`, color: 'var(--c-math)' }] : []),
          ...(nul ? [{ y: nul.thr, label: 'max-statistic 95%', color: 'var(--c-pitfall)' }] : []),
        ]}
        bands={nul ? [{ lo: nul.lo, hi: nul.hi, color: 'var(--text-muted)', opacity: 0.25 }] : []}
        curves={obs ? [{ y: obs.score, color: 'var(--accent)', width: 2.2 }] : []}
        sig={nul ? [{ mask: nul.above, color: 'var(--c-pitfall)' }] : undefined}
      />
      {nul && (
        <Legend
          items={[
            { label: 'observed', color: 'var(--accent)' },
            { label: 'shuffled labels, pointwise 95%', color: 'var(--text-muted)', band: true },
            { label: 'above the max-statistic threshold', color: 'var(--c-pitfall)' },
          ]}
        />
      )}
      <p className="demo-readout">
        {obs ? (
          <>
            Peak {fmt(obs.score[peak], 2)} at {Math.round(tMs[peak])} ms; best baseline (pre-stimulus) value {fmt(base, 2)}.{' '}
            {cv === 'none' && 'Without cross-validation the classifier is scored on the trials it was fitted to: everything, the baseline included, looks decodable. '}
            {clfKey === 'lda0' && cv !== 'none' && 'Without shrinkage, 28 channels’ covariance is estimated from ~120 training trials; the noisier weights cost accuracy. '}
            {perm && !nul && `Shuffling… ${done}/${N_PERM}. `}
            {nul &&
              (sigOnset >= 0
                ? `Above the permutation threshold from ${Math.round(tMs[sigOnset])} ms (any single time point beyond it is significant at p < .05, corrected over time). `
                : 'Nothing exceeds the permutation threshold. ')}
            <span className="demo-note">Computed in {Math.round(obs.ms)} ms in your browser.</span>
          </>
        ) : (
          'Decoding…'
        )}
      </p>
      {code}
    </div>
  );
}
