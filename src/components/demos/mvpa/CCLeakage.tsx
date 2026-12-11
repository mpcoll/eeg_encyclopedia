/**
 * Simulated pure noise: how leaky pipelines produce above-chance decoding. For each scenario, many
 * simulated experiments are analysed twice, with the leaky and with the correct pipeline, and the
 * distributions of the reported scores are compared with chance and with the binomial threshold.
 */
import { useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg, Legend } from '../glm/glmShared';
import { binomialChanceLevel, fitScaler, makeLda, rocAuc, stratifiedKFold, balancedAccuracy, accuracy, type Fold } from '../../../lib/dsp/decoding';
import { crossValDecisions, crossValScoreAny, fromLinear, type AnyClassifier } from '../../../lib/dsp/classifiers';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Distributions, Progress, mean, noiseMatrix, quantile, useSliced } from './ccShared';
import { leakageCode } from './code/compareClassifiers';

export type LeakKey = 'select' | 'scale' | 'blocked' | 'peak' | 'tune' | 'imbalance';
export const LEAKS: { value: LeakKey; label: string; leaky: string; correct: string }[] = [
  { value: 'select', label: 'Feature selection', leaky: 'select the 10 best of 500 features on all trials, then cross-validate', correct: 'select inside each training fold' },
  { value: 'scale', label: 'Standardization', leaky: 'standardize with the mean and SD of all trials, then cross-validate', correct: 'standardize inside each training fold' },
  { value: 'blocked', label: 'Blocked design', leaky: 'shuffled 5-fold CV of trials recorded in blocks, with slow drift', correct: 'leave blocks out (5 folds of whole blocks)' },
  { value: 'peak', label: 'Peak time point', leaky: 'report the best of 40 time points', correct: 'report the time point chosen in advance' },
  { value: 'tune', label: 'Hyperparameter', leaky: 'report the best CV score over 6 shrinkage values', correct: 'nested CV: choose inside, score outside' },
  { value: 'imbalance', label: 'Class imbalance', leaky: 'accuracy with 80% of trials in one class', correct: 'balanced accuracy on the same predictions' },
];
export const LEAK_EXPERIMENTS = 100;
const SHRINK_GRID = [0.001, 0.01, 0.1, 0.3, 0.6, 0.9];

function labels(n: number, frac1 = 0.5): number[] {
  const n1 = Math.round(n * frac1);
  return Array.from({ length: n }, (_, i) => (i < n - n1 ? 0 : 1));
}

/** Columns with the largest |t| between the classes (Welch-free: pooled variance), indices of rows given. */
function topFeatures(X: ArrayLike<number>[], y: ArrayLike<number>, rows: number[], k: number): number[] {
  const p = X[0].length;
  const t = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    const s = [0, 0];
    const ss = [0, 0];
    const c = [0, 0];
    for (const i of rows) {
      const g = y[i] ? 1 : 0;
      s[g] += X[i][j];
      ss[g] += X[i][j] ** 2;
      c[g]++;
    }
    const m = [s[0] / c[0], s[1] / c[1]];
    const v = (ss[0] - c[0] * m[0] ** 2 + ss[1] - c[1] * m[1] ** 2) / (c[0] + c[1] - 2);
    t[j] = Math.abs(m[1] - m[0]) / Math.sqrt(v * (1 / c[0] + 1 / c[1]));
  }
  return Array.from({ length: p }, (_, j) => j)
    .sort((a, b) => t[b] - t[a])
    .slice(0, k);
}

const pick = (x: ArrayLike<number>, cols: number[]) => Float64Array.from(cols, (j) => x[j]);

/** One experiment: [leaky score, correct score] (and AUC for the imbalance case). */
export function runLeak(key: LeakKey, n: number, e: number): number[] {
  const seed = 50000 + 1000 * ['select', 'scale', 'blocked', 'peak', 'tune', 'imbalance'].indexOf(key) + e;
  const lda = makeLda();
  const clf = fromLinear(lda);
  if (key === 'select') {
    const y = labels(n);
    const X = noiseMatrix(n, 500, seed);
    const folds = stratifiedKFold(y, 5, { shuffle: true, seed: e });
    const all = Array.from({ length: n }, (_, i) => i);
    const cols = topFeatures(X, y, all, 10);
    const leaky = mean(crossValScoreAny(X.map((x) => pick(x, cols)), y, clf, folds, 'accuracy'));
    const inside: AnyClassifier = (Xtr, ytr) => {
      const c = topFeatures(Xtr, ytr, Array.from({ length: Xtr.length }, (_, i) => i), 10);
      const f = clf(
        Xtr.map((x) => pick(x, c)),
        ytr,
      );
      return (x) => f(pick(x, c));
    };
    return [leaky, mean(crossValScoreAny(X, y, inside, folds, 'accuracy'))];
  }
  if (key === 'scale') {
    const y = labels(n);
    const g = gaussian(rng(seed + 7));
    const offs = Array.from({ length: 20 }, () => 5 * g());
    const scl = Array.from({ length: 20 }, () => Math.exp(g()));
    const X = noiseMatrix(n, 20, seed).map((x) => x.map((v, j) => offs[j] + scl[j] * v));
    const folds = stratifiedKFold(y, 5, { shuffle: true, seed: e });
    const { mean: mu, scale } = fitScaler(X);
    const Z = X.map((x) => x.map((v, j) => (v - mu[j]) / scale[j]));
    const leaky = mean(crossValScoreAny(Z, y, clf, folds, 'accuracy'));
    const inside: AnyClassifier = (Xtr, ytr) => {
      const s = fitScaler(Xtr);
      const z = (x: ArrayLike<number>) => Float64Array.from(x, (v, j) => (v - s.mean[j]) / s.scale[j]);
      const f = clf(Xtr.map(z), ytr);
      return (x) => f(z(x));
    };
    return [leaky, mean(crossValScoreAny(X, y, inside, folds, 'accuracy'))];
  }
  if (key === 'blocked') {
    // 10 blocks of n/10 trials, alternating classes; each feature drifts slowly (AR(1), ρ = 0.95) plus white noise
    const nb = 10;
    const per = Math.floor(n / nb);
    const N = per * nb;
    const y = Array.from({ length: N }, (_, i) => Math.floor(i / per) % 2);
    const g = gaussian(rng(seed));
    const p = 20;
    const drift = new Float64Array(p).map(() => g());
    const X = Array.from({ length: N }, () => {
      for (let j = 0; j < p; j++) drift[j] = 0.95 * drift[j] + Math.sqrt(1 - 0.95 ** 2) * g();
      return Float64Array.from(drift, (d) => d + 0.5 * g());
    });
    const shuffled = stratifiedKFold(y, 5, { shuffle: true, seed: e });
    const blocked: Fold[] = Array.from({ length: 5 }, (_, f) => {
      const test: number[] = [];
      const train: number[] = [];
      for (let i = 0; i < N; i++) (Math.floor(Math.floor(i / per) / 2) === f ? test : train).push(i);
      return { train, test };
    });
    return [mean(crossValScoreAny(X, y, clf, shuffled, 'accuracy')), mean(crossValScoreAny(X, y, clf, blocked, 'accuracy'))];
  }
  if (key === 'peak') {
    // 40 time points, 10 channels, noise smoothed over time (AR(1), ρ = 0.8)
    const T = 40;
    const p = 10;
    const y = labels(n);
    const g = gaussian(rng(seed));
    const data = Array.from({ length: n }, () => {
      const prev = new Float64Array(p).map(() => g());
      return Array.from({ length: T }, () => {
        for (let j = 0; j < p; j++) prev[j] = 0.8 * prev[j] + 0.6 * g();
        return Float64Array.from(prev);
      });
    });
    const folds = stratifiedKFold(y, 5, { shuffle: true, seed: e });
    const scores = Array.from({ length: T }, (_, t) =>
      mean(
        crossValScoreAny(
          data.map((tr) => tr[t]),
          y,
          clf,
          folds,
          'accuracy',
        ),
      ),
    );
    return [Math.max(...scores), scores[20]];
  }
  if (key === 'tune') {
    const y = labels(n);
    const X = noiseMatrix(n, 40, seed);
    const folds = stratifiedKFold(y, 5, { shuffle: true, seed: e });
    const cvFor = (s: number, Xs: ArrayLike<number>[], ys: ArrayLike<number>, f: Fold[]) => mean(crossValScoreAny(Xs, ys, fromLinear(makeLda({ shrinkage: s })), f, 'accuracy'));
    const leaky = Math.max(...SHRINK_GRID.map((s) => cvFor(s, X, y, folds)));
    const nested: AnyClassifier = (Xtr, ytr) => {
      const inner = stratifiedKFold(ytr, 4, { shuffle: true, seed: e + 17 });
      let best = SHRINK_GRID[0];
      let bestScore = -1;
      for (const s of SHRINK_GRID) {
        const sc = cvFor(s, Xtr, ytr, inner);
        if (sc > bestScore) {
          bestScore = sc;
          best = s;
        }
      }
      return fromLinear(makeLda({ shrinkage: best }))(Xtr, ytr);
    };
    return [leaky, mean(crossValScoreAny(X, y, nested, folds, 'accuracy'))];
  }
  // imbalance: 80% class 0, LDA with class priors, pooled cross-validated decisions
  const y = labels(n, 0.2);
  const X = noiseMatrix(n, 20, seed);
  const folds = stratifiedKFold(y, 5, { shuffle: true, seed: e });
  const d = crossValDecisions(X, y, clf, folds);
  return [accuracy(y, d), balancedAccuracy(y, d), rocAuc(y, d)];
}

export default function CCLeakage() {
  const [key, setKey] = useState<LeakKey>('select');
  const [n, setN] = useState(80);
  const [res, progress] = useSliced(
    function* () {
      const out: number[][] = [];
      for (let e = 0; e < LEAK_EXPERIMENTS; e++) {
        out.push(runLeak(key, n, e));
        yield (e + 1) / LEAK_EXPERIMENTS;
      }
      return out;
    },
    [key, n],
  );
  const info = LEAKS.find((l) => l.value === key)!;
  const nEff = key === 'blocked' ? Math.floor(n / 10) * 10 : n;
  const thr = binomialChanceLevel(nEff);
  const controls = (
    <div className="demo-controls">
      <WrapSeg<LeakKey> label="Leak" options={LEAKS.map((l) => ({ value: l.value, label: l.label }))} value={key} onChange={setKey} />
      <Slider label="Trials per experiment" value={n} min={40} max={200} step={20} onChange={setN} />
    </div>
  );
  if (!res)
    return (
      <div>
        {controls}
        <Progress value={progress} label={`Analysing ${LEAK_EXPERIMENTS} pure-noise experiments twice…`} />
      </div>
    );
  const leaky = res.map((r) => r[0]);
  const correct = res.map((r) => r[1]);
  const sig = (v: number[]) => v.filter((x) => x > thr).length / v.length;
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Reported score in {LEAK_EXPERIMENTS} experiments on pure noise ({nEff} trials each)
      </div>
      <Distributions
        sets={[
          { values: leaky, color: 'var(--c-pitfall)' },
          { values: correct, color: 'var(--accent)' },
        ]}
        domain={[0.2, 1]}
        bins={40}
        xLabel={key === 'imbalance' ? 'accuracy (orange) or balanced accuracy (blue)' : 'cross-validated accuracy'}
        vlines={[
          { x: 0.5, label: 'chance' },
          { x: thr, label: 'p < .05', color: 'var(--c-decide)' },
        ]}
      />
      <Legend
        items={[
          { label: `leaky: ${info.leaky}`, color: 'var(--c-pitfall)' },
          { label: `correct: ${info.correct}`, color: 'var(--accent)' },
        ]}
      />
      <div className="demo-readout">
        <span>
          leaky: mean <b>{fmt(mean(leaky) * 100, 3)}%</b>, 95th percentile <b>{fmt(quantile(leaky, 0.95) * 100, 3)}%</b>, above the binomial threshold ({fmt(thr * 100, 3)}%) in{' '}
          <b>{Math.round(sig(leaky) * 100)}%</b> of experiments
        </span>
        <span>
          correct: mean <b>{fmt(mean(correct) * 100, 3)}%</b>, 95th percentile <b>{fmt(quantile(correct, 0.95) * 100, 3)}%</b>, above the threshold in <b>{Math.round(sig(correct) * 100)}%</b>
        </span>
        {key === 'imbalance' ? (
          <span>
            ROC AUC of the same predictions: mean <b>{fmt(mean(res.map((r) => r[2])), 3)}</b>
          </span>
        ) : null}
        <span>
          first experiment (the code panel): leaky <b>{res[0][0].toFixed(3)}</b>, correct <b>{res[0][1].toFixed(3)}</b>
          {key === 'imbalance' ? (
            <>
              , ROC AUC <b>{res[0][2].toFixed(3)}</b>
            </>
          ) : null}
        </span>
      </div>
      <p className="demo-note">
        Simulated data with no information about the class: every feature is Gaussian noise (shrinkage LDA, stratified 5-fold cross-validation unless
        stated). Feature selection: 500 features, the 10 with the largest t between the classes. Standardization: 20 features with different offsets and
        scales. Blocked design: 10 alternating blocks, 20 features that drift slowly over trials (AR(1), ρ = 0.95, SD 1) plus white noise (SD 0.5). Peak time point: 40
        time points of 10 channels, noise smoothed over time (AR(1), ρ = 0.8). Hyperparameter: 40 features, shrinkage chosen from{' '}
        {SHRINK_GRID.join(', ')} (inner 4-fold). Class imbalance: 20 features, 80% of trials in one class, LDA with class priors. The binomial
        threshold is the accuracy a single experiment needs for p &lt; .05 against 50% (Combrisson &amp; Jerbi, 2015); it assumes independent test
        trials and no leak.
      </p>
      <CodeBlock title="scikit-learn: the leaky and the correct pipeline on one noise experiment" code={leakageCode(key, n)} />
    </div>
  );
}
