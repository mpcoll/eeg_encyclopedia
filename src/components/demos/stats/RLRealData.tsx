/**
 * Real data: ERP CORE N170 single trials at PO8 (37 participants, accepted trials). Mean amplitude
 * 110–150 ms for faces, cars and faces − cars: each participant's score with its SME, the RMS of
 * the SMEs, the reliability they imply, permutation split-half reliability, and split-half
 * reliability against the number of trials.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreTrials, meanInWindow, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { rng } from '../../../lib/dsp/random';
import { mean, permutation, permutationSplitHalf, rms, sd, smeMean, smeReliability, type TrialScores } from '../../../lib/dsp/reliability';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { reliabilityRealCode } from './code/reliability';

/** Accepted trials per condition; Infinity = all (51 is the smallest count any participant has). */
const NS = [6, 10, 20, 30, 40, 50, Infinity];
const CURVE_NS = [6, 8, 10, 14, 20, 28, 40, 50];
/** Each point of the curve averages several random subsamples of trials, each with its own splits. */
const CURVE_SUBSAMPLES = 10;
const N_SPLITS = 200;
const N_SPLITS_CURVE = 20;
const WIN: [number, number] = [110, 150];

type ScoreId = 'faces' | 'cars' | 'diff';
const LABEL: Record<ScoreId, string> = {
  faces: 'Faces',
  cars: 'Cars',
  diff: 'Faces − cars',
};
const COLOR: Record<ScoreId, string> = {
  faces: 'var(--c-pitfall)',
  cars: 'var(--text-muted)',
  diff: 'var(--accent)',
};

interface Loaded {
  ids: number[];
  amps: { faces: number[]; cars: number[] }[];
}

function prepare(d: ErpcoreTrials): Loaded {
  return {
    ids: d.subjects.map((s) => s.subject),
    amps: d.subjects.map((s) => {
      const f = (c: string) => s.trials[c].filter((_, i) => !s.flagged[c][i]).map((x) => meanInWindow(x, d.times, WIN));
      return { faces: f('faces'), cars: f('cars') };
    }),
  };
}

function subsample(x: number[], n: number, rand: () => number): number[] {
  if (!Number.isFinite(n) || n >= x.length) return x;
  return permutation(x.length, rand)
    .slice(0, n)
    .map((i) => x[i]);
}

const trialSets = (amps: { faces: number[]; cars: number[] }[], id: ScoreId): TrialScores[] =>
  amps.map((a) => (id === 'diff' ? { a: a.faces, b: a.cars } : { a: a[id] }));

function analyze(amps: { faces: number[]; cars: number[] }[], rand: () => number) {
  const rows = (['faces', 'cars', 'diff'] as ScoreId[]).map((id) => {
    const scores = amps.map((a) => (id === 'diff' ? mean(a.faces) - mean(a.cars) : mean(a[id])));
    const smes = amps.map((a) => (id === 'diff' ? Math.hypot(smeMean(a.faces), smeMean(a.cars)) : smeMean(a[id])));
    const split = permutationSplitHalf(trialSets(amps, id), N_SPLITS, rand);
    return {
      id,
      scores,
      smes,
      groupMean: mean(scores),
      groupSd: sd(scores),
      rmsSme: rms(smes),
      smeRel: smeReliability(scores, smes),
      split,
    };
  });
  return rows;
}

function caterpillar(scores: number[], smes: number[], color: string) {
  const order = scores.map((_, i) => i).sort((a, b) => scores[a] - scores[b]);
  const W = 640;
  const H = 210;
  const m = { l: 48, r: 10, t: 10, b: 30 };
  const lo = Math.min(...order.map((i) => scores[i] - 1.96 * smes[i]), 0);
  const hi = Math.max(...order.map((i) => scores[i] + 1.96 * smes[i]), 0);
  const sy = (v: number) => m.t + ((hi - v) / (hi - lo)) * (H - m.t - m.b);
  const sx = (k: number) => m.l + ((k + 0.5) / order.length) * (W - m.l - m.r);
  const step = hi - lo > 12 ? 4 : 2;
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each participant's score with a 95% interval of ±1.96 SME, sorted by score">
      {ticks.map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} className={v === 0 ? 'axis' : 'grid'} />
          <text x={m.l - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {v < 0 ? `−${-v}` : v}
          </text>
        </g>
      ))}
      {order.map((i, k) => (
        <g key={i}>
          <line x1={sx(k)} x2={sx(k)} y1={sy(scores[i] - 1.96 * smes[i])} y2={sy(scores[i] + 1.96 * smes[i])} stroke={color} strokeWidth={2} opacity={0.45} />
          <circle cx={sx(k)} cy={sy(scores[i])} r={3} fill={color} />
        </g>
      ))}
      <text x={(m.l + W - m.r) / 2} y={H - 8} className="label" textAnchor="middle">
        Participants, sorted by score
      </text>
      <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        µV
      </text>
    </svg>
  );
}

export default function RLRealData() {
  const [ready, setReady] = useState(false);
  const [data, setData] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nIdx, setNIdx] = useState(NS.length - 1);
  const [seed, setSeed] = useState(1);
  const [show, setShow] = useState<ScoreId>('diff');
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (!ready) return;
    let alive = true;
    loadErpcoreTrials('n170')
      .then((d) => alive && setData(prepare(d)))
      .catch((e) => alive && setError(String(e?.message ?? e)));
    return () => {
      alive = false;
    };
  }, [ready]);

  const nTrials = NS[nIdx];
  const result = useMemo(() => {
    if (!data) return null;
    const rand = rng(seed);
    const amps = data.amps.map((a) => ({
      faces: subsample(a.faces, nTrials, rand),
      cars: subsample(a.cars, nTrials, rand),
    }));
    return {
      rows: analyze(amps, rand),
      minUsed: Math.min(...amps.map((a) => Math.min(a.faces.length, a.cars.length))),
    };
  }, [data, nTrials, seed]);
  const curve = useMemo(() => {
    if (!data) return null;
    const rand = rng(7);
    return (['faces', 'cars', 'diff'] as ScoreId[]).map((id) =>
      CURVE_NS.map((n) => {
        let sum = 0;
        for (let k = 0; k < CURVE_SUBSAMPLES; k++) {
          const amps = data.amps.map((a) => ({
            faces: subsample(a.faces, n, rand),
            cars: subsample(a.cars, n, rand),
          }));
          sum += permutationSplitHalf(trialSets(amps, id), N_SPLITS_CURVE, rand).estimate;
        }
        return sum / CURVE_SUBSAMPLES;
      }),
    );
  }, [data]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Accepted trials per condition" value={nIdx} min={0} max={NS.length - 1} step={1} format={(i) => (Number.isFinite(NS[i]) ? `${NS[i]}` : 'all (51–80)')} onChange={setNIdx} />
      <div>
        <Segmented<ScoreId>
          label="Plot each participant’s score"
          value={show}
          onChange={setShow}
          options={[
            { value: 'faces', label: 'Faces' },
            { value: 'cars', label: 'Cars' },
            { value: 'diff', label: 'Faces − cars' },
          ]}
        />
        <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
          New random {Number.isFinite(nTrials) ? 'subsample and ' : ''}splits
        </button>
      </div>
    </div>
  );

  const code = (
    <CodeBlock
      code={reliabilityRealCode({
        subjects: data?.ids ?? [],
        nTrials: Number.isFinite(nTrials) ? nTrials : null,
        nSplits: N_SPLITS,
      })}
      note="Downloads the authors’ epoch files of all 37 participants from OSF (about 8 MB each). The random draws differ from the demo’s, so split-half values agree closely but not exactly; the SMEs and means agree to about 0.01 µV."
    />
  );

  if (error)
    return (
      <div>
        {controls}
        <p className="demo-readout">Could not load the data: {error}</p>
      </div>
    );
  if (!data || !result || !curve)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE single trials…</p>
      </div>
    );

  const sel = result.rows.find((r) => r.id === show)!;
  const signed = (v: number, d = 2) => (v < 0 ? `−${Math.abs(v).toFixed(d)}` : v.toFixed(d));
  const diff = result.rows.find((r) => r.id === 'diff')!;
  const faces = result.rows.find((r) => r.id === 'faces')!;

  return (
    <div>
      {controls}
      {caterpillar(sel.scores, sel.smes, COLOR[show])}
      <p className="demo-note">
        {LABEL[show]}: each participant’s mean amplitude at PO8, 110–150 ms, from {Number.isFinite(nTrials) ? nTrials : `all ${result.minUsed} or more`} accepted trials per condition, with ±1.96 SME (an approximate 95% interval for that participant’s
        score). The spread of the dots is the between-participant variation; the bars are the measurement error of each dot.
      </p>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Score</th>
              <th>Mean ± SD across participants</th>
              <th>RMS(SME)</th>
              <th>1 − MS(SME) ÷ variance</th>
              <th>Permutation split-half [95% of splits]</th>
            </tr>
          </thead>
          <tbody>
            {result.rows.map((r) => (
              <tr key={r.id}>
                <td>{LABEL[r.id]}</td>
                <td>
                  {signed(r.groupMean, 1)} ± {r.groupSd.toFixed(1)} µV
                </td>
                <td>{r.rmsSme.toFixed(2)} µV</td>
                <td>{signed(r.smeRel)}</td>
                <td>
                  {signed(r.split.estimate)} [{signed(r.split.lo)}, {signed(r.split.hi)}]
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        SME: SD of the single-trial mean amplitudes ÷ √N; for the difference, √(SME²faces + SME²cars). RMS(SME): root mean square over the 37 participants. 1 − MS(SME) ÷ variance: the share of the observed variance across participants that is not
        measurement error. Split-half: {N_SPLITS} random splits of each participant’s trials into halves, Spearman–Brown corrected; the brackets give the 2.5th and 97.5th percentiles over splits (how much the estimate depends on the split, not a confidence interval).
      </p>
      <LinePlot
        x={CURVE_NS}
        height={220}
        xLabel="Accepted trials per condition"
        yLabel="Split-half reliability"
        yDomain={[Math.min(0, ...curve.flat()), 1]}
        series={(['faces', 'cars', 'diff'] as ScoreId[]).map((id, j) => ({
          y: curve[j],
          color: COLOR[id],
          label: LABEL[id],
        }))}
        vlines={Number.isFinite(nTrials) ? [{ x: nTrials, label: 'slider' }] : undefined}
      />
      <p className="demo-note">
        Split-half reliability against the number of trials per condition (mean over {CURVE_SUBSAMPLES} random subsamples of trials with {N_SPLITS_CURVE} splits each). Red: faces;
        grey: cars; blue: faces − cars.
      </p>
      <div className="demo-readout">
        <span>
          Faces alone: split-half <b>{signed(faces.split.estimate)}</b>. The faces − cars difference, from the same trials: <b>{signed(diff.split.estimate)}</b>. Its SME is larger
          (RMS {diff.rmsSme.toFixed(2)} vs {faces.rmsSme.toFixed(2)} µV) and the participants’ face and car amplitudes are strongly correlated, so most of what differs between
          people cancels in the difference.
        </span>
      </div>
      {code}
    </div>
  );
}
