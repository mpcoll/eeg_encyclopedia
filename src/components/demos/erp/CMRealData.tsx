/**
 * Real data: ERP CORE P3 single trials at Pz (34 participants, accepted trials only). Each measure
 * is scored on the rare − frequent difference wave (300–600 ms); the table gives the group mean,
 * the value it takes when the trial labels are shuffled (no true difference), the RMS of the
 * bootstrapped SME, split-half and SME-implied reliability, and d_z for the amplitude measures. The
 * plot gives the SME-implied reliability against the number of rare trials.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { Checkbox, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pearson } from './cmpMeasures';
import { analyzeReal, realKind, reliabilityCurve, REAL_LABELS, REAL_MEASURES, REAL_WIN, type RealMeasureId, type RealSubject } from './cmpReal';
import { realCode } from './code/compareErp';

/** Rare trials per participant; the last step (Infinity) uses every accepted trial. 26 is the smallest count any participant has. */
const NS = [6, 8, 12, 16, 20, 26, Infinity];
const CURVE_NS = [6, 8, 12, 16, 20, 26];
const N_BOOT = 100;
const N_SPLITS = 50;
const N_SHUFFLES = 20;
const N_BOOT_CURVE = 50;
const COLORS: Record<RealMeasureId, string> = {
  mean: 'var(--accent)',
  peak: 'var(--c-pitfall)',
  peakParents: 'var(--c-decide)',
  peakLat: 'var(--c-choose)',
  fal: 'var(--text)',
};

interface Loaded {
  times: Float64Array;
  timesMs: number[];
  sfreq: number;
  subjects: RealSubject[];
  ids: number[];
}

function prepare(d: ErpcoreTrials): Loaded {
  return {
    times: d.times,
    timesMs: Array.from(d.times, (t) => 1000 * t),
    sfreq: d.meta.sfreq,
    subjects: d.subjects.map((s) => ({
      rare: s.trials.rare.filter((_, i) => !s.flagged.rare[i]),
      frequent: s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]),
    })),
    ids: d.subjects.map((s) => s.subject),
  };
}

export default function CMRealData() {
  const [ready, setReady] = useState(false);
  const [data, setData] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nIdx, setNIdx] = useState(NS.length - 1);
  const [lowpass, setLowpass] = useState(false);
  const [seed, setSeed] = useState(1);
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (!ready) return;
    let alive = true;
    loadErpcoreTrials('p3')
      .then((d) => alive && setData(prepare(d)))
      .catch((e) => alive && setError(String(e?.message ?? e)));
    return () => {
      alive = false;
    };
  }, [ready]);

  const nRare = NS[nIdx];
  const opts = useDeferredValue(useMemo(() => ({ nRare, lowpass, seed }), [nRare, lowpass, seed]));
  const result = useMemo(
    () => (data ? analyzeReal(data.subjects, data.times, data.sfreq, { ...opts, nBoot: N_BOOT, nSplits: N_SPLITS, nShuffles: N_SHUFFLES }) : null),
    [data, opts],
  );
  // Fixed: unfiltered averages, first random subsample
  const curve = useMemo(() => (data ? reliabilityCurve(data.subjects, data.times, data.sfreq, CURVE_NS, false, 1, N_BOOT_CURVE) : null), [data]);
  const stale = opts.nRare !== nRare || opts.lowpass !== lowpass || opts.seed !== seed;

  const controls = (
    <div className="demo-controls">
      <Slider
        label="Rare trials per participant"
        value={nIdx}
        min={0}
        max={NS.length - 1}
        step={1}
        format={(i) => (Number.isFinite(NS[i]) ? `${NS[i]} (frequent: ${4 * NS[i]})` : 'all accepted')}
        onChange={setNIdx}
      />
      <div>
        <Checkbox label="Low-pass the averages at 20 Hz" checked={lowpass} onChange={setLowpass} />
        <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)} disabled={!Number.isFinite(nRare)}>
          New random subsample
        </button>
      </div>
    </div>
  );

  const code = (
    <CodeBlock
      code={realCode({
        subjects: data?.ids ?? [],
        nRare: Number.isFinite(nRare) ? nRare : null,
        lowpass,
        nBoot: N_BOOT,
        nSplits: N_SPLITS,
        nShuffles: N_SHUFFLES,
      })}
      note="Downloads the authors' epoch files of all 34 participants from OSF (about 8 MB each). The files are at 256 Hz and the demo's trials at 128 Hz, and the random draws differ, so the values agree with the table closely but not exactly."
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

  const signed = (v: number, d: number) => {
    const t = Math.abs(v).toFixed(d);
    return v < 0 && Number(t) !== 0 ? `−${t}` : t;
  };
  const fmtRow = (id: RealMeasureId) => {
    const r = result.rows.find((x) => x.id === id)!;
    const lat = realKind(id) === 'latency';
    const d = lat ? 0 : 1;
    const unit = lat ? 'ms' : 'µV';
    return (
      <tr key={id}>
        <td>{REAL_LABELS[id]}</td>
        <td>
          {r.groupMean.toFixed(d)} ± {r.groupSd.toFixed(d)} {unit}
        </td>
        <td>{signed(r.shuffled, d)}</td>
        <td>{r.rmsSme.toFixed(d)}</td>
        <td>{signed(r.splitHalf, 2)}</td>
        <td>{signed(r.smeRel, 2)}</td>
        <td>{lat ? '–' : r.dz.toFixed(2)}</td>
      </tr>
    );
  };
  const rPeakNoise = pearson(result.shuffled.peak, result.scores.peak);
  const nUsed = (a: [number, number]) => (a[0] === a[1] ? `${a[0]}` : `${a[0]}–${a[1]}`);

  return (
    <div>
      {controls}
      <div style={{ opacity: stale ? 0.6 : 1 }} aria-busy={stale}>
        <LinePlot
          x={data.timesMs}
          height={220}
          xLabel="Time (ms)"
          yLabel="µV"
          spans={[{ x0: 1000 * REAL_WIN.t0, x1: 1000 * REAL_WIN.t1, label: 'window' }]}
          series={[
            { y: Array.from(result.grand.rare), color: 'var(--c-pitfall)', label: 'Rare' },
            { y: Array.from(result.grand.frequent), color: 'var(--text-muted)', label: 'Frequent' },
            { y: Array.from(result.grand.diff), color: 'var(--accent)', label: 'Rare − frequent' },
          ]}
        />
        <p className="demo-note">
          Grand averages at Pz over 34 participants, from {nUsed(result.nUsed.rare)} rare and {nUsed(result.nUsed.frequent)} frequent trials per
          participant{lowpass ? ', low-passed at 20 Hz' : ''}. Red: rare; grey: frequent; blue: rare − frequent.
        </p>
        <div style={{ overflowX: 'auto' }}>
          <table className="demo-table">
            <thead>
              <tr>
                <th>Measure (rare − frequent)</th>
                <th>Mean ± SD across participants</th>
                <th>With labels shuffled</th>
                <th>RMS(SME)</th>
                <th>Split-half reliability</th>
                <th>1 − MS(SME) ÷ variance</th>
                <th>d_z</th>
              </tr>
            </thead>
            <tbody>{REAL_MEASURES.map(fmtRow)}</tbody>
          </table>
        </div>
        <p className="demo-note">
          With labels shuffled: the group mean when each participant’s selected trials are reassigned to the two conditions at random ({N_SHUFFLES}{' '}
          times), so that there is no true difference. RMS(SME): bootstrapped SME ({N_BOOT} resamples of each condition’s trials), root mean square
          over participants. Split-half: correlation across participants between scores from two random halves of the trials, Spearman–Brown corrected,
          averaged over {N_SPLITS} splits. 1 − MS(SME) ÷ variance: the share of the observed between-participant variance that is not measurement
          error. d_z: mean ÷ SD of the scores, tested against 0.
        </p>
        <div className="demo-readout">
          Across participants, the peak amplitude with shuffled labels (noise only) correlates <b>r = {rPeakNoise.toFixed(2)}</b> with the real peak
          amplitude.
        </div>
      </div>
      <LinePlot
        x={CURVE_NS}
        height={220}
        title="Reliability implied by the SME against the number of rare trials"
        xLabel="Rare trials per participant (frequent: 4 ×)"
        yLabel="Reliability"
        yDomain={[0, 1]}
        series={REAL_MEASURES.map((id) => ({ y: curve.map((c) => c[id]), color: COLORS[id], label: REAL_LABELS[id] }))}
      />
      <div className="demo-readout" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem' }}>
        {REAL_MEASURES.map((id) => (
          <span key={id}>
            <span style={{ color: COLORS[id] }}>■</span> {REAL_LABELS[id]}: <b>{curve[0][id].toFixed(2)}</b> at 6, <b>{curve[curve.length - 1][id].toFixed(2)}</b> at 26
          </span>
        ))}
      </div>
      <p className="demo-note">
        Var_true ÷ (Var_true + MS(SME)), with the true-score variance estimated once from all trials as observed variance − MS(SME) (unfiltered
        averages, {N_BOOT_CURVE} bootstrap resamples).
      </p>
      {code}
    </div>
  );
}
