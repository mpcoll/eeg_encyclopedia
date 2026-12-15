/**
 * Real data: ERP CORE P3 single trials at Pz (34 participants, accepted trials only). Each measure
 * is scored on the rare − frequent difference wave (300–600 ms); the table gives the group mean,
 * the value it takes when the trial labels are shuffled (no true difference), the RMS of the
 * bootstrapped SME, split-half and SME-implied reliability, and d_z for the amplitude measures. The
 * plot gives the SME-implied reliability against the number of rare trials.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { Checkbox, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pearson } from './cmpMeasures';
import { realKind, REAL_LABELS, REAL_MEASURES, REAL_WIN, type RealMeasureId } from './cmpReal';
import { CURVE_NS, NS, N_BOOT, N_BOOT_CURVE, N_SHUFFLES, N_SPLITS, type CmRealOut } from './cmRealCompute';
import { realCode } from './code/compareErp';

const COLORS: Record<RealMeasureId, string> = {
  mean: 'var(--accent)',
  peak: 'var(--c-pitfall)',
  peakParents: 'var(--c-decide)',
  peakLat: 'var(--c-choose)',
  fal: 'var(--text)',
};

export default function CMRealData() {
  const [ready, setReady] = useState(false);
  const [nIdx, setNIdx] = useState(NS.length - 1);
  const [lowpass, setLowpass] = useState(false);
  const [seed, setSeed] = useState(1);
  useEffect(() => setReady(true), []);

  const nRare = NS[nIdx];
  const opts = useDeferredValue(useMemo(() => ({ nRare, lowpass, seed }), [nRare, lowpass, seed]));
  // Loading the trials and the bootstrap, split-half and shuffle analyses take seconds on a phone:
  // done in a Web Worker. While new settings are computed, the previous result stays (dimmed).
  const out = useWorkerResult<{ nRare: number; lowpass: boolean; seed: number }, CmRealOut>(
    () => new Worker(new URL('./cmReal.worker.ts', import.meta.url), { type: 'module' }),
    ready ? opts : null,
  );
  const error = out.error;
  const result = out.result?.result ?? null;
  const curve = out.result?.curve ?? null;
  const data = out.result;
  const stale = out.busy || opts.nRare !== nRare || opts.lowpass !== lowpass || opts.seed !== seed;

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
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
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
