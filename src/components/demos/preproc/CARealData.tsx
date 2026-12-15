/**
 * Real data: the four strategies on the same ERP CORE recording (participant 13, P3 task, 150 s).
 * Rejection uses a peak-to-peak threshold on the scalp and EOG channels; regression uses the bipolar
 * VEOG and HEOG; ICA uses MNE's decomposition of this excerpt (precomputed, with the components
 * find_bads_eog marked); ASR is the simplified browser version. With no ground truth, the scores are
 * trials kept, the P3 and its standardized measurement error, and how much the EOG still correlates
 * with FP1.
 */
import { useEffect, useState } from 'react';
import { useWorkerCall } from '../../../lib/worker/useWorker';
import CodeBlock from '../CodeBlock';
import { LinePlot, Slider, fmt } from '../ui';
import { REAL_TMIN } from './acReal';
import { Legend } from './acTraces';
import { STRATEGIES } from './caStrategies';
import { KS, type CaRealRequest, type Row } from './caRealCompute';
import { realCompareCode } from './code/artifactCorrection';

export default function CARealData() {
  const [ready, setReady] = useState(false);
  const [base, setBase] = useState<{ sfreq: number; ica: { exclude: number[]; n_components: number }; fixed: Record<string, Row> } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [rejectUv, setRejectUv] = useState(100);
  const [kIdx, setKIdx] = useState(2);
  const [asrRows, setAsrRows] = useState<(Row & { seconds: number; fraction: number } | null)[]>(() => KS.map(() => null));
  const [reject, setReject] = useState<{ uv: number; row: Row } | null>(null);
  useEffect(() => setReady(true), []);
  // Loading and cleaning the recording takes seconds per strategy on a phone: all of it runs in a
  // Web Worker (caRealCompute.ts), which keeps the data between requests.
  const call = useWorkerCall<CaRealRequest, unknown>(() => new Worker(new URL('./caReal.worker.ts', import.meta.url), { type: 'module' }));

  useEffect(() => {
    if (!ready) return;
    call({ kind: 'base' })
      .then((b) => setBase(b as NonNullable<typeof base>))
      .catch((e) => setErr(String(e)));
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!base) return;
    let alive = true;
    call({ kind: 'reject', uv: rejectUv }).then((row) => alive && setReject({ uv: rejectUv, row: row as Row }));
    return () => {
      alive = false;
    };
  }, [base, rejectUv]); // eslint-disable-line react-hooks/exhaustive-deps

  // ASR: the selected cutoff first, the others in the background
  useEffect(() => {
    if (!base) return;
    let alive = true;
    const order = [kIdx, ...KS.map((_, i) => i).filter((i) => i !== kIdx)];
    const rows = asrRows.slice();
    (async () => {
      for (const i of order) {
        if (!alive) return;
        if (rows[i]) continue;
        rows[i] = (await call({ kind: 'asr', i })) as Row & { seconds: number; fraction: number };
        if (alive) setAsrRows(rows.slice());
      }
    })();
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, kIdx]);

  // While a new threshold is computed, the previous row stays (dimmed).
  const rejectRow = reject?.row ?? null;
  const rejectStale = !!reject && reject.uv !== rejectUv;
  const asr = asrRows[kIdx];
  const rows: (Row | null)[] = base ? [base.fixed.none, rejectRow, base.fixed.regress, base.fixed.ica, asr] : [];
  const times = base ? rows[0]!.fp.map((_, j) => 1000 * (REAL_TMIN + j / base.sfreq)) : [];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Rejection threshold (peak-to-peak, scalp + EOG)" value={rejectUv} min={50} max={300} step={10} unit=" µV" onChange={setRejectUv} />
        <Slider label="ASR cutoff k" value={kIdx} min={0} max={KS.length - 1} step={1} format={(i) => String(KS[i])} onChange={setKIdx} />
      </div>
      {err && <p className="demo-note">Could not load the data: {err}</p>}
      {!base ? (
        !err && <p className="demo-readout">Loading and cleaning the recording…</p>
      ) : (
        <>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Rare / frequent kept</th>
                  <th>P3 at Pz (µV)</th>
                  <th>SME, rare (µV)</th>
                  <th>r(FP1, VEOG)</th>
                </tr>
              </thead>
              <tbody>
                {STRATEGIES.map((s, i) => {
                  const r = rows[i];
                  return (
                    <tr key={s.id} style={i === 1 && rejectStale ? { opacity: 0.6 } : undefined} aria-busy={i === 1 && rejectStale}>
                      <td style={{ color: s.color, fontWeight: 600 }}>{s.label}</td>
                      {r ? (
                        <>
                          <td>
                            {r.nRare} / {r.nFreq}
                          </td>
                          <td>{fmt(r.p3, 2)}</td>
                          <td>{fmt(r.smeRare, 2)}</td>
                          <td>{fmt(r.r, 2)}</td>
                        </>
                      ) : (
                        <td colSpan={4}>computing…</td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="demo-readout">
            Of 17 rare and 64 frequent trials · P3 = mean 300–600 ms, rare − frequent · SME = SD of the rare single-trial scores / √N · r = correlation of
            FP1 with the bipolar VEOG over the kept epochs · ICA removed component{base.ica.exclude.length === 1 ? '' : 's'} {base.ica.exclude.join(', ')} of{' '}
            {base.ica.n_components}
            {asr && (
              <>
                {' '}
                · ASR: {asr.seconds} calibration seconds, components removed at {fmt(100 * asr.fraction, 2)}% of the update points
              </>
            )}
          </p>
          <div className="demo-pair">
            {(['fp', 'pz'] as const).map((key) => (
              <LinePlot
                key={key}
                x={times}
                height={270}
                width={420}
                title={key === 'fp' ? 'Rare trials, FP1' : 'Rare trials, Pz'}
                xLabel="Time (ms)"
                yLabel="µV"
                series={STRATEGIES.flatMap((s, i) => (rows[i] ? [{ y: rows[i]![key], label: s.label, color: s.color }] : []))}
              />
            ))}
          </div>
          <Legend items={STRATEGIES.map((s) => ({ label: s.label, color: s.color }))} />
        </>
      )}
      <CodeBlock
        code={realCompareCode({ rejectUv, asrCutoff: KS[kIdx] })}
        note="Downloads participant 13's raw recording (about 67 MB) from OSF. ICA and find_bads_eog as used for the demo's precomputed decomposition; ASR from meegkit, whose results differ from the demo's simplified version (see the text). ERP plots are low-pass filtered at 30 Hz for display only."
      />
    </div>
  );
}
