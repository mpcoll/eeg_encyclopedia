/**
 * Real data: the four strategies on the same ERP CORE recording (participant 13, P3 task, 150 s).
 * Rejection uses a peak-to-peak threshold on the scalp and EOG channels; regression uses the bipolar
 * VEOG and HEOG; ICA uses MNE's decomposition of this excerpt (precomputed, with the components
 * find_bads_eog marked); ASR is the simplified browser version. With no ground truth, the scores are
 * trials kept, the P3 and its standardized measurement error, and how much the EOG still correlates
 * with FP1.
 */
import { useEffect, useState } from 'react';
import { asrCalibrate, asrProcess, corr, eogRegressionApply, eogRegressionFit, peakToPeak } from '../../../lib/dsp/artifactCorrection';
import CodeBlock from '../CodeBlock';
import { LinePlot, Slider, fmt } from '../ui';
import { applyRealIca, loadReal, loadRealIca, lowpass, meanTrials, REAL_TMIN, realEpochs, sme, windowMeans, type RealData, type RealIca } from './acReal';
import { Legend } from './acTraces';
import { STRATEGIES } from './caStrategies';
import { cleanCalibration } from './caStrategies';
import { realCompareCode } from './code/artifactCorrection';

const KS = [5, 10, 20, 30];

interface Row {
  nRare: number;
  nFreq: number;
  p3: number;
  smeRare: number;
  r: number;
  fp: number[];
  pz: number[];
}

function score(data: RealData, X: Float64Array[], keep: boolean[]): Row {
  const sf = data.sfreq;
  const ep = realEpochs([...X, data.veog], data.stim.map((s) => s.sample), sf);
  const iPz = data.channels.indexOf('Pz');
  const iFp = data.channels.indexOf('FP1');
  const rare = data.stim.map((s, i) => keep[i] && s.type === 'rare');
  const freq = data.stim.map((s, i) => keep[i] && s.type === 'frequent');
  const pz = windowMeans(ep, iPz, sf);
  const r = sme(pz.filter((_, i) => rare[i]));
  const f = sme(pz.filter((_, i) => freq[i]));
  const a: number[] = [];
  const b: number[] = [];
  ep.forEach((tr, i) => {
    if (!keep[i]) return;
    a.push(...tr[iFp]);
    b.push(...tr[X.length]);
  });
  return {
    nRare: r.n,
    nFreq: f.n,
    p3: r.mean - f.mean,
    smeRare: r.sme,
    r: corr(a, b),
    fp: Array.from(lowpass(meanTrials(ep, iFp, rare), sf)),
    pz: Array.from(lowpass(meanTrials(ep, iPz, rare), sf)),
  };
}

export default function CARealData() {
  const [ready, setReady] = useState(false);
  const [base, setBase] = useState<{ data: RealData; ica: RealIca; ptp: number[]; fixed: Record<string, Row> } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [rejectUv, setRejectUv] = useState(100);
  const [kIdx, setKIdx] = useState(2);
  const [asrRows, setAsrRows] = useState<(Row & { seconds: number; fraction: number } | null)[]>(() => KS.map(() => null));
  useEffect(() => setReady(true), []);

  useEffect(() => {
    if (!ready) return;
    Promise.all([loadReal(), loadRealIca()])
      .then(([data, ica]) => {
        const all = data.stim.map(() => true);
        const ep = realEpochs([...data.eeg, data.veog, data.heog], data.stim.map((s) => s.sample), data.sfreq);
        const ptp = ep.map((tr) => Math.max(...tr.map((x) => peakToPeak(x))));
        const eog = [data.veog, data.heog];
        const regd = eogRegressionApply(eogRegressionFit([{ eeg: data.eeg, eog }]), data.eeg, eog);
        const icad = applyRealIca(ica, data.eeg, ica.exclude);
        setBase({ data, ica, ptp, fixed: { none: score(data, data.eeg, all), regress: score(data, regd, all), ica: score(data, icad, all) } });
      })
      .catch((e) => setErr(String(e)));
  }, [ready]);

  // ASR: the selected cutoff first, the others in the background
  useEffect(() => {
    if (!base) return;
    let alive = true;
    const { data } = base;
    const cal = cleanCalibration(data.eeg, data.sfreq);
    const order = [kIdx, ...KS.map((_, i) => i).filter((i) => i !== kIdx)];
    const rows = asrRows.slice();
    const step = (j: number) => {
      if (!alive || j >= order.length) return;
      const i = order[j];
      if (!rows[i]) {
        const out = asrProcess(data.eeg, data.sfreq, asrCalibrate(cal.data, data.sfreq, KS[i]));
        rows[i] = { ...score(data, out.Y, data.stim.map(() => true)), seconds: cal.seconds, fraction: out.fractionModified };
        setAsrRows(rows.slice());
      }
      setTimeout(() => step(j + 1), 0);
    };
    const id = setTimeout(() => step(0), 30);
    return () => {
      alive = false;
      clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, kIdx]);

  const rejectRow = base ? score(base.data, base.data.eeg, base.ptp.map((v) => v <= rejectUv)) : null;
  const asr = asrRows[kIdx];
  const rows: (Row | null)[] = base ? [base.fixed.none, rejectRow, base.fixed.regress, base.fixed.ica, asr] : [];
  const times = base ? rows[0]!.fp.map((_, j) => 1000 * (REAL_TMIN + j / base.data.sfreq)) : [];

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
          <div style={{ overflowX: 'auto' }}>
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
                    <tr key={s.id}>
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
