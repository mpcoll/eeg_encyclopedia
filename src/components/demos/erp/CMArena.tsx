/**
 * The measurement arena: simulated participants whose P3 has a known amplitude and latency. Each
 * measure is applied to 300 simulated averages; the table gives its noise-free value, its bias and
 * SD caused by noise, its sensitivity to a true change of the component and the resulting SD in units
 * of the true component. The lower plot shows how the bias of the amplitude measures depends on the
 * number of trials.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { CMP_TIMES, type CmpSimParams } from './cmpSim';
import { MEASURES } from './cmpMeasures';
import { CMP_WINDOWS, NS, R, type CmArenaResult, type CmpWinKey, type Row } from './cmArenaCompute';
import { arenaCode } from './code/compareErp';

export { CMP_WINDOWS, type CmpWinKey } from './cmArenaCompute';
const CURVE_COLORS: Record<string, string> = {
  peak: 'var(--c-pitfall)',
  mean: 'var(--accent)',
  area: 'var(--c-decide)',
  adaptive: 'var(--c-choose)',
};
const sgn1 = (v: number) => `${v >= -0.05 ? '+' : '−'}${Math.abs(v).toFixed(1)}`;
const TIMES_MS = Array.from(CMP_TIMES, (t) => 1000 * t);

export default function CMArena() {
  const [ready, setReady] = useState(false);
  const [nIdx, setNIdx] = useState(2);
  const [noise, setNoise] = useState(15);
  const [jitter, setJitter] = useState(0);
  const [slow, setSlow] = useState(0);
  const [win, setWin] = useState<CmpWinKey>('std');
  const [lowpass, setLowpass] = useState(false);
  const [seed, setSeed] = useState(1);
  useEffect(() => setReady(true), []);

  const nTrials = NS[nIdx];
  const params = useMemo<CmpSimParams>(
    () => ({ amp: 10, lat: 0.4, width: 0.07, slow, jitter: jitter / 1000, nTrials, noise, lowpass: lowpass ? 20 : 0 }),
    [slow, jitter, nTrials, noise, lowpass],
  );
  const sim = useDeferredValue(useMemo(() => ({ params, win, seed }), [params, win, seed]));

  // 300 simulated averages per measure and 400 per point of the bias curves: seconds on a phone, so
  // computed in a Web Worker; while new settings are computed, the previous result stays (dimmed).
  const { result, busy } = useWorkerResult<{ params: CmpSimParams; win: CmpWinKey; seed: number }, CmArenaResult>(
    () => new Worker(new URL('./cmArena.worker.ts', import.meta.url), { type: 'module' }),
    ready ? sim : null,
  );

  const row = (r: Row) => {
    const m = MEASURES[r.id];
    const d = m.kind === 'latency' || m.unit === 'µV·ms' ? 0 : 1;
    const unitTrue = m.kind === 'amplitude' ? 'µV' : 'ms';
    const sgn = (v: number) => {
      if (!Number.isFinite(v)) return '–';
      const a = Math.abs(v).toFixed(d);
      return Number(a) === 0 ? a : `${v > 0 ? '+' : '−'}${a}`;
    };
    return (
      <tr key={r.id}>
        <td>{m.label}</td>
        <td>{Number.isFinite(r.nf) ? `${r.nf.toFixed(d)} ${m.unit}` : 'undefined'}</td>
        <td>{Number.isFinite(r.nf) ? sgn(r.bias) : '–'}</td>
        <td>{r.sd.toFixed(d)}</td>
        <td>{Number.isFinite(r.sens) ? r.sens.toFixed(2) : '–'}</td>
        <td>
          <b>{Number.isFinite(r.sens) && Math.abs(r.sens) > 1e-3 ? `${(r.sd / Math.abs(r.sens)).toFixed(1)} ${unitTrue}` : '–'}</b>
        </td>
        <td>{r.undefinedPct === 0 ? '0' : r.undefinedPct < 1 ? '<1%' : `${r.undefinedPct.toFixed(0)}%`}</td>
      </tr>
    );
  };

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Trials per average" value={nIdx} min={0} max={NS.length - 1} step={1} format={(i) => `${NS[i]}`} onChange={setNIdx} />
        <Slider label="Single-trial noise (SD)" value={noise} min={5} max={30} step={5} unit="µV" onChange={setNoise} />
        <Slider label="Latency jitter across trials (SD)" value={jitter} min={0} max={80} step={10} unit="ms" onChange={setJitter} />
        <Slider label="Overlapping slow wave" value={slow} min={-6} max={6} step={1} unit="µV" onChange={setSlow} />
      </div>
      <div className="demo-controls">
        <Segmented<CmpWinKey>
          label="Measurement window"
          value={win}
          onChange={setWin}
          options={(Object.keys(CMP_WINDOWS) as CmpWinKey[]).map((k) => ({ value: k, label: CMP_WINDOWS[k].label }))}
        />
        <div>
          <Checkbox label="Low-pass the averages at 20 Hz" checked={lowpass} onChange={setLowpass} />
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New participants</button>
        </div>
      </div>

      {result ? (
        <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
          <LinePlot
            x={TIMES_MS}
            height={230}
            xLabel="Time (ms)"
            yLabel="µV"
            yDomain={[-12, 24]}
            spans={[{ x0: 1000 * result.w.t0, x1: 1000 * result.w.t1 }]}
            series={[
              ...result.examples.map((y) => ({ y: Array.from(y), color: 'var(--border)' })),
              { y: Array.from(result.expected), color: 'var(--text)', dashed: true },
            ]}
            vlines={[{ x: 400, label: 'true P3 peak' }]}
          />
          <p className="demo-note">
            Dashed: the noise-free average (true P3: 10 µV at 400 ms{params.jitter > 0 ? ', smeared by the jitter' : ''}
            {params.slow !== 0 ? ', plus the slow wave' : ''}). Grey: three simulated participants, each an average of {nTrials} trials. Shaded: the measurement window.
          </p>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Measure</th>
                  <th>Noise-free value</th>
                  <th>Bias from noise</th>
                  <th>SD (SME)</th>
                  <th>Sensitivity</th>
                  <th>SD ÷ sensitivity</th>
                  <th>Undefined</th>
                </tr>
              </thead>
              <tbody>
                <tr><td colSpan={7} className="demo-note"><b>Amplitude</b> (sensitivity: change for a 1 µV larger P3)</td></tr>
                {result.rows.filter((r) => MEASURES[r.id].kind === 'amplitude').map(row)}
                <tr><td colSpan={7} className="demo-note"><b>Latency</b> (sensitivity: change per ms that the P3 is later)</td></tr>
                {result.rows.filter((r) => MEASURES[r.id].kind === 'latency').map(row)}
              </tbody>
            </table>
          </div>
          <p className="demo-note">
            Over {R} simulated participants with the same true P3. Bias: mean score minus the noise-free score. SD: the spread of the scores, which is
            what the standardized measurement error (SME) estimates for one participant. SD ÷ sensitivity expresses that spread as a change of the true
            component: the smaller, the smaller the true difference the measure can detect. Undefined: averages on which the measure cannot be computed
            (for the 50% peak latency, the waveform never falls to half the peak inside the window).
          </p>
          <LinePlot
            x={NS}
            xLog
            height={210}
            title="Bias of the amplitude measures against the number of trials"
            xLabel="Trials per average"
            yLabel="Bias (µV of true P3)"
            yDomain={[-1, Math.max(4, Math.ceil(Math.max(...result.curves.flatMap((c) => c.ys)) + 1))]}
            series={result.curves.map((c) => ({ y: c.ys, color: CURVE_COLORS[c.id], label: MEASURES[c.id].label }))}
            dots={[]}
          />
          <div className="demo-readout" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem' }}>
            {result.curves.map((c) => (
              <span key={c.id}>
                <span style={{ color: CURVE_COLORS[c.id] }}>■</span> {MEASURES[c.id].label}: <b>{sgn1(c.ys[0])}</b> at 5 trials, <b>{sgn1(c.ys[NS.length - 1])}</b> µV at 160
              </span>
            ))}
          </div>
        </div>
      ) : (
        <p className="demo-note">Computing…</p>
      )}
      <CodeBlock
        code={arenaCode({ R, nTrials, noise, jitterMs: jitter, slow, win: CMP_WINDOWS[win], lowpass })}
        note="The noise is generated differently (and the low-pass is MNE's default FIR filter), so the values agree with the demo's within Monte-Carlo error, not exactly."
      />
    </div>
  );
}
