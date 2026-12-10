/**
 * The measurement arena: simulated participants whose P3 has a known amplitude and latency. Each
 * measure is applied to 300 simulated averages; the table gives its noise-free value, its bias and
 * SD caused by noise, its sensitivity to a true change of the component and the resulting SD in units
 * of the true component. The lower plot shows how the bias of the amplitude measures depends on the
 * number of trials.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { CMP_TIMES, expectedAverage, simulateAverage, type CmpSimParams } from './cmpSim';
import { MEASURES, finite, mean, sd, type MeasureId } from './cmpMeasures';
import { arenaCode } from './code/compareErp';

const NS = [5, 10, 20, 40, 80, 160];
const R = 300;
const R_CURVE = 400;
export const CMP_WINDOWS = {
  narrow: { t0: 0.35, t1: 0.45, label: '350–450 ms' },
  std: { t0: 0.3, t1: 0.6, label: '300–600 ms' },
  wide: { t0: 0.2, t1: 0.8, label: '200–800 ms' },
} as const;
export type CmpWinKey = keyof typeof CMP_WINDOWS;
const AMP: MeasureId[] = ['peak', 'mean', 'area', 'adaptive'];
const LAT: MeasureId[] = ['peakLat', 'fpl', 'fal', 'centroid'];
const CURVE_COLORS: Record<string, string> = {
  peak: 'var(--c-pitfall)',
  mean: 'var(--accent)',
  area: 'var(--c-decide)',
  adaptive: 'var(--c-choose)',
};
const sgn1 = (v: number) => `${v >= -0.05 ? '+' : '−'}${Math.abs(v).toFixed(1)}`;
const TIMES_MS = Array.from(CMP_TIMES, (t) => 1000 * t);

interface Row {
  id: MeasureId;
  nf: number;
  bias: number;
  sd: number;
  sens: number;
  undefinedPct: number;
}

/** Noise-free score, and its change for a 1 µV larger (amplitude) or 1 ms later (latency) component. */
function noiseFree(id: MeasureId, p: CmpSimParams, w: { t0: number; t1: number }) {
  const m = MEASURES[id];
  const nf = m.f(expectedAverage(p), CMP_TIMES, w);
  // amplitude: +1 µV; latency: +20 ms = 5 samples (a 1 ms shift is below the 4 ms sample spacing of the peak), per ms
  const moved = m.kind === 'amplitude' ? expectedAverage({ ...p, amp: p.amp + 1 }) : expectedAverage(p, 0.02);
  return { nf, sens: (m.f(moved, CMP_TIMES, w) - nf) / (m.kind === 'amplitude' ? 1 : 20) };
}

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

  const result = useMemo(() => {
    if (!ready) return null;
    const { params: p, win: wk, seed: s } = sim;
    const w = CMP_WINDOWS[wk];
    const randn = gaussian(rng(1000 * s + 17));
    const ids = [...AMP, ...LAT];
    const vals: Record<string, number[]> = Object.fromEntries(ids.map((id) => [id, []]));
    const examples: Float64Array[] = [];
    for (let r = 0; r < R; r++) {
      const y = simulateAverage(p, randn);
      if (r < 3) examples.push(y);
      for (const id of ids) vals[id].push(MEASURES[id].f(y, CMP_TIMES, w));
    }
    const rows: Row[] = ids.map((id) => {
      const { nf, sens } = noiseFree(id, p, w);
      const v = finite(vals[id]);
      return { id, nf, bias: mean(v) - nf, sd: sd(v), sens, undefinedPct: (100 * (R - v.length)) / R };
    });
    // Bias of the amplitude measures against the number of trials, in µV of the true P3
    const curves = AMP.map((id) => ({ id, ys: [] as number[] }));
    for (const n of NS) {
      const q = { ...p, nTrials: n };
      const ref = AMP.map((id) => noiseFree(id, q, w));
      // the same random numbers for every N, so that the curves are smooth in N
      const rn = gaussian(rng(1000 * s + 31));
      const v: number[][] = AMP.map(() => []);
      for (let r = 0; r < R_CURVE; r++) {
        const y = simulateAverage(q, rn);
        AMP.forEach((id, j) => v[j].push(MEASURES[id].f(y, CMP_TIMES, w)));
      }
      AMP.forEach((_, j) => curves[j].ys.push((mean(finite(v[j])) - ref[j].nf) / ref[j].sens));
    }
    return { rows, examples, expected: expectedAverage(p), w, curves };
  }, [ready, sim]);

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
        <>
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
          <div style={{ overflowX: 'auto' }}>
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
        </>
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
