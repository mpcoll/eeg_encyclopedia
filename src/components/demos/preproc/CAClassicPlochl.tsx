/**
 * Classic result, simulated: Plöchl, Ossandón & König (2012). Blinks (eyelid) and vertical saccades
 * (corneo-retinal dipole) are independent sources with different scalp patterns, but both appear in
 * the VEOG. Regression fits one factor per channel and EOG channel, so it over-corrects one and
 * under-corrects the other; ICA can give each source its own component.
 */
import { useEffect, useMemo, useState } from 'react';
import { eogRegressionApply, eogRegressionFit, icaRemove } from '../../../lib/dsp/artifactCorrection';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { AC_CHANNELS, DEFAULT_SIM, PATTERNS, simulate } from './acSim';
import { Legend } from './acTraces';
import { fitIca, type IcaResult } from './caStrategies';
import { plochlCode } from './code/artifactCorrection';
import { rng } from '../../../lib/dsp/random';

type Reg = 'veog' | 'both';

/** Signed share of an artifact left at one channel: sum(d·a) / sum(a²) over samples with |a| > 5 µV. */
function shareLeft(d: Float64Array, a: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let t = 0; t < d.length; t++)
    if (Math.abs(a[t]) > 5) {
      num += d[t] * a[t];
      den += a[t] * a[t];
    }
  return den ? num / den : NaN;
}

export default function CAClassicPlochl() {
  const [ready, setReady] = useState(false);
  const [blinkRate, setBlinkRate] = useState(12);
  const [saccadeRate, setSaccadeRate] = useState(6);
  const [reg, setReg] = useState<Reg>('veog');
  const [chName, setChName] = useState<'Fz' | 'Cz'>('Fz');
  const [icaThresh, setIcaThresh] = useState(0.2);
  const [fit, setFit] = useState<{ sim: NonNullable<typeof sim>; ica: IcaResult } | null>(null);
  useEffect(() => setReady(true), []);

  const sim = useMemo(
    () => (ready ? simulate({ ...DEFAULT_SIM, blinkRate, saccadeRate, stimBlinks: 0, muscleRate: 0, leak: 0 }) : null),
    [ready, blinkRate, saccadeRate],
  );

  // ICA (about 2 s) is refitted only when the data change
  useEffect(() => {
    if (!sim) return;
    const id = setTimeout(() => setFit({ sim, ica: fitIca(sim, 0.5, 1) }), 30);
    return () => clearTimeout(id);
  }, [sim]);

  function compute(s: NonNullable<typeof sim>, icaFit: IcaResult, r: Reg, ch: string, thr: number) {
    const eog = r === 'veog' ? [s.eog[0]] : s.eog;
    const coef = eogRegressionFit([{ eeg: s.eeg, eog }]);
    const regd = eogRegressionApply(coef, s.eeg, eog);
    const exclude = icaFit.rV.map((_, k) => k).filter((k) => icaFit.rV[k] > thr || icaFit.rH[k] > thr);
    const icad = icaRemove(icaFit.ica, s.eeg, exclude);
    const c = AC_CHANNELS.indexOf(ch);
    const diff = (y: Float64Array) => {
      const d = Float64Array.from(y, (v, t) => v - s.truth[c][t]);
      let m = 0;
      let k = 0;
      for (let t = 0; t < d.length; t++)
        if (!s.artifactMask[t]) {
          m += d[t];
          k++;
        }
      m /= k || 1;
      return d.map((v) => v - m);
    };
    const aBlink = Float64Array.from(s.artifacts.blink, (v) => PATTERNS.blink[c] * v);
    const aSacc = Float64Array.from(s.artifacts.vsac, (v) => PATTERNS.vsac[c] * v);
    const dReg = diff(regd[c]);
    const dIca = diff(icad[c]);
    // scatter: samples dominated by one source
    const rand = rng(7);
    const blinkDots: { x: number; y: number }[] = [];
    const saccDots: { x: number; y: number }[] = [];
    for (let t = 0; t < s.n; t++) {
      const b = s.artifacts.blink[t];
      const v = s.artifacts.vsac[t];
      const y = s.eeg[c][t] - s.truth[c][t];
      if (Math.abs(b) > 20 && Math.abs(v) < 1 && rand() < 0.05) blinkDots.push({ x: s.eog[0][t], y });
      else if (Math.abs(v) > 20 && Math.abs(b) < 1 && rand() < 0.5) saccDots.push({ x: s.eog[0][t], y });
    }
    return {
      coef: coef[c][0],
      exclude,
      reg: { blink: shareLeft(dReg, aBlink), sacc: shareLeft(dReg, aSacc) },
      ica: { blink: shareLeft(dIca, aBlink), sacc: shareLeft(dIca, aSacc) },
      blinkDots: blinkDots.slice(0, 250),
      saccDots: saccDots.slice(0, 250),
      c,
    };
  }

  const res = useMemo(
    () => (fit && fit.sim === sim ? compute(fit.sim, fit.ica, reg, chName, icaThresh) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [fit, sim, reg, chName, icaThresh],
  );

  const xs = [-80, 200];
  const pct = (v: number) => (Number.isFinite(v) ? `${v > 0 ? '+' : ''}${Math.round(100 * v)}%` : '—');

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Blinks" value={blinkRate} min={0} max={30} step={1} unit=" /min" onChange={setBlinkRate} />
        <Slider label="Vertical saccades" value={saccadeRate} min={1} max={15} step={1} unit=" /min" onChange={setSaccadeRate} />
        <Segmented
          label="Regression on"
          value={reg}
          onChange={setReg}
          options={[
            { value: 'veog', label: 'VEOG' },
            { value: 'both', label: 'VEOG + HEOG' },
          ]}
        />
        <Slider label="ICA: remove components with |r| with VEOG or HEOG above" value={icaThresh} min={0.1} max={0.9} step={0.05} onChange={setIcaThresh} />
        <Segmented
          label="Channel"
          value={chName}
          onChange={setChName}
          options={[
            { value: 'Fz', label: 'Fz' },
            { value: 'Cz', label: 'Cz' },
          ]}
        />
      </div>
      {!res ? (
        <p className="demo-readout">Simulating and fitting ICA…</p>
      ) : (
        <>
          <LinePlot
            x={xs}
            height={260}
            title={`Artifact at ${chName} against VEOG`}
            xLabel="VEOG (µV)"
            yLabel={`Artifact at ${chName} (µV)`}
            series={[
              { y: xs.map((x) => PATTERNS.blink[res.c] * x), label: 'True blink factor', color: 'var(--accent)', dashed: true },
              { y: xs.map((x) => PATTERNS.vsac[res.c] * x), label: 'True saccade factor', color: 'var(--c-choose)', dashed: true },
              { y: xs.map((x) => res.coef * x), label: 'Regression factor', color: 'var(--c-pitfall)' },
            ]}
            dots={[
              ...res.blinkDots.map((d) => ({ ...d, color: 'var(--accent)' })),
              ...res.saccDots.map((d) => ({ ...d, color: 'var(--c-choose)' })),
            ]}
          />
          <Legend
            items={[
              { label: `Blink samples (true factor ${fmt(PATTERNS.blink[res.c], 2)})`, color: 'var(--accent)' },
              { label: `Saccade samples (true factor ${fmt(PATTERNS.vsac[res.c], 2)})`, color: 'var(--c-choose)' },
              { label: `Regression factor ${fmt(res.coef, 2)}`, color: 'var(--c-pitfall)' },
            ]}
          />
          <table className="demo-table">
            <thead>
              <tr>
                <th>Share of the artifact left at {chName}</th>
                <th>Blinks</th>
                <th>Vertical saccades</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Regression ({reg === 'veog' ? 'VEOG' : 'VEOG + HEOG'})</td>
                <td>{pct(res.reg.blink)}</td>
                <td>{pct(res.reg.sacc)}</td>
              </tr>
              <tr>
                <td>ICA ({res.exclude.length} components removed)</td>
                <td>{pct(res.ica.blink)}</td>
                <td>{pct(res.ica.sacc)}</td>
              </tr>
            </tbody>
          </table>
          <p className="demo-readout">0% = removed exactly; +100% = untouched; negative = over-corrected (the opposite of the artifact subtracted).</p>
        </>
      )}
      <CodeBlock
        code={plochlCode({ blinkRate, saccadeRate, stimBlinks: 0, muscleRate: 0, leak: 0, withHeog: reg === 'both', icaThresh })}
        note="MNE's EOGRegression and ICA on a NumPy version of the simulation (its random numbers, and so the exact values, differ from the demo's; the script prints the values for Fz). The demo's ICA is a FastICA fitted on every fourth sample."
      />
    </div>
  );
}
