/**
 * Real data: EOG regression on the 'typical' ERP CORE excerpt. Propagation factors are fitted on the
 * whole excerpt as MNE's EOGRegression does (every channel demeaned, least squares of each scalp
 * channel on the EOG channels) and subtracted. The VEOG can be the bipolar derivation the authors
 * used (VEOG_lower - FP2, which contains FP2's EEG) or the lower electrode alone against P9/P10.
 */
import { useEffect, useMemo, useState } from 'react';
import { corr, eogRegressionApply, eogRegressionFit } from '../../../lib/dsp/artifactCorrection';
import CodeBlock from '../CodeBlock';
import { Checkbox, LinePlot, Segmented, fmt } from '../ui';
import { loadReal, type RealData } from './acReal';
import { Legend, StackedTraces } from './acTraces';
import { regressionCode } from './code/artifactCorrection';

type Veog = 'bipolar' | 'lower';
type View = 'blink' | 'saccade';
const SHOW = ['FP1', 'F7', 'Fz', 'F8', 'Cz', 'Pz'];
const TABLE = ['FP1', 'F7', 'Fz', 'F8', 'Cz', 'Pz'];
const WINDOWS: Record<View, number> = { blink: 17.5, saccade: 5.3 };
const WIN = 5;

/** Blink-locked average (-0.5 to 0.5 s, baseline -0.5 to -0.3 s) of one signal. */
function blinkLocked(x: Float64Array, blinks: number[], sfreq: number): number[] {
  const h = Math.round(0.5 * sfreq);
  const nb = Math.round(0.2 * sfreq);
  const out = new Float64Array(2 * h + 1);
  let k = 0;
  for (const b of blinks) {
    if (b - h < 0 || b + h >= x.length) continue;
    let m = 0;
    for (let j = 0; j < nb; j++) m += x[b - h + j];
    m /= nb;
    for (let j = 0; j <= 2 * h; j++) out[j] += x[b - h + j] - m;
    k++;
  }
  return Array.from(out, (v) => v / (k || 1));
}

export default function ACRegression() {
  const [ready, setReady] = useState(false);
  const [data, setData] = useState<RealData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [veog, setVeog] = useState<Veog>('bipolar');
  const [withHeog, setWithHeog] = useState(true);
  const [view, setView] = useState<View>('blink');
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (ready) loadReal().then(setData).catch((e) => setErr(String(e)));
  }, [ready]);

  const res = useMemo(() => {
    if (!data) return null;
    const v = veog === 'bipolar' ? data.veog : data.veogLower;
    const eog = withHeog ? [v, data.heog] : [v];
    const coef = eogRegressionFit([{ eeg: data.eeg, eog }]);
    const clean = eogRegressionApply(coef, data.eeg, eog);
    const iFp = data.channels.indexOf('FP1');
    const iFz = data.channels.indexOf('Fz');
    const before = blinkLocked(data.eeg[iFp], data.blinks, data.sfreq);
    const after = blinkLocked(clean[iFp], data.blinks, data.sfreq);
    const fzBefore = blinkLocked(data.eeg[iFz], data.blinks, data.sfreq);
    const fzAfter = blinkLocked(clean[iFz], data.blinks, data.sfreq);
    return {
      coef,
      clean,
      before,
      after,
      fzBefore,
      fzAfter,
      peakBefore: Math.max(...before),
      peakAfter: after[before.indexOf(Math.max(...before))],
      rBefore: corr(data.eeg[iFp], data.veog),
      rAfter: corr(clean[iFp], data.veog),
    };
  }, [data, veog, withHeog]);

  const sf = data?.sfreq ?? 256;
  const t0 = WINDOWS[view];
  const i0 = Math.round(t0 * sf);
  const i1 = i0 + Math.round(WIN * sf);
  const idx = data ? SHOW.map((c) => data.channels.indexOf(c)) : [];
  const lagT = res ? res.before.map((_, j) => 1000 * (j / sf - 0.5)) : [];

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="VEOG"
          value={veog}
          onChange={setVeog}
          options={[
            { value: 'bipolar', label: 'VEOG_lower − FP2 (bipolar)' },
            { value: 'lower', label: 'VEOG_lower vs P9/P10' },
          ]}
        />
        <Checkbox label="Include HEOG as a second regressor" checked={withHeog} onChange={setWithHeog} />
        <Segmented
          label="Window"
          value={view}
          onChange={setView}
          options={[
            { value: 'blink', label: 'Blinks during the task' },
            { value: 'saccade', label: 'Saccades in a break' },
          ]}
        />
      </div>
      {err && <p className="demo-note">Could not load the data: {err}</p>}
      {!data || !res ? (
        !err && <p className="demo-readout">Loading the recording (2.5 MB)…</p>
      ) : (
        <>
          <Legend
            items={[
              { label: 'Recorded (P9/P10 reference, 0.1 Hz high-pass)', color: 'var(--text-muted)' },
              { label: 'After regression', color: 'var(--accent)' },
            ]}
          />
          <StackedTraces
            channels={[...SHOW, 'VEOG', 'HEOG']}
            t0={t0}
            sfreq={sf}
            spacing={140}
            scaleUv={100}
            layers={[
              {
                label: 'Recorded',
                color: 'var(--text-muted)',
                rows: [...idx.map((c) => data.eeg[c].subarray(i0, i1)), (veog === 'bipolar' ? data.veog : data.veogLower).subarray(i0, i1), data.heog.subarray(i0, i1)],
              },
              { label: 'After', color: 'var(--accent)', rows: idx.map((c) => res.clean[c].subarray(i0, i1)) },
            ]}
          />
          <div>
            <div>
              <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
                <table className="demo-table">
                  <thead>
                    <tr>
                      <th>Channel</th>
                      <th>VEOG factor</th>
                      {withHeog && <th>HEOG factor</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {TABLE.map((ch) => {
                      const c = data.channels.indexOf(ch);
                      return (
                        <tr key={ch}>
                          <td>{ch}</td>
                          <td>{fmt(res.coef[c][0], 2)}</td>
                          {withHeog && <td>{fmt(res.coef[c][1], 2)}</td>}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="demo-readout">
                Blink-locked peak at FP1 ({data.blinks.length} blinks): <b>{fmt(res.peakBefore, 3)} µV</b> before, <b>{fmt(res.peakAfter, 2)} µV</b> after ·
                correlation of FP1 with the bipolar VEOG: <b>{res.rBefore.toFixed(2)}</b> before, <b>{Math.abs(res.rAfter) < 0.005 ? '0.00' : res.rAfter.toFixed(2)}</b> after
              </p>
            </div>
            <LinePlot
              x={lagT}
              height={220}
              title="Blink-locked average"
              xLabel="Time from blink peak (ms)"
              yLabel="µV"
              series={[
                { y: res.before, label: 'FP1 before', color: 'var(--text-muted)' },
                { y: res.after, label: 'FP1 after', color: 'var(--accent)' },
                { y: res.fzBefore, label: 'Fz before', color: 'var(--text-muted)', dashed: true },
                { y: res.fzAfter, label: 'Fz after', color: 'var(--c-decide)', dashed: true },
              ]}
            />
          </div>
          <Legend
            items={[
              { label: 'FP1 before', color: 'var(--text-muted)' },
              { label: 'FP1 after', color: 'var(--accent)' },
              { label: 'Fz before', color: 'var(--text-muted)', dashed: true },
              { label: 'Fz after', color: 'var(--c-decide)', dashed: true },
            ]}
          />
        </>
      )}
      <CodeBlock
        code={regressionCode({ veog, withHeog })}
        note="Downloads participant 13's raw recording (about 67 MB) from OSF. MNE's EOGRegression fitted on the whole excerpt; the blink-locked averages use the same blink detection as the demo."
      />
    </div>
  );
}
