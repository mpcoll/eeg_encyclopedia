/**
 * The compare-corrections arena: simulated group studies (noise with the real between-participant
 * covariance of ERP CORE difference waves, 28 channels × 0–500 ms) with a planted effect of known
 * extent, analysed with eight corrections that share the same sign flips. Tallies, per correction,
 * how often anything outside the effect is declared significant, how often the effect is detected,
 * how much of it is found, the share of false points among significant ones and how often the first
 * significant time precedes the true onset; and shows the first experiment's map.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { ttest1samp, Workspace } from '../../../lib/dsp/tfce';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import {
  CC_LABEL,
  CC_METHODS,
  CC_SCENARIOS,
  correctAll,
  effectShape,
  emptyTally,
  noiseModel,
  onsetIndex,
  simulate,
  tally,
  type CcMethod,
  type CcScenario,
  type CcTally,
  type NoiseModel,
} from './ccSim';
import { arenaCode } from './code/compareCorrections';
import TFChanTime from './TFChanTime';
import { DISPLAY_ORDER, ERPCORE_CREDIT, loadDiff } from './tfShared';

const N_PERM = 100;
const STEP = 0.2;
const BATCH = 2;
const N_KEEP = 12;

interface Run {
  key: string;
  done: number;
  tallies: Record<CcMethod, CcTally>;
  /** The first experiments' t maps and masks, for the map. */
  first: { t: Float64Array; masks: Record<CcMethod, Uint8Array> }[];
}

const pct = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : '–');

export default function CCArena() {
  const [nm, setNm] = useState<NoiseModel | null>(null);
  const [scenario, setScenario] = useState<CcScenario>('long');
  const [n, setN] = useState('20');
  const [amp, setAmp] = useState(1);
  const [nExp, setNExp] = useState('100');
  const [show, setShow] = useState<CcMethod>('clu05');
  const [expIdx, setExpIdx] = useState(1);
  const [run, setRun] = useState<Run | null>(null);
  const runRef = useRef(0);

  useEffect(() => {
    let live = true;
    loadDiff('n170').then((d) => live && setNm(noiseModel(d)));
    return () => {
      live = false;
    };
  }, []);

  const shape = useMemo(() => (nm ? effectShape(nm, scenario) : null), [nm, scenario]);
  const key = `${scenario}|${n}|${amp}|${nExp}`;

  useEffect(() => {
    if (!nm || !shape) return;
    const id = ++runRef.current;
    const total = Number(nExp);
    const nSub = Number(n);
    const on = onsetIndex(shape, nm.nCh);
    const tallies = Object.fromEntries(CC_METHODS.map((m) => [m, emptyTally()])) as Record<CcMethod, CcTally>;
    const ws = new Workspace(shape.length);
    let done = 0;
    const first: Run['first'] = [];
    setRun({ key, done: 0, tallies, first: [] });
    const step = () => {
      if (runRef.current !== id) return;
      const end = Math.min(total, done + BATCH);
      for (let e = done; e < end; e++) {
        const X = simulate(nm, shape, amp, nSub, 1000 + e);
        const masks = correctAll(X, nm.G, { nPerm: N_PERM, step: STEP, seed: 5000 + e }, ws);
        for (const m of CC_METHODS) tally(tallies[m], masks[m], shape, nm.nCh, on);
        if (e < N_KEEP) first.push({ t: ttest1samp(X), masks });
      }
      done = end;
      setRun({ key, done, tallies: { ...tallies }, first: [...first] });
      if (done < total) setTimeout(step, 0);
    };
    const timer = setTimeout(step, 30);
    return () => {
      clearTimeout(timer);
      runRef.current++;
    };
  }, [nm, shape, key, amp, n, nExp]);

  const sc = CC_SCENARIOS.find((s) => s.value === scenario)!;
  const isNull = scenario === 'null' || amp === 0;
  const truth = shape && !isNull ? Uint8Array.from(shape, (v) => (v > 0 ? 1 : 0)) : null;
  const r = run && run.key === key ? run : null;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Planted effect"
          options={CC_SCENARIOS.map((s) => ({
            value: s.value,
            label: s.label,
          }))}
          value={scenario}
          onChange={setScenario}
        />
        <Segmented label="Participants" options={['12', '20', '32'].map((v) => ({ value: v, label: v }))} value={n} onChange={setN} />
        <Slider label="Effect size × " value={amp} min={0} max={2} step={0.25} onChange={setAmp} />
        <Segmented label="Experiments" options={['50', '100', '200'].map((v) => ({ value: v, label: v }))} value={nExp} onChange={setNExp} />
      </div>
      {r && nm ? (
        <>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table" style={{ fontSize: '0.85rem' }}>
              <thead>
                <tr>
                  <th>correction</th>
                  <th title="Experiments with at least one significant point outside the true effect (the FWER when there is no effect)">anything false</th>
                  <th title="Experiments with at least one significant point inside the true effect (familywise power)">effect detected</th>
                  <th title="Mean share of the true effect's points that are significant">effect found</th>
                  <th title="Mean share of significant points that are outside the true effect, in experiments with a discovery">false share</th>
                  <th title="Experiments with a discovery whose first significant time point precedes the true onset">too early</th>
                </tr>
              </thead>
              <tbody>
                {CC_METHODS.map((m) => {
                  const x = r.tallies[m];
                  return (
                    <tr key={m} style={m === show ? { fontWeight: 600 } : undefined} onClick={() => setShow(m)}>
                      <td>{CC_LABEL[m]}</td>
                      <td>{pct(x.anyFalse, x.experiments)}</td>
                      <td>{isNull ? '–' : pct(x.anyTrue, x.experiments)}</td>
                      <td>{isNull ? '–' : pct(x.sensSum, x.experiments)}</td>
                      <td>{pct(x.fdpSum, x.nDisc)}</td>
                      <td>{isNull ? '–' : pct(x.early, x.nDisc)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="demo-readout">
            <span>{r.done < Number(nExp) ? `running… ${r.done} of ${nExp} experiments` : `${nExp} experiments done`}</span>
            <span>
              effect:{' '}
              <b>
                {isNull ? 'none' : sc.text}
                {!isNull && amp !== 1 ? ` (× ${amp})` : ''}
              </b>
            </span>
          </div>
          <div className="demo-controls">
            <Segmented
              label="Map"
              options={CC_METHODS.map((m) => ({
                value: m,
                label: CC_LABEL[m],
              }))}
              value={show}
              onChange={setShow}
            />
            <Slider label="Experiment" value={expIdx} min={1} max={N_KEEP} step={1} onChange={setExpIdx} />
          </div>
          {r.first[expIdx - 1] && (
            <TFChanTime
              values={r.first[expIdx - 1].t}
              nCh={nm.nCh}
              channels={nm.channels}
              order={DISPLAY_ORDER}
              times={nm.times}
              mask={Array.from(r.first[expIdx - 1].masks[show], (v) => v === 1)}
              truth={truth ? Array.from(truth, (v) => v === 1) : null}
              colorbarLabel="t"
              title={`Experiment ${expIdx}, ${n} participants: t map; solid outline = significant (${CC_LABEL[show]}), dashed = true effect`}
              height={400}
            />
          )}
          <p className="demo-note">
            Simulated data. Each participant’s noise is a random Gaussian combination of the 37 real ERP CORE N170 residuals (each participant’s faces − cars difference minus the
            group mean), so it has their covariance over 28 channels × 33 time points (0–500 ms, 64 Hz). The effect is planted in units of the noise SD at each point (d
            <sub>z</sub>). One-sample t-tests at 924 points; uncorrected and Bonferroni, Holm and Benjamini–Hochberg on parametric p-values; maxT, cluster mass (cluster-forming
            thresholds two-sided p &lt; .05 and &lt; .001) and TFCE (E = 0.5, H = 2, step 0.2) with the same {N_PERM} sign flips per experiment (the observed data included). Click
            a row or choose a correction to see its map in any of the first 12 experiments. {ERPCORE_CREDIT}
          </p>
        </>
      ) : (
        <p className="demo-note">Loading ERP CORE…</p>
      )}
      <CodeBlock code={arenaCode(scenario, Number(n), amp)} title="Python: the same arena (numpy, statsmodels, MNE)" />
    </div>
  );
}
