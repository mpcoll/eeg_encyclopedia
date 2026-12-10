/**
 * Real trial noise, simulated effect: power of a within-participant comparison as a function of the
 * number of trials and participants (ERP CORE P3 frequent trials at Pz as the noise).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, meanInWindow, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { powerGrid } from '../../../lib/dsp/designPower';
import { powerCode } from './code/experimentalDesign';

const WIN: [number, number] = [300, 600];
const TRIALS = [5, 10, 15, 20, 30, 40, 50, 60];
const PARTS = [8, 12, 16, 20, 24, 32, 40, 48, 60];
const N_LINES = [12, 24, 48];
const T_LINES = [10, 20, 40];
const COLORS = ['var(--c-decide)', 'var(--accent)', 'var(--c-pitfall)'];

export default function EDPower() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [delta, setDelta] = useState(1);
  const [sdEffect, setSdEffect] = useState(1);
  const [nP, setNP] = useState(24);
  const [nT, setNT] = useState(20);

  const scores = useMemo(() => {
    if (!data) return null;
    return data.subjects.map((s) =>
      s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]).map((x) => meanInWindow(x, data.times, WIN)),
    );
  }, [data]);

  const noise = useMemo(() => {
    if (!scores) return null;
    // RMS over participants of the single-trial SD
    const v = scores.map((y) => {
      const m = y.reduce((a, b) => a + b, 0) / y.length;
      return y.reduce((a, b) => a + (b - m) ** 2, 0) / (y.length - 1);
    });
    return { sdTrial: Math.sqrt(v.reduce((a, b) => a + b, 0) / v.length), nMin: Math.min(...scores.map((y) => y.length)) };
  }, [scores]);

  const curves = useMemo(() => {
    if (!scores) return null;
    const base = { delta, sdEffect, nSims: 300 };
    return {
      byTrials: powerGrid(scores, { ...base, nParticipants: N_LINES, nTrials: TRIALS, seed: 11 }),
      byParts: powerGrid(scores, { ...base, nParticipants: PARTS, nTrials: T_LINES, seed: 12 }),
    };
  }, [scores, delta, sdEffect]);

  const point = useMemo(() => {
    if (!scores) return null;
    return powerGrid(scores, { delta, sdEffect, nParticipants: [nP], nTrials: [nT], nSims: 2000, seed: 13 })[0][0];
  }, [scores, delta, sdEffect, nP, nT]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Effect (µV)" value={delta} min={0} max={4} step={0.25} onChange={setDelta} />
      <Slider label="SD of the effect across participants (µV)" value={sdEffect} min={0} max={4} step={0.25} onChange={setSdEffect} />
      <Slider label="Participants" value={nP} min={8} max={60} step={1} onChange={setNP} />
      <Slider label="Trials per condition" value={nT} min={5} max={60} step={1} onChange={setNT} />
    </div>
  );
  const code = (
    <CodeBlock
      title="The same simulation with NumPy, on the authors' files"
      code={powerCode({ delta, sdEffect, nParticipants: nP, nTrials: nT, subjects: data ? data.subjects.map((s) => s.subject) : [1] })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!scores || !curves || !noise || point === null)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );

  const noisePart = noise.sdTrial * Math.sqrt(2 / nT);
  const sdDiff = Math.sqrt(noisePart ** 2 + sdEffect ** 2);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Power vs trials per condition</div>
          <LinePlot
            x={TRIALS}
            width={400}
            height={220}
            xLabel="Trials per condition"
            yLabel="power"
            yDomain={[0, 1]}
            vlines={[{ x: nT }]}
            series={curves.byTrials.map((row, i) => ({ y: row, color: COLORS[i] }))}
          />
          <div className="demo-legend">
            {N_LINES.map((n, i) => (
              <span key={n} style={{ ['--sw' as string]: COLORS[i] }}>
                {n} participants
              </span>
            ))}
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Power vs participants</div>
          <LinePlot
            x={PARTS}
            width={400}
            height={220}
            xLabel="Participants"
            yLabel="power"
            yDomain={[0, 1]}
            vlines={[{ x: nP }]}
            series={T_LINES.map((_, j) => ({ y: curves.byParts.map((row) => row[j]), color: COLORS[j] }))}
          />
          <div className="demo-legend">
            {T_LINES.map((n, i) => (
              <span key={n} style={{ ['--sw' as string]: COLORS[i] }}>
                {n} trials per condition
              </span>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          power with {nP} participants × {nT} trials: <b>{fmt(point, 2)}</b>
        </span>
        <span>
          SD of the difference scores ≈ <b>{fmt(sdDiff, 2)}</b> µV: trial noise <b>{fmt(noisePart, 2)}</b>, participants <b>{fmt(sdEffect, 2)}</b>
        </span>
        <span>
          single-trial SD <b>{fmt(noise.sdTrial, 3)}</b> µV
        </span>
      </div>
      <p className="demo-note">
        Each simulated experiment draws participants with replacement from the {scores.length} ERP CORE participants, and for each one draws 2 × N of
        their artifact-free frequent trials without replacement (at most {Math.floor(noise.nMin / 2)} per condition, so every participant can supply
        them), splits them into two pseudo-conditions, and adds the effect plus a participant-specific deviation (normal, with the SD set above). The
        score is the mean amplitude from 300 to 600 ms at Pz; the test is a two-sided paired t-test at α = .05. Curves: 300 experiments per point;
        the readout: 2000. The vertical lines mark the current settings.
      </p>
      {code}
    </div>
  );
}
