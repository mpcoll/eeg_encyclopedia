/** Check a digitization: a recording with a typical mistake, and three checks that find it. */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from './designPlots';
import { TopView, type Mark } from './digPlots';
import { loadDigHead, type LoadedHead } from '../../../lib/data/digHead';
import { checkSim, SCENARIO_INFO, type Scenario } from '../../../lib/dsp/digSim';
import { checkCode } from './code/digitization';

const LABELS: Record<Scenario, string> = {
  clean: 'Clean',
  skip: 'Skipped C3',
  double: 'FC1 twice',
  swap: 'CP1 ↔ CP2',
  lifted: 'Stylus off F6',
  moved: 'Head moved',
};

export default function DGCheck() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [head, setHead] = useState<LoadedHead | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadDigHead().then(setHead, (e) => setError(String(e?.message ?? e)));
  }, [ready]);
  const [scenario, setScenario] = useState<Scenario>('skip');
  const [threshold, setThreshold] = useState(12);
  const params = { scenario, threshold, seed: 2 };
  const res = useMemo(() => (head ? checkSim(head, head.grid, params) : null), [head, scenario, threshold]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<Scenario>
        label="What happened during the digitization"
        options={(Object.keys(LABELS) as Scenario[]).map((v) => ({ value: v, label: LABELS[v] }))}
        value={scenario}
        onChange={setScenario}
      />
      <Slider label="Flag electrodes farther than this from the template" value={threshold} min={5} max={25} step={1} unit=" mm" onChange={setThreshold} />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!head || !res) return <div>{controls}<p className="demo-readout">Loading the template head…</p></div>;

  const flaggedSet = new Set(res.flagged.map((f) => f.index));
  const marks: Mark[] = [];
  head.pos.forEach((p) => marks.push({ p, hollow: true, r: 3, color: 'var(--text-muted)' }));
  head.pos.forEach((p, e) => {
    const m = res.mapped[e];
    if (!m) return;
    const bad = flaggedSet.has(e);
    // flagged: an arrow from the template position to where the labelled point landed
    marks.push(bad ? { p, q: m, r: 0.1, color: 'var(--c-pitfall)' } : { p: m, r: 2.2, color: 'var(--accent)' });
    if (bad) marks.push({ p: m, r: 2.6, color: 'var(--c-pitfall)' });
  });
  const firstFlags = res.flagged.slice(0, 3).map((f) => f.index);
  firstFlags.forEach((e) => res.mapped[e] && marks.push({ p: res.mapped[e]!, r: 0.1, color: 'var(--c-pitfall)', label: head.names[e] }));

  // residual in recording order
  const order = res.points.filter((pt) => pt.label !== null).map((pt) => head.names.indexOf(pt.label!));
  const x = order.map((_, i) => i + 1);
  const y = order.map((e) => Math.min(res.residual[e] ?? NaN, 60));
  const sDup = res.duplicates.length;

  return (
    <div>
      {controls}
      <p className="demo-readout">
        <span>{SCENARIO_INFO[scenario]}</span>
      </p>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">After the fit to the template, from above</div>
          <TopView head={head} marks={marks} ariaLabel="Digitized electrodes compared with the template" />
        </div>
        <div>
          <div className="demo-panel-title">Distance to the template, in recording order</div>
          <LinePlot
            x={x}
            series={[
              { y, label: 'distance (mm)', color: 'var(--accent)' },
              { y: x.map(() => threshold), label: 'threshold', color: 'var(--c-pitfall)', dashed: true },
            ]}
            dots={order.map((e, i) => ({ x: i + 1, y: Math.min(res.residual[e] ?? 0, 60), color: flaggedSet.has(e) ? 'var(--c-pitfall)' : 'var(--accent)' }))}
            yDomain={[0, 60]}
            xDomain={[1, 86]}
            xLabel="point number (Fp1 … I2)"
            yLabel="mm"
            height={300}
            width={400}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>template position (circle)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>digitized, within the threshold</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>flagged (arrow from its template position)</span>
      </div>
      <p className="demo-readout">
        <span>
          {res.points.length} points for {head.names.length} labels
          {res.missing.length ? `; no point for ${res.missing.join(', ')}` : ''}
          {res.extra ? `; ${res.extra} point${res.extra > 1 ? 's' : ''} left over` : ''}
        </span>
        <span>
          check 1, points closer than 3 mm: <b>{sDup === 0 ? 'none' : res.duplicates.map(([i, j, d]) => `points ${i + 1} and ${j + 1} (${d.toFixed(1)} mm)`).join('; ')}</b>
        </span>
        <span>
          checks 2 and 3, flagged: <b>{res.flagged.length === 0 ? 'none' : `${res.flagged.length}`}</b>
          {res.flagged.length > 0 &&
            ` (${res.flagged
              .slice(0, 6)
              .map((f) => `${head.names[f.index]}: ${f.reason}`)
              .join('; ')}${res.flagged.length > 6 ? '; …' : ''})`}
        </span>
        <span>
          fit: scale {res.T.s.toFixed(3)}, {res.nInliers} of {order.length} electrodes used
        </span>
      </p>
      <p className="demo-note">
        Model: a participant whose head is the template stretched 5% left–right and 2% shorter top–bottom, with 1 mm of random error per
        coordinate, digitized in the order Fp1, Fpz, Fp2, AF9 … I2 (front to back, left to right) after the three fiducials, in a frame turned
        30° from the head’s. Checks: (1) two points closer than 3 mm; (2) a rotation, translation and single scale that bring the points onto the
        template, started from the fiducials alone (so that the labels cannot pull it) and refitted three times with the fiducials and the
        electrodes within the threshold, then every electrode still farther than the threshold; (3) electrodes more than 10 mm from the template
        scalp after that fit. Even a clean digitization is a few millimetres from the template (here a median of 2.6 mm), because heads differ.
      </p>
      <CodeBlock title="Run the same checks in Python" code={checkCode(params)} />
    </div>
  );
}
