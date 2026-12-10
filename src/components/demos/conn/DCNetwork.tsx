/**
 * Three simulated nodes, X → Y → Z with an optional direct X → Z: pairwise vs conditional Granger
 * causality, and PDC / DTF spectra of the fitted MVAR model against the true ones.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import DCGraph from './DCGraph';
import { DC_SFREQ, analyzeNetwork, simulateNetwork, trueModel } from './dcSim';
import { dtf, pdc } from '../../../lib/dsp/directed';
import { dcNetworkCode } from './code/directedConnectivity';

const NAMES = ['X', 'Y', 'Z'];
const FREQS = Array.from({ length: 101 }, (_, i) => i * 0.5);
type Pair = 'xz' | 'zx' | 'xy' | 'yx' | 'yz' | 'zy';
const PAIRS: Record<Pair, [number, number]> = { xz: [2, 0], zx: [0, 2], xy: [1, 0], yx: [0, 1], yz: [2, 1], zy: [1, 2] }; // [target, source]

export default function DCNetwork() {
  const [xy, setXy] = useState(0.1);
  const [yz, setYz] = useState(0.1);
  const [xz, setXz] = useState(0);
  const [duration, setDuration] = useState(20);
  const [seed, setSeed] = useState(1);
  const [pair, setPair] = useState<Pair>('xz');

  const sim = useMemo(() => simulateNetwork({ xy, yz, xz }, duration, seed), [xy, yz, xz, duration, seed]);
  const res = useMemo(() => analyzeNetwork(sim.data, null), [sim]);
  const spectra = useMemo(() => {
    const truth = trueModel(sim.A, 3);
    return { pdc: pdc(res.model, FREQS, DC_SFREQ), dtf: dtf(res.model, FREQS, DC_SFREQ), tpdc: pdc(truth, FREQS, DC_SFREQ), tdtf: dtf(truth, FREQS, DC_SFREQ) };
  }, [sim, res]);
  const [t, s] = PAIRS[pair];
  const k = t * 3 + s;
  const truth: [number, number][] = [];
  if (xy > 0) truth.push([1, 0]);
  if (yz > 0) truth.push([2, 1]);
  if (xz > 0) truth.push([2, 0]);
  const i10 = FREQS.indexOf(10);
  const max = Math.max(0.3, ...res.pairwise, ...res.conditional);

  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">Pairwise GC (each pair alone)</div>
          <DCGraph names={NAMES} values={res.pairwise} chance={res.chance} title="Pairwise Granger causality between X, Y and Z" max={max} truth={truth} />
        </div>
        <div>
          <div className="demo-panel-title">Conditional GC (given the third node)</div>
          <DCGraph names={NAMES} values={res.conditional} chance={res.chance} title="Conditional Granger causality between X, Y and Z" max={max} truth={truth} />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>above chance (95%)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>dashed: below chance</span>
        <span>grey halo: a true connection</span>
      </div>
      <div className="demo-controls">
        <Segmented
          label="Spectra for"
          options={(Object.keys(PAIRS) as Pair[]).map((p) => ({ value: p, label: `${NAMES[PAIRS[p][1]]}→${NAMES[PAIRS[p][0]]}` }))}
          value={pair}
          onChange={setPair}
        />
      </div>
      <div className="demo-panel-title">
        PDC and DTF from {NAMES[s]} to {NAMES[t]} (solid: fitted model; dashed: true model)
      </div>
      <LinePlot
        x={FREQS}
        series={[
          { y: spectra.pdc.map((m) => m[k]), color: 'var(--accent)', label: 'PDC' },
          { y: spectra.tpdc.map((m) => m[k]), color: 'var(--accent)', dashed: true },
          { y: spectra.dtf.map((m) => m[k]), color: 'var(--c-pitfall)', label: 'DTF' },
          { y: spectra.tdtf.map((m) => m[k]), color: 'var(--c-pitfall)', dashed: true },
        ]}
        yDomain={[0, 1]}
        height={240}
        width={560}
        xLabel="Frequency (Hz)"
        yLabel="PDC, DTF"
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>PDC (share of {NAMES[s]}’s outflow)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>DTF (share of {NAMES[t]}’s inflow)</span>
      </div>
      <div className="demo-controls">
        <Slider label="Coupling X → Y" value={xy} min={0} max={0.3} step={0.02} format={(v) => v.toFixed(2)} onChange={setXy} />
        <Slider label="Coupling Y → Z" value={yz} min={0} max={0.3} step={0.02} format={(v) => v.toFixed(2)} onChange={setYz} />
        <Slider label="Direct coupling X → Z" value={xz} min={0} max={0.3} step={0.02} format={(v) => v.toFixed(2)} onChange={setXz} />
        <Slider label="Recording length" value={duration} min={5} max={60} step={5} unit="s" onChange={setDuration} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New simulation</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>model order (BIC) <b>{res.p}</b></span>
        <span>chance level (95%) <b>{fmt(res.chance, 2)}</b></span>
        <span>{NAMES[s]}→{NAMES[t]}: pairwise <b>{fmt(res.pairwise[k], 2)}</b>, conditional <b>{fmt(res.conditional[k], 2)}</b></span>
        <span>at 10 Hz: PDC <b>{fmt(spectra.pdc[i10][k], 2)}</b>, DTF <b>{fmt(spectra.dtf[i10][k], 2)}</b></span>
      </div>
      <CodeBlock code={dcNetworkCode({ xy, yz, xz, duration, seed, pair: PAIRS[pair] })} title="Python: the same simulation (the browser’s random numbers), GC by least squares, order by statsmodels" />
    </div>
  );
}
