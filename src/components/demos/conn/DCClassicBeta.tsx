/**
 * Classic result (Brovelli et al. 2004), simulated: a beta-band network S1 → M1, S1 → 7b,
 * 7b → M1. Coherence is symmetric; spectral Granger causality separates the two directions.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import DCGraph from './DCGraph';
import { BETA_DEFAULT, BETA_NAMES, DC_SFREQ, analyzeNetwork, simulateBeta } from './dcSim';
import { fitVar, spectralGranger, spectralMatrix } from '../../../lib/dsp/directed';
import { dcBetaCode } from './code/directedConnectivity';

const FREQS = Array.from({ length: 99 }, (_, i) => 1 + i * 0.5);
const DURATION = 30;

export default function DCClassicBeta() {
  const [m1s1, setM1s1] = useState(0);
  const [seed, setSeed] = useState(1);
  const sim = useMemo(() => simulateBeta({ ...BETA_DEFAULT, m1s1 }, DURATION, seed), [m1s1, seed]);
  const res = useMemo(() => {
    const net = analyzeNetwork(sim.data, null);
    const pairModel = fitVar([sim.data], net.p, { picks: [0, 1] });
    const sg = spectralGranger(pairModel, FREQS, DC_SFREQ); // x = S1, y = M1
    const coh = FREQS.map((f) => {
      const S = spectralMatrix(net.model, f, DC_SFREQ);
      return Math.hypot(S.re[1], S.im[1]) / Math.sqrt(S.re[0] * S.re[4]);
    });
    return { net, s1m1: Array.from(sg.xToY), m1s1: Array.from(sg.yToX), coh };
  }, [sim]);
  const i20 = FREQS.indexOf(20);
  const truth: [number, number][] = [
    [1, 0],
    [2, 0],
    [1, 2],
    ...(m1s1 > 0 ? ([[0, 1]] as [number, number][]) : []),
  ];
  const top = Math.max(1, ...res.s1m1, ...res.m1s1);
  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">Conditional GC between the three sites</div>
          <DCGraph names={BETA_NAMES} values={res.net.conditional} chance={res.net.chance} title="Conditional Granger causality between S1, M1 and area 7b" max={0.15} truth={truth} />
        </div>
        <div>
          <div className="demo-panel-title">S1 and M1: coherence and spectral GC (pairwise)</div>
          <LinePlot
            x={FREQS}
            series={[
              { y: res.coh, color: 'var(--c-choose)', dashed: true },
              { y: res.s1m1, color: 'var(--accent)' },
              { y: res.m1s1, color: 'var(--c-pitfall)' },
            ]}
            yDomain={[0, top]}
            height={250}
            width={420}
            xLabel="Frequency (Hz)"
            yLabel="Coherence, GC"
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>coherence (no direction)</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>GC S1 → M1</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>GC M1 → S1</span>
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Feedback M1 → S1" value={m1s1} min={0} max={0.12} step={0.02} format={(v) => v.toFixed(2)} onChange={setM1s1} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New simulation</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>at 20 Hz: coherence <b>{fmt(res.coh[i20], 2)}</b>, GC S1 → M1 <b>{fmt(res.s1m1[i20], 2)}</b>, M1 → S1 <b>{fmt(res.m1s1[i20], 2)}</b></span>
        <span>model order (BIC) <b>{res.net.p}</b>; chance level of time-domain GC <b>{fmt(res.net.chance, 3)}</b></span>
      </div>
      <CodeBlock code={dcBetaCode({ m1s1, seed, duration: DURATION })} title="Python: the same simulation, coherence and spectral Granger causality from the fitted VAR" />
    </div>
  );
}
