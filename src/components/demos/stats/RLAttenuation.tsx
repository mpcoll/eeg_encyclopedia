/**
 * Simulated: how unreliable scores attenuate a correlation between an EEG measure and a
 * questionnaire. Many studies of n participants draw true scores with correlation rTrue, add
 * measurement error that sets each reliability, and compute the observed correlation.
 */
import { useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { attenuate, pearson } from '../../../lib/dsp/reliability';
import { pTwoSided } from '../../../lib/dsp/stats';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { attenuationCode } from './code/reliability';

const N_STUDIES = 1000;
const BIN = 0.05;
const EDGES = Array.from({ length: 41 }, (_, i) => -1 + i * BIN);

export default function RLAttenuation() {
  const [rTrue, setRTrue] = useState(0.4);
  const [relX, setRelX] = useState(0.5);
  const [relY, setRelY] = useState(0.8);
  const [n, setN] = useState(40);
  const [seed, setSeed] = useState(1);

  const sim = useMemo(() => {
    const g = gaussian(rng(seed));
    const rs: number[] = [];
    const ps: number[] = [];
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    const c = Math.sqrt(1 - rTrue * rTrue);
    for (let k = 0; k < N_STUDIES; k++) {
      for (let i = 0; i < n; i++) {
        const t1 = g();
        const t2 = rTrue * t1 + c * g();
        x[i] = Math.sqrt(relX) * t1 + Math.sqrt(1 - relX) * g();
        y[i] = Math.sqrt(relY) * t2 + Math.sqrt(1 - relY) * g();
      }
      const r = pearson(x, y);
      const t = (r * Math.sqrt(n - 2)) / Math.sqrt(Math.max(1e-12, 1 - r * r));
      rs.push(r);
      ps.push(pTwoSided(t, n - 2));
    }
    return { rs, ps };
  }, [rTrue, relX, relY, n, seed]);

  const expected = attenuate(rTrue, relX, relY);
  const sig = sim.rs.filter((_, i) => sim.ps[i] < 0.05 && sim.rs[i] > 0);
  const sigNeg = sim.rs.filter((_, i) => sim.ps[i] < 0.05 && sim.rs[i] < 0).length;
  const meanR = sim.rs.reduce((a, b) => a + b, 0) / sim.rs.length;
  const meanSig = sig.length ? sig.reduce((a, b) => a + b, 0) / sig.length : NaN;
  const centres = EDGES.slice(0, -1).map((e) => e + BIN / 2);
  const counts = centres.map(() => 0);
  const countsSig = centres.map(() => 0);
  sim.rs.forEach((r, i) => {
    const b = Math.min(centres.length - 1, Math.max(0, Math.floor((r + 1) / BIN)));
    counts[b]++;
    if (sim.ps[i] < 0.05) countsSig[b]++;
  });
  // Draw histograms as step lines
  const stepX: number[] = [];
  const stepAll: number[] = [];
  const stepSig: number[] = [];
  centres.forEach((cx, i) => {
    stepX.push(cx - BIN / 2, cx + BIN / 2);
    stepAll.push(counts[i], counts[i]);
    stepSig.push(countsSig[i], countsSig[i]);
  });

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True correlation" value={rTrue} min={0} max={0.8} step={0.05} format={(v) => v.toFixed(2)} onChange={setRTrue} />
        <Slider label="Reliability of the EEG score" value={relX} min={0.1} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setRelX} />
        <Slider label="Reliability of the questionnaire" value={relY} min={0.3} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setRelY} />
        <Slider label="Participants per study" value={n} min={10} max={300} step={10} onChange={setN} />
        <div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            Run {N_STUDIES} new studies
          </button>
        </div>
      </div>
      <LinePlot
        x={stepX}
        xDomain={[-0.6, 1]}
        height={230}
        xLabel="Observed correlation"
        yLabel="Studies"
        series={[
          { y: stepAll, color: 'var(--text-muted)', label: 'All studies' },
          { y: stepSig, color: 'var(--accent)', label: 'p < .05' },
        ]}
        vlines={[
          { x: rTrue, label: 'true', color: 'var(--text)' },
          { x: expected, label: 'expected', color: 'var(--c-pitfall)' },
        ]}
      />
      <p className="demo-note">
        Distribution of the observed correlation over {N_STUDIES} simulated studies (grey), and of those with p &lt; .05 (blue). Lines: the true correlation between the underlying traits, and the expected observed correlation r × √(reliability EEG × reliability
        questionnaire).
      </p>
      <div className="demo-readout">
        <span>
          Expected observed r = <b>{expected.toFixed(2)}</b> (true {rTrue.toFixed(2)}); mean over studies {meanR.toFixed(2)}. <b>{Math.round((100 * sig.length) / N_STUDIES)}%</b>{' '}
          of studies find a significant positive correlation
          {sigNeg ? ` and ${Math.round((100 * sigNeg) / N_STUDIES)}% a significant negative one` : ''}. The significant ones report a mean r of{' '}
          <b>{Number.isFinite(meanSig) ? meanSig.toFixed(2) : '–'}</b>
          {Number.isFinite(meanSig) && expected > 0 ? ` (${(meanSig / expected).toFixed(1)} × the expected value)` : ''}. Correcting the average for attenuation gives{' '}
          {(meanR / Math.sqrt(relX * relY)).toFixed(2)}.
        </span>
      </div>
      <CodeBlock code={attenuationCode({ rTrue, relX, relY, n, nStudies: N_STUDIES })} note="numpy and scipy; the random draws differ from the demo’s, so the percentages agree to within a few points." />
    </div>
  );
}
