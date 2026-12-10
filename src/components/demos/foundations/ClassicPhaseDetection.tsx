/**
 * Prestimulus phase predicts detection, simulated after Busch, Dubois & VanRullen (2009): the
 * probability of detecting an identical near-threshold stimulus depends on the phase of an ongoing
 * 5–9 Hz rhythm at stimulus onset. NOT the original data.
 */
import { useEffect, useMemo, useState } from 'react';
import { average } from '../../../lib/dsp/baseline';
import { convolveComplex, morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { analyticFFT, bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { phaseDetectionCode } from './code/evokedInducedOngoing';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -1, 0.6);
const N = TIMES.length;
const MAX_TRIALS = 800;
const FREQ = 7;
const BANK = [morletKernel(SFREQ, FREQ, 4)];
const VIEW: [number, number] = [-0.5, 0.3];
const I_ZERO = TIMES.findIndex((t) => t >= 0);
const N_BINS = 8;

const SIM = (() => {
  const rand = rng(11);
  const randn = gaussian(rand);
  return Array.from({ length: MAX_TRIALS }, () => {
    const rhythm = bandNoise(N, SFREQ, 5, 9, randn);
    const a = analyticFFT(rhythm);
    const x = colouredNoise(N, 1, randn).map((v, i) => v + 1.5 * rhythm[i]);
    return { x, truePhase: Math.atan2(a.im[I_ZERO], a.re[I_ZERO]), u: rand() };
  });
})();

/** Phase of the data at 0 s, estimated with the same wavelet as the ITC. */
const EST_PHASE = (() => {
  const k = BANK[0].kernels[0];
  return SIM.map((s) => {
    const z = convolveComplex(s.x, k);
    return Math.atan2(z.im[I_ZERO], z.re[I_ZERO]);
  });
})();

const circMean = (ph: number[]) => Math.atan2(ph.reduce((s, p) => s + Math.sin(p), 0), ph.reduce((s, p) => s + Math.cos(p), 0));

export default function ClassicPhaseDetection() {
  const [depth, setDepth] = useState(0.2);
  const [nTrials, setNTrials] = useState(400);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const sims = SIM.slice(0, nTrials);
    // Detection probability peaks when the rhythm is at its positive peak (phase 0) at stimulus onset.
    const hit = sims.map((s) => s.u < 0.5 + depth * Math.cos(s.truePhase));
    const hits = sims.filter((_, k) => hit[k]).map((s) => s.x);
    const misses = sims.filter((_, k) => !hit[k]).map((s) => s.x);
    const all = sims.map((s) => s.x);
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const sl = (x: ArrayLike<number>) => Array.from(x).slice(i0, i1);
    const itc = (tr: Float64Array[]) => tfrKernels(tr, BANK, { itc: true }).itc![0];
    const itcH = itc(hits);
    const itcM = itc(misses);
    const itcA = itc(all);
    // Detection rate in bins of the phase estimated from the data at 0 s.
    const bins = Array.from({ length: N_BINS }, () => ({ n: 0, h: 0 }));
    EST_PHASE.slice(0, nTrials).forEach((p, k) => {
      const b = Math.min(N_BINS - 1, Math.floor(((p + Math.PI) / (2 * Math.PI)) * N_BINS));
      bins[b].n++;
      if (hit[k]) bins[b].h++;
    });
    const rate = bins.map((b) => (b.n ? (100 * b.h) / b.n : NaN));
    const finite = rate.filter(Number.isFinite);
    const phH = EST_PHASE.slice(0, nTrials).filter((_, k) => hit[k]);
    const phM = EST_PHASE.slice(0, nTrials).filter((_, k) => !hit[k]);
    let diff = Math.abs(circMean(phH) - circMean(phM));
    if (diff > Math.PI) diff = 2 * Math.PI - diff;
    return {
      times: sl(TIMES),
      erpH: sl(average(hits)),
      erpM: sl(average(misses)),
      erpA: sl(average(all)),
      itcH: sl(itcH),
      itcM: sl(itcM),
      itcA: sl(itcA),
      at0: { h: itcH[I_ZERO], m: itcM[I_ZERO], a: itcA[I_ZERO] },
      rate,
      range: Math.max(...finite) - Math.min(...finite),
      hitRate: (100 * hits.length) / nTrials,
      nHits: hits.length,
      diffDeg: (diff * 180) / Math.PI,
    };
  }, [depth, nTrials, ready]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Phase dependence of detection" value={depth} min={0} max={0.4} step={0.05} format={(v) => `${Math.round(50 - 100 * v)}–${Math.round(50 + 100 * v)}%`} onChange={setDepth} />
      <Slider label="Number of trials" value={nTrials} min={100} max={MAX_TRIALS} step={50} onChange={setNTrials} />
    </div>
  );
  if (!res) return <div>{controls}<p className="demo-readout">Computing…</p></div>;

  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const M = 'var(--text-muted)';
  const binCentres = Array.from({ length: N_BINS }, (_, b) => -180 + (360 * (b + 0.5)) / N_BINS);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Average of hits, of misses, and of all trials</div>
          <LinePlot x={res.times} series={[{ y: res.erpH, color: A }, { y: res.erpM, color: B }, { y: res.erpA, color: M, dashed: true }]} yDomain={[-1, 1]} xLabel="Time (s)" yLabel="Amplitude" vlines={[{ x: 0, label: 'stimulus' }]} height={210} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">Inter-trial phase coherence at {FREQ} Hz</div>
          <LinePlot x={res.times} series={[{ y: res.itcH, color: A }, { y: res.itcM, color: B }, { y: res.itcA, color: M, dashed: true }]} yDomain={[0, 0.5]} xLabel="Time (s)" yLabel="ITC" vlines={[{ x: 0, label: 'stimulus' }]} height={210} width={420} />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>hits</span>
        <span style={{ ['--sw' as string]: B }}>misses</span>
        <span style={{ ['--sw' as string]: M }}>all trials (dashed)</span>
      </div>
      <LinePlot
        title={`Detection rate by ${FREQ} Hz phase at stimulus onset (estimated from the data)`}
        x={binCentres}
        series={[{ y: res.rate, color: A }, { y: binCentres.map(() => res.hitRate), color: M, dashed: true }]}
        dots={binCentres.map((x, b) => ({ x, y: res.rate[b], color: A }))}
        xDomain={[-180, 180]}
        yDomain={[0, 100]}
        xLabel="Phase at 0 s (degrees; 0 = peak, ±180 = trough)"
        yLabel="Hits (%)"
        height={210}
      />
      <div className="demo-readout">
        <span>
          hits: <b>{res.nHits}</b> of {nTrials} (<b>{fmt(res.hitRate, 2)}</b>%)
        </span>
        <span>
          ITC at 0 s: hits <b>{res.at0.h.toFixed(2)}</b>, misses <b>{res.at0.m.toFixed(2)}</b>, all <b>{res.at0.a.toFixed(2)}</b>
        </span>
        <span>
          mean phase, hits vs misses: <b>{Math.round(res.diffDeg)}°</b> apart
        </span>
        <span>
          detection range across phase bins: <b>{Math.round(res.range)}</b> points
        </span>
      </div>
      <p className="demo-note">
        Simulated: pink noise plus a 5–9 Hz rhythm with a random phase on every trial. The stimulus is identical on every trial; it is
        detected with a probability that depends on the rhythm’s phase at 0 s. No post-stimulus response is simulated, so the wavelet’s
        reach past 0 s does no harm here; in real data it would.
      </p>
      <CodeBlock code={phaseDetectionCode({ freq: FREQ })} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code compares prestimulus phase between hit and miss trials of an mne.Epochs object." />
    </div>
  );
}
