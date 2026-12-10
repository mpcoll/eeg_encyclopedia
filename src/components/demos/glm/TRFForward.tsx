/**
 * Simulated data: a forward TRF (envelope → one EEG channel) estimated by ridge regression, with
 * λ chosen by leave-one-trial-out cross-validation, and the honest (nested) accuracy.
 */
import { useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { crossvalCurve, fitFromCovs, nestedCrossval, pearson, trfCovs, weightsByLag } from '../../../lib/dsp/trf';
import { simulateForward, trueKernel } from '../../../lib/dsp/trfSim';
import { BandPlot } from './stPlots';
import { Legend } from './glmShared';
import { TRF_LAMBDAS, fmtLambda, useDebounced } from './trfShared';
import { forwardCode } from './code/temporalResponseFunctions';

const FS = 64;
const TMIN = -0.1;
const TMAX = 0.5;

export default function TRFForward() {
  const [minutes, setMinutes] = useState(3);
  const [snr, setSnr] = useState(-20);
  const [li, setLi] = useState(6);
  const [seed, setSeed] = useState(1);
  const dMin = useDebounced(minutes);
  const dSnr = useDebounced(snr);

  const fitted = useMemo(() => {
    const sim = simulateForward({ nTrials: dMin * 2, trialSec: 30, fs: FS, snrDb: dSnr, seed });
    const c = trfCovs(sim.trials, TMIN, TMAX, FS, 1);
    const cv = crossvalCurve(c, sim.trials, TRF_LAMBDAS);
    const best = cv.indexOf(Math.max(...cv));
    const nested = nestedCrossval(c, sim.trials, TRF_LAMBDAS);
    let ceil = 0;
    sim.trials.forEach((tr, i) => (ceil += pearson(tr.response[0], sim.clean[i]) / sim.trials.length));
    const lagsMs = c.lags.map((l) => (l / FS) * 1000);
    const truth = trueKernel(c.lags.map((l) => l / FS)).map((v) => v * sim.scale);
    const all = sim.trials.map((_, i) => i);
    return { sim, c, cv, best, nested, ceil, lagsMs, truth, all };
  }, [dMin, dSnr, seed]);

  const est = useMemo(() => {
    const { c, all, truth } = fitted;
    const W = fitFromCovs(c, all, TRF_LAMBDAS[li]);
    const w = Float64Array.from(weightsByLag(W, 1, c.lags.length, 1)[0], (r) => r[0] / FS);
    return { w, rShape: pearson(w, truth) };
  }, [fitted, li]);

  const chosen = [...new Set(fitted.nested.chosen)].sort((a, b) => a - b);
  const T = 'var(--text-muted)';
  const E = 'var(--accent)';
  const logL = TRF_LAMBDAS.map((l) => Math.log10(l));
  const cvMin = Math.min(...fitted.cv);
  const cvMax = Math.max(...fitted.cv);
  const pad = Math.max(0.005, (cvMax - cvMin) * 0.15);
  const ymax = Math.max(...Array.from(fitted.truth, Math.abs), ...Array.from(est.w, Math.abs)) * 1.1;
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Recording" value={minutes} min={1} max={10} step={1} unit="min" onChange={setMinutes} />
        <Slider label="Signal-to-noise ratio" value={snr} min={-30} max={0} step={1} unit="dB" onChange={setSnr} />
        <Slider label="λ shown" value={li} min={0} max={TRF_LAMBDAS.length - 1} step={1} format={(i) => fmtLambda(TRF_LAMBDAS[i])} onChange={setLi} />
        <div>
          <div className="demo-sub">Simulation</div>
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            New simulation
          </button>
        </div>
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">TRF at λ = {fmtLambda(TRF_LAMBDAS[li])}, fitted on all trials</div>
          <BandPlot
            x={fitted.lagsMs}
            series={[
              { y: fitted.truth, color: T, dashed: true },
              { y: est.w, color: E },
            ]}
            yDomain={[-ymax, ymax]}
            zero
            vlines={[{ x: 0 }]}
            xLabel="Lag: EEG after the envelope (ms)"
            yLabel="weight (z-units)"
            height={240}
            width={420}
            label="Estimated and true TRF"
          />
          <Legend
            items={[
              { label: 'estimated', color: E },
              { label: 'true (simulated)', color: T, dashed: true },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Leave-one-trial-out r for each λ</div>
          <BandPlot
            x={logL}
            series={[{ y: fitted.cv, color: E }]}
            yDomain={[cvMin - pad, cvMax + pad]}
            vlines={[
              { x: logL[fitted.best], label: 'best' },
              { x: logL[li], label: 'shown' },
            ]}
            xLabel="log10 λ"
            yLabel="r (prediction vs EEG)"
            height={240}
            width={420}
            label="Cross-validated prediction accuracy against lambda"
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          nested cross-validated r = <b>{fmt(fitted.nested.r, 3)}</b> (λ chosen in each fold: {chosen.map(fmtLambda).join(', ')}); r at the best λ of the curve ={' '}
          <b>{fmt(fitted.cv[fitted.best], 3)}</b> (optimistic)
        </span>
        <span>
          noise ceiling: r of the noise-free response with the data = <b>{fmt(fitted.ceil, 3)}</b>; shape of the TRF at λ = {fmtLambda(TRF_LAMBDAS[li])}: r with the
          true one = <b>{fmt(est.rShape, 3)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated, not recorded: a speech-like envelope (syllable bumps at about 4 per second, words and pauses) drives the ‘EEG’ through a known TRF
        (P1-, N1- and P2-like deflections at 50, 100 and 190 ms) plus pink noise; {minutes * 2} trials of 30 s at {FS} Hz, lags −100 to 500 ms,
        envelope and EEG z-scored per trial. The nested estimate picks λ by leave-one-out among the training trials only, then tests on the
        held-out trial; picking λ from the same curve that reports r is slightly optimistic, more so with less data and more parameters.
      </p>
      <CodeBlock title="mTRFpy equivalent (same simulation)" code={forwardCode({ minutes: dMin, snrDb: dSnr, lambdas: TRF_LAMBDAS, lambda: TRF_LAMBDAS[li], seed })} />
    </div>
  );
}
