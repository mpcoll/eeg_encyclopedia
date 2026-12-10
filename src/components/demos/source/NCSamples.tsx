/**
 * How many samples does a noise covariance need? One ERP CORE participant's pre-stimulus intervals
 * (28 channels, 52 samples per epoch): estimate the covariance from the first k even-numbered epochs
 * with MNE's empirical, Ledoit–Wolf or cross-validated shrinkage estimator, and check how well it
 * whitens the held-out odd-numbered epochs.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadN170Baseline, type N170Baseline } from '../../../lib/data/erpcoreSource';
import type { CovMethod } from '../../../lib/dsp/noiseCov';
import CodeBlock from '../CodeBlock';
import { erpcoreLoader } from '../erp/code/erpcore';
import { LinePlot, Segmented, Slider } from '../ui';
import { samplesCode } from './code/minimumNorm';
import { samplesResult } from './ncSim';

export const NC_STEPS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 72];
const METHODS: { value: CovMethod; label: string }[] = [
  { value: 'empirical', label: 'Empirical' },
  { value: 'ledoit_wolf', label: 'Ledoit–Wolf' },
  { value: 'shrunk', label: 'Shrunk (cross-validated)' },
];

export default function NCSamples() {
  const [b, setB] = useState<N170Baseline | null>(null);
  const [error, setError] = useState('');
  const [step, setStep] = useState(1); // index into NC_STEPS: 2 epochs
  const [method, setMethod] = useState<CovMethod>('empirical');
  useEffect(() => {
    loadN170Baseline().then(setB, (e) => setError(String(e?.message ?? e)));
  }, []);
  const k = NC_STEPS[step];
  const r = useMemo(() => (b ? samplesResult(b, Math.min(k, Math.ceil(b.epochs.length / 2)), method) : null), [b, k, method]);
  const p = b ? b.meta.channels.length : 28;
  const nPar = ((p - 1) * p) / 2;

  const x = useMemo(() => Array.from({ length: p - 1 }, (_, i) => i + 1), [p]);
  const meanVar = r ? r.variance.reduce((a, v) => a + v, 0) / r.variance.length : NaN;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Epochs used to estimate the covariance" value={step} min={0} max={NC_STEPS.length - 1} step={1} format={(i) => `${NC_STEPS[i]} (${NC_STEPS[i] * 52} samples)`} onChange={setStep} />
        <Segmented label="Estimator" options={METHODS} value={method} onChange={setMethod} />
      </div>
      {error && <p className="demo-readout">Could not load the data: {error}</p>}
      {!b && !error && <p className="demo-readout">Loading ERP CORE data…</p>}
      {b && r && (
        <>
          <div className="demo-pair">
            <div>
              <div className="demo-panel-title">Eigenvalues of the covariance (log scale)</div>
              <LinePlot
                x={x}
                width={400}
                height={240}
                xLabel="Direction (strongest to weakest)"
                yLabel="log₁₀ of µV²"
                yDomain={[-2, 2.5]}
                series={[
                  { y: Array.from(r.refEig, (v) => Math.log10(Math.max(v, 1e-6))), color: 'var(--text-muted)', dashed: true, label: 'held-out epochs' },
                  { y: Array.from(r.eig, (v) => Math.log10(Math.max(v, 1e-6))), color: 'var(--accent)', label: 'estimate' },
                ]}
              />
              <p className="demo-note">Blue: the estimate. Dashed grey: the covariance of all 72 held-out epochs (3744 samples), for reference.</p>
            </div>
            <div>
              <div className="demo-panel-title">Held-out data after whitening (log scale)</div>
              <LinePlot
                x={x}
                width={400}
                height={240}
                xLabel="Direction (strongest to weakest)"
                yLabel="log₁₀ of variance"
                yDomain={[-0.5, 1.5]}
                series={[
                  { y: x.map(() => 0), color: 'var(--text-muted)', dashed: true, label: 'ideal (variance 1)' },
                  { y: Array.from(r.variance, (v) => Math.log10(Math.max(v, 1e-6))), color: 'var(--c-pitfall)', label: 'held-out variance' },
                ]}
              />
              <p className="demo-note">Variance of the held-out epochs along each whitened direction. A correct covariance gives 1 (0 on this scale) everywhere.</p>
            </div>
          </div>
          <div className="demo-readout">
            <span>
              <b>{r.nSamples}</b> samples for <b>{nPar}</b> distinct entries (rank {p - 1})
            </span>
            <span>
              shrinkage <b>{r.est.shrinkage === null ? 'none' : r.est.shrinkage.toFixed(4)}</b>
            </span>
            <span>
              held-out whitened variance: mean <b>{meanVar.toFixed(2)}</b>, largest <b>{Math.max(...r.variance).toFixed(1)}</b>
            </span>
            <span>
              held-out log-likelihood <b>{r.loglik.toFixed(2)}</b> per sample (higher is better)
            </span>
          </div>
        </>
      )}
      {b && (
        <CodeBlock
          code={samplesCode({ loader: erpcoreLoader('N170', [b.meta.subject]), subject: b.meta.subject, k, method })}
          note={
            method === 'empirical'
              ? 'Prints the numbers shown above.'
              : 'MNE 1.13 fits the shrinkage on the rank-reduced data with one dimension duplicated, so its shrinkage, and the numbers printed, differ slightly from the browser’s, which uses the estimators as defined.'
          }
        />
      )}
    </div>
  );
}
