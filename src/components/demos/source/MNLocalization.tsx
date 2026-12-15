/**
 * Noise-free localization of every one of the 1284 ico-3 sources with each minimum-norm method:
 * where does the estimate of a single source peak (peak localization error), and how far does it
 * spread (spatial dispersion)? The classic result: sLORETA and eLORETA put the peak exactly on the
 * source, for every source, while MNE and dSPM do not.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { MONTAGE_LABELS, type MontageName } from '../../../lib/data/sourceModel';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { sweepCode } from './code/minimumNorm';
import { useSourceModel } from './mnShared';
import { SWEEP_LABEL, SWEEP_METHODS, sweep, type SweepMethod, type SweepResult } from './mnSim';

const MONTAGES: MontageName[] = ['64', 'erpcore', '19'];
type Metric = 'ple' | 'sd';
const LIMIT: Record<Metric, number> = { ple: 50, sd: 60 };
const SHORT: Record<SweepMethod, string> = { MNE0: 'MNE (no depth)', MNE: 'MNE', dSPM: 'dSPM', sLORETA: 'sLORETA', eLORETA: 'eLORETA' };

export default function MNLocalization() {
  const [montage, setMontage] = useState<MontageName>('64');
  const [method, setMethod] = useState<SweepMethod>('MNE');
  const [metric, setMetric] = useState<Metric>('ple');
  const { mesh, lf, error } = useSourceModel(montage);
  const [results, setResults] = useState<Partial<Record<SweepMethod, SweepResult>>>({});

  // Compute the selected method first, then the others, one per tick so the page stays responsive.
  useEffect(() => {
    setResults({});
    if (!mesh || !lf) return;
    let live = true;
    const order = [method, ...SWEEP_METHODS.filter((m) => m !== method)];
    let i = 0;
    const step = () => {
      if (!live || i >= order.length) return;
      const m = order[i++];
      const r = sweep(mesh, lf, m);
      if (!live) return;
      setResults((prev) => ({ ...prev, [m]: r }));
      setTimeout(step, 30);
    };
    const id = setTimeout(step, 30);
    return () => {
      live = false;
      clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, lf]);

  const cur = results[method];
  const values = useMemo(() => (cur ? Float32Array.from(metric === 'ple' ? cur.ple : cur.sd) : null), [cur, metric]);

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Electrodes" options={MONTAGES.map((m) => ({ value: m, label: MONTAGE_LABELS[m] }))} value={montage} onChange={setMontage} />
        <Segmented label="Map" options={[{ value: 'ple', label: 'Peak localization error' }, { value: 'sd', label: 'Spatial dispersion' }]} value={metric} onChange={setMetric} />
      </div>
      <div className="demo-controls">
        <Segmented label="Method" options={SWEEP_METHODS.map((m) => ({ value: m, label: SHORT[m] }))} value={method} onChange={setMethod} />
      </div>
      {error ? (
        <p className="demo-readout">Could not load the template: {error}</p>
      ) : (
        <BrainView
          mesh={values ? mesh : null}
          values={values}
          colormap="sequential"
          limits={[0, LIMIT[metric]]}
          views={['lateral-left', 'lateral-right', 'medial-left', 'ventral']}
          columns={2}
          colorbar={{ label: metric === 'ple' ? `${SWEEP_LABEL[method]}: peak localization error` : `${SWEEP_LABEL[method]}: spatial dispersion`, unit: 'mm', format: (v) => (v >= LIMIT[metric] ? `≥ ${v}` : String(v)) }}
          ariaLabel="Localization error of a single source at each location of the template cortex"
        />
      )}
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Median peak error</th>
              <th>Peak exactly right</th>
              <th>Median error, weakest third</th>
              <th>Median error, strongest third</th>
              <th>Median dispersion</th>
            </tr>
          </thead>
          <tbody>
            {SWEEP_METHODS.map((m) => {
              const r = results[m];
              return (
                <tr key={m} aria-current={m === method ? 'true' : undefined} style={m === method ? { fontWeight: 600 } : undefined}>
                  <td>{SWEEP_LABEL[m]}</td>
                  <td>{r ? `${r.medianPle.toFixed(1)} mm` : '…'}</td>
                  <td>{r ? `${(100 * r.zeroFraction).toFixed(1)}%` : '…'}</td>
                  <td>{r ? `${r.plWeak.toFixed(1)} mm` : '…'}</td>
                  <td>{r ? `${r.plStrong.toFixed(1)} mm` : '…'}</td>
                  <td>{r ? `${r.medianSd.toFixed(1)} mm` : '…'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Each of the 1284 sources is simulated alone, without noise, and localized with λ² = 1/9 (depth exponent 0.8 except where stated). Weakest and strongest third: by the size of the source’s leadfield,
        which is mostly depth and orientation.
      </p>
      {lf && <CodeBlock code={sweepCode({ channels: lf.channels, method })} note="Prints the row of the table for the selected method and electrodes." />}
    </div>
  );
}
