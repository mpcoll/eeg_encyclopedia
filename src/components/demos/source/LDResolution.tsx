/**
 * Electrode count and resolution: for each montage, one test source at each of the 1284 ico-3
 * vertices (noise-free, or with white sensor noise), localized with that montage's own inverse
 * operator. Maps of the peak localization error or the spread, and a table across montages.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { HeadView } from '../../source/BrainView';
import { DEFAULT_MONTAGES, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import type { MinNormMethod } from '../../../lib/dsp/inverse';
import { summarize, type MontageResolution } from '../../../lib/dsp/lowDensity';
import { Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { cachedResolution, computeResolution, LD_COUNT, LD_LABELS, LD_MONTAGES, loadLd, resolutionKey, type NoiseLevel } from './ldShared';
import { resolutionCode } from './code/lowDensity';

type Metric = 'ple' | 'sd';

export default function LDResolution() {
  const [base, setBase] = useState<{ mesh: SourceMesh; lf: Leadfield } | null>(null);
  const [montage, setMontage] = useState<MontageName>('19');
  const [method, setMethod] = useState<MinNormMethod>('sLORETA');
  const [noise, setNoise] = useState<NoiseLevel>('3');
  const [metric, setMetric] = useState<Metric>('ple');
  const [tick, setTick] = useState(0); // re-render when a cached result arrives
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    loadLd().then(setBase);
  }, []);

  // Current montage first, then the others (for the table), one after the other.
  useEffect(() => {
    if (!base) return;
    const signal = { aborted: false };
    const order = [montage, ...LD_MONTAGES.filter((m) => m !== montage)];
    (async () => {
      await new Promise((r) => setTimeout(r, 120));
      for (const m of order) {
        if (signal.aborted) return;
        if (cachedResolution(resolutionKey(m, method, noise))) continue;
        const r = await computeResolution(base.mesh, base.lf, m, method, noise, { signal, onProgress: m === montage ? setProgress : undefined });
        if (!r) return;
        setTick((t) => t + 1);
      }
    })();
    return () => {
      signal.aborted = true;
    };
  }, [base, montage, method, noise]);

  const cur: MontageResolution | null = cachedResolution(resolutionKey(montage, method, noise));
  const values = useMemo(() => (cur ? Float32Array.from(metric === 'ple' ? cur.ple : cur.sd, (v) => v * 1e3) : null), [cur, metric]);
  const rows = useMemo(() => {
    if (!base) return [];
    return LD_MONTAGES.map((m) => {
      const r = cachedResolution(resolutionKey(m, method, noise));
      return { m, s: r ? summarize(base.mesh, base.mesh.ico3, r) : null };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, method, noise, tick]);
  const electrodes = useMemo(() => ({ names: DEFAULT_MONTAGES[montage], colors: 'var(--fig-ink)', size: 0.0045 }), [montage]);

  return (
    <div>
      <div className="demo-controls">
        <Segmented<MontageName> label="Electrodes" value={montage} onChange={setMontage} options={LD_MONTAGES.map((m) => ({ value: m, label: LD_LABELS[m] }))} />
        <Segmented<NoiseLevel> label="Signal-to-noise ratio (per electrode, RMS)" value={noise} onChange={setNoise} options={[{ value: 'none', label: 'No noise' }, { value: '10', label: '10' }, { value: '3', label: '3' }, { value: '1', label: '1' }]} />
      </div>
      <div className="demo-controls">
        <Segmented<MinNormMethod> label="Inverse method" value={method} onChange={setMethod} options={[{ value: 'sLORETA', label: 'sLORETA' }, { value: 'dSPM', label: 'dSPM' }, { value: 'MNE', label: 'MNE' }]} />
        <Segmented<Metric> label="Map" value={metric} onChange={setMetric} options={[{ value: 'ple', label: 'Peak localization error' }, { value: 'sd', label: 'Spread (spatial dispersion)' }]} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <HeadView mesh={base?.mesh ?? null} views={['lateral-left', 'anterior']} columns={1} viewAspect={1.15} electrodes={electrodes} showBrain={false} scalpAlpha={0.9} ariaLabel={`The ${LD_COUNT[montage]}-electrode montage`} />
        <div style={{ opacity: cur ? 1 : 0.55 }}>
          <BrainView
            mesh={base?.mesh ?? null}
            values={values}
            colormap="sequential"
            limits={metric === 'ple' ? [0, 40] : [0, 60]}
            views={['lateral-left', 'lateral-right', 'dorsal', 'ventral']}
            columns={2}
            viewAspect={1.15}
            colorbar={{ unit: 'mm', label: metric === 'ple' ? 'Distance from the source to the peak' : 'Spatial dispersion of the noise-free estimate' }}
            ariaLabel="Map of the resolution metric for each source"
          />
        </div>
      </div>
      <div className="demo-readout">{!cur && <span>computing… {Math.round(progress * 100)}%</span>}</div>
      <p className="demo-note">
        {method}, {noise === 'none' ? 'no noise' : `SNR ${noise}`}, 1284 test sources: median peak error and spread; % of sources whose peak is in their own gyrus, lobe or hemisphere (gyrus and lobe leave out the medial wall).
      </p>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Electrodes</th>
              <th>Peak error (mm)</th>
              <th>Spread (mm)</th>
              <th>Gyrus</th>
              <th>Lobe</th>
              <th>Hemi&shy;sphere</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ m, s }) => (
              <tr key={m} style={m === montage ? { fontWeight: 600 } : undefined}>
                <td>{LD_LABELS[m]}</td>
                {s ? (
                  <>
                    <td>{(s.medianPle * 1e3).toFixed(1)}</td>
                    <td>{(s.medianSd * 1e3).toFixed(1)}</td>
                    <td>{s.pctLabel.toFixed(0)}%</td>
                    <td>{s.pctLobe.toFixed(0)}%</td>
                    <td>{s.pctHemi.toFixed(0)}%</td>
                  </>
                ) : (
                  <td colSpan={5}>…</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <CodeBlock title="Resolution of one montage in MNE-Python" code={resolutionCode(montage, method, noise)} note={noise === 'none' ? undefined : 'The noise is drawn with NumPy, so the noisy numbers differ slightly from the browser’s; the noise-free ones match.'} />
    </div>
  );
}
