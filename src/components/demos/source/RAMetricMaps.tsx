/**
 * Resolution metrics over the whole cortex: for each of the 1284 ico-3 sources, the peak
 * localization error, spatial dispersion or overall amplitude of its PSF or CTF (each function
 * evaluated over all 5124 sources), for one method and montage.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { WrapSeg } from './resSeg';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, loadSourceMesh, MONTAGE_LABELS, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import { quantile } from '../../../lib/dsp/inverseCompare';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { LIN_SHORT, type LinMethod } from './resShared';
import type { MapsResult, RaRequest } from './raCompute';
import { metricMapsCode } from './code/resolution';

const METHODS: LinMethod[] = ['MNE0', 'MNE', 'dSPM', 'sLORETA', 'eLORETA', 'LCMV'];
const MONTAGES: MontageName[] = ['19', '32', '64', 'all'];
type Metric = 'ple' | 'sd' | 'oa';
const METRIC_LABEL: Record<Metric, string> = { ple: 'Peak localization error', sd: 'Spatial dispersion', oa: 'Overall amplitude' };

export default function RAMetricMaps() {
  const [montage, setMontage] = useState<MontageName>('64');
  const [method, setMethod] = useState<LinMethod>('dSPM');
  const [kind, setKind] = useState<'psf' | 'ctf'>('psf');
  const [metric, setMetric] = useState<Metric>('ple');
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  useEffect(() => {
    loadSourceMesh().then(setMesh);
  }, []);
  // The worker loads the leadfield too: ask it only once the page has it (another demo on the page
  // loads it), so that the browser's cache can serve the worker's copy.
  const [lfReady, setLfReady] = useState(false);
  useEffect(() => {
    loadLeadfieldFixed().then(() => setLfReady(true), () => setLfReady(true));
  }, []);
  const model = mesh ? { mesh } : null;

  // 1284 PSFs or CTFs over 5124 sources take seconds on a phone (more on a slow one): computed in a
  // Web Worker shared with RAClassicHauk (raCompute.ts), which caches the maps.
  const work = useWorkerResult<RaRequest, MapsResult>(
    () => new Worker(new URL('./ra.worker.ts', import.meta.url), { type: 'module' }),
    lfReady ? { kind: 'maps', montage, method, fn: kind } : null,
    'ra',
  );
  const maps = work.result?.maps ?? null;
  const busy = !work.result || work.busy;

  const values = useMemo(() => {
    if (!maps) return null;
    const x = maps[metric];
    return metric === 'oa' ? Float32Array.from(x) : Float32Array.from(x, (v) => 1000 * v);
  }, [maps, metric]);
  const stats = useMemo(() => {
    if (!values) return null;
    let zero = 0;
    for (const v of values) if (v < 0.5) zero++;
    return { med: quantile(values, 0.5), p90: quantile(values, 0.9), zero: zero / values.length };
  }, [values]);
  const limits: [number, number] = metric === 'ple' ? [0, 60] : metric === 'sd' ? [0, 80] : [0, 1];
  const unit = metric === 'oa' ? '' : ' mm';

  return (
    <div>
      <div className="demo-controls">
        <WrapSeg label="Method" options={METHODS.map((m) => ({ value: m, label: LIN_SHORT[m] }))} value={method} onChange={setMethod} />
        <WrapSeg
          label="Function"
          options={[
            { value: 'psf', label: 'Point-spread (PSF)' },
            { value: 'ctf', label: 'Cross-talk (CTF)' },
          ]}
          value={kind}
          onChange={setKind}
        />
        <WrapSeg label="Metric" options={(Object.keys(METRIC_LABEL) as Metric[]).map((m) => ({ value: m, label: METRIC_LABEL[m] }))} value={metric} onChange={setMetric} />
        <WrapSeg label="Electrodes" options={MONTAGES.map((m) => ({ value: m, label: MONTAGE_LABELS[m] }))} value={montage} onChange={setMontage} />
      </div>
      <div style={{ opacity: busy ? 0.5 : 1 }} aria-busy={busy}>
        <BrainView
          mesh={model?.mesh ?? null}
          values={values}
          colormap="sequential"
          limits={limits}
          views={['lateral-left', 'medial-left', 'lateral-right', 'ventral']}
          columns={2}
          colorbar={{ label: `${METRIC_LABEL[metric]} (${kind.toUpperCase()})`, unit: unit.trim() || undefined }}
          ariaLabel={`${METRIC_LABEL[metric]} of the ${kind.toUpperCase()}s of ${LIN_SHORT[method]} across the cortex`}
        />
      </div>
      <div className="demo-readout">
        {busy || !stats ? (
          <span>Computing 1284 {kind.toUpperCase()}s…</span>
        ) : (
          <>
            <span>
              median <b>{metric === 'oa' ? stats.med.toFixed(2) : stats.med.toFixed(0) + unit}</b>
            </span>
            <span>
              90th percentile <b>{metric === 'oa' ? stats.p90.toFixed(2) : stats.p90.toFixed(0) + unit}</b>
            </span>
            {metric === 'ple' && (
              <span>
                zero error at <b>{Math.round(100 * stats.zero)}%</b> of sources
              </span>
            )}
          </>
        )}
      </div>
      <p className="demo-note">
        One value per ico-3 source (1284, about 1 cm apart), each computed from its PSF or CTF over all 5124 sources; settings as in the demo above. Overall amplitude is
        the sum of the absolute values of the function, divided by its largest value over the sources: low values mark sources that the method underestimates
        relative to others (PSF) or estimates that carry little signal (CTF). Colour limits are fixed so that methods and montages can be compared.
      </p>
      <CodeBlock code={metricMapsCode(method, kind, montage)} title="MNE-Python: the same metrics" />
    </div>
  );
}
