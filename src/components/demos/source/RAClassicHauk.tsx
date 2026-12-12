/**
 * Classic result (Hauk, Wakeman & Henson, 2011, Fig. 3) redone for EEG on the fsaverage template:
 * point-spread functions of three sources (occipital pole, top of the central sulcus, insula) for
 * MNE, dSPM and sLORETA without depth weighting, with localization error, spatial dispersion and
 * overall amplitude relative to the occipital source.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { type BrainMarker } from '../../source/BrainView';
import { Checkbox } from '../ui';
import { WrapSeg } from './resSeg';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import { EXAMPLE_LABEL } from '../../../lib/dsp/inverseCompare';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import { mm } from './resShared';
import { HAUK_TRIO as TRIO, type HaukResult, type HaukSrc as Src, type RaRequest } from './raCompute';
import { classicHaukCode } from './code/resolution';

export default function RAClassicHauk() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [src, setSrc] = useState<Src>('insula');
  const [inflated, setInflated] = useState(false);
  useEffect(() => {
    loadSourceMesh().then(setMesh);
  }, []);
  // The worker loads the leadfield too: ask it only once the page has it (another demo on the page
  // loads it), so that the browser's cache can serve the worker's copy.
  const [lfReady, setLfReady] = useState(false);
  useEffect(() => {
    loadLeadfieldFixed().then(() => setLfReady(true), () => setLfReady(true));
  }, []);
  // The model and the PSFs take seconds on a phone: computed in a Web Worker shared with RAMetricMaps
  // (raCompute.ts). While another source is computed, the previous one stays.
  const { result, busy } = useWorkerResult<RaRequest, HaukResult>(
    () => new Worker(new URL('./ra.worker.ts', import.meta.url), { type: 'module' }),
    lfReady ? { kind: 'hauk', src } : null,
    'ra',
  );
  const model = mesh ? { mesh } : null;
  const ex = result?.ex ?? null;
  const rows = model && result ? result.rows : null;
  const shownSrc = result?.src ?? src;

  const markers = useMemo<BrainMarker[][]>(
    () =>
      (rows ?? []).map((r) => [
        { vertex: ex?.[shownSrc] ?? 0, color: 'var(--fig-ink)', label: 'source', size: 0.003 },
        ...(r.pk !== ex?.[shownSrc] ? [{ vertex: r.pk, color: 'var(--fig-pos)', label: 'peak', size: 0.003 }] : []),
      ]),
    [rows, ex, shownSrc],
  );

  return (
    <div>
      <div className="demo-controls">
        <WrapSeg label="Source" options={(['occipital', 'central', 'insula'] as Src[]).map((k) => ({ value: k, label: EXAMPLE_LABEL[k] }))} value={src} onChange={setSrc} />
        <Checkbox label="Inflated surface" checked={inflated} onChange={setInflated} />
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '0.6rem', opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        {TRIO.map((t, k) => (
          <div key={t.m}>
            <div className="demo-sub">{t.label}</div>
            <BrainView
              mesh={model?.mesh ?? null}
              values={rows?.[k].values ?? null}
              colormap="sequential"
              limits={[0, 1]}
              threshold={0.1}
              views={['lateral-left']}
              surface={inflated ? 'inflated' : 'pial'}
              markers={markers[k] ?? []}
              colorbar={false}
              ariaLabel={`${t.label} point-spread function of the ${EXAMPLE_LABEL[shownSrc]} source`}
            />
            {rows && (
              <p className="demo-note" style={{ textAlign: 'center' }}>
                error <b>{mm(rows[k].met.ple)}</b> · SD <b>{mm(rows[k].met.sd)}</b> · amplitude <b>{rows[k].relOA < 0.1 ? rows[k].relOA.toFixed(3) : rows[k].relOA.toFixed(2)}</b>
              </p>
            )}
          </div>
        ))}
      </div>
      <p className="demo-note">
        Point-spread functions (absolute value / maximum, coloured above 10%) on the fsaverage template with 64 electrodes, no depth weighting, as in the original MEG
        study. Error: distance from the source (black) to the peak (orange). SD: spatial dispersion. Amplitude: overall amplitude (sum of absolute values) relative to
        the occipital source’s PSF for the same method.
      </p>
      <CodeBlock code={classicHaukCode(ex?.[src] ?? 0, ex?.occipital ?? 0)} title="MNE-Python: the same three PSFs" />
    </div>
  );
}
