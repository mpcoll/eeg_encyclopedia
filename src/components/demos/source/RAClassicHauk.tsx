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
import { loadLeadfieldFixed, pickMontage } from '../../../lib/data/sourceModel';
import { exampleVertices, functionMetrics, resolutionFunction, EXAMPLE_LABEL, type ExampleId } from '../../../lib/dsp/inverseCompare';
import { linearInverse, loadModel, mm, type LinMethod, type Model } from './resShared';
import { classicHaukCode } from './code/resolution';

const TRIO: { m: LinMethod; label: string }[] = [
  { m: 'MNE0', label: 'MNE' },
  { m: 'dSPM0', label: 'dSPM' },
  { m: 'sLORETA0', label: 'sLORETA' },
];
type Src = 'occipital' | 'central' | 'insula';

export default function RAClassicHauk() {
  const [model, setModel] = useState<Model | null>(null);
  const [ex, setEx] = useState<Record<ExampleId, number> | null>(null);
  const [src, setSrc] = useState<Src>('insula');
  const [inflated, setInflated] = useState(false);
  useEffect(() => {
    Promise.all([loadModel('64'), loadLeadfieldFixed()]).then(([m, lf0]) => {
      setEx(exampleVertices(m.mesh, pickMontage(lf0, 'all')));
      setModel(m);
    });
  }, []);

  const rows = useMemo(() => {
    if (!model || !ex) return null;
    return TRIO.map(({ m, label }) => {
      const inv = linearInverse(model, m);
      const f = resolutionFunction(inv, model.gain, ex[src], 'psf');
      const ref = resolutionFunction(inv, model.gain, ex.occipital, 'psf');
      const met = functionMetrics(f, ex[src], model.mesh.pos);
      const metRef = functionMetrics(ref, ex.occipital, model.mesh.pos);
      let mx = 0;
      let pk = 0;
      for (let i = 0; i < f.length; i++)
        if (Math.abs(f[i]) > mx) {
          mx = Math.abs(f[i]);
          pk = i;
        }
      return { m, label, values: f.map((v) => Math.abs(v) / mx), met, relOA: met.oa / metRef.oa, pk };
    });
  }, [model, ex, src]);

  const markers = useMemo<BrainMarker[][]>(
    () =>
      (rows ?? []).map((r) => [
        { vertex: ex?.[src] ?? 0, color: 'var(--fig-ink)', label: 'source', size: 0.003 },
        ...(r.pk !== ex?.[src] ? [{ vertex: r.pk, color: 'var(--fig-pos)', label: 'peak', size: 0.003 }] : []),
      ]),
    [rows, ex, src],
  );

  return (
    <div>
      <div className="demo-controls">
        <WrapSeg label="Source" options={(['occipital', 'central', 'insula'] as Src[]).map((k) => ({ value: k, label: EXAMPLE_LABEL[k] }))} value={src} onChange={setSrc} />
        <Checkbox label="Inflated surface" checked={inflated} onChange={setInflated} />
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '0.6rem' }}>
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
              ariaLabel={`${t.label} point-spread function of the ${EXAMPLE_LABEL[src]} source`}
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
