/**
 * Resolution analysis, one source at a time: click a vertex and see the point-spread function
 * (column of R = K·G: how a point source there is spread out by the method) and the cross-talk
 * function (row of R: which sources leak into the estimate there), with their metrics.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { type BrainMarker } from '../../source/BrainView';
import { WrapSeg } from './resSeg';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, pickMontage } from '../../../lib/data/sourceModel';
import { absCorrelation, exampleVertices, functionMetrics, resolutionFunction, EXAMPLE_LABEL, type ExampleId } from '../../../lib/dsp/inverseCompare';
import { LIN_SHORT, linearInverse, loadModel, mm, regionName, viewsFor, type LinMethod, type Model } from './resShared';
import { psfCtfCode } from './code/resolution';

const METHODS: LinMethod[] = ['MNE0', 'MNE', 'dSPM', 'sLORETA', 'eLORETA', 'LCMV'];

function peakOf(f: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < f.length; i++) if (Math.abs(f[i]) > Math.abs(f[b])) b = i;
  return b;
}

function normAbs(f: Float64Array): Float64Array {
  let mx = 0;
  for (let i = 0; i < f.length; i++) mx = Math.max(mx, Math.abs(f[i]));
  return f.map((v) => Math.abs(v) / (mx || 1));
}

export default function RAPsfCtf() {
  const [model, setModel] = useState<Model | null>(null);
  const [examples, setExamples] = useState<Record<ExampleId, number> | null>(null);
  const [method, setMethod] = useState<LinMethod>('sLORETA');
  const [v, setV] = useState<number | null>(null);
  useEffect(() => {
    Promise.all([loadModel('64'), loadLeadfieldFixed()]).then(([m, lf0]) => {
      const ex = exampleVertices(m.mesh, pickMontage(lf0, 'all'));
      setExamples(ex);
      setV(ex.central);
      setModel(m);
    });
  }, []);

  const res = useMemo(() => {
    if (!model || v === null) return null;
    const inv = linearInverse(model, method);
    const psf = resolutionFunction(inv, model.gain, v, 'psf');
    const ctf = resolutionFunction(inv, model.gain, v, 'ctf');
    const ctfMne = method === 'MNE' ? ctf : resolutionFunction(linearInverse(model, 'MNE'), model.gain, v, 'ctf');
    return {
      psf: normAbs(psf),
      ctf: normAbs(ctf),
      mp: functionMetrics(psf, v, model.mesh.pos),
      mc: functionMetrics(ctf, v, model.mesh.pos),
      pkP: peakOf(psf),
      pkC: peakOf(ctf),
      rCtf: absCorrelation(ctf, ctfMne),
    };
  }, [model, method, v]);

  const preset = examples && v !== null ? ((Object.keys(examples) as ExampleId[]).find((k) => examples[k] === v) ?? 'custom') : 'central';
  const views = model && v !== null ? viewsFor(model.mesh, v) : (['lateral-left', 'medial-left'] as const);
  const mkMarkers = (pk: number | undefined): BrainMarker[] =>
    v === null ? [] : [{ vertex: v, color: 'var(--fig-ink)', label: 'source', size: 0.003 }, ...(pk !== undefined && pk !== v ? [{ vertex: pk, color: 'var(--fig-pos)', label: 'peak', size: 0.003 }] : [])];
  const markersP = useMemo(() => mkMarkers(res?.pkP), [v, res]); // eslint-disable-line react-hooks/exhaustive-deps
  const markersC = useMemo(() => mkMarkers(res?.pkC), [v, res]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div>
      <div className="demo-controls">
        <WrapSeg label="Method" options={METHODS.map((m) => ({ value: m, label: LIN_SHORT[m] }))} value={method} onChange={setMethod} />
        <WrapSeg
          label="Source (or click the cortex)"
          options={[...(Object.keys(EXAMPLE_LABEL) as ExampleId[]).map((k) => ({ value: k, label: EXAMPLE_LABEL[k] })), ...(preset === 'custom' ? [{ value: 'custom' as const, label: 'Clicked' }] : [])]}
          value={preset}
          onChange={(k) => examples && k !== 'custom' && setV(examples[k as ExampleId])}
        />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-sub">Point-spread function (column of R)</div>
          <BrainView mesh={model?.mesh ?? null} values={res?.psf ?? null} colormap="sequential" limits={[0, 1]} threshold={0.1} views={[...views]} columns={1} onPick={setV} markers={markersP} colorbar={{ label: '|PSF| / max' }} ariaLabel="Point-spread function of the chosen source" />
        </div>
        <div>
          <div className="demo-sub">Cross-talk function (row of R)</div>
          <BrainView mesh={model?.mesh ?? null} values={res?.ctf ?? null} colormap="sequential" limits={[0, 1]} threshold={0.1} views={[...views]} columns={1} onPick={setV} markers={markersC} colorbar={{ label: '|CTF| / max' }} ariaLabel="Cross-talk function of the chosen source" />
        </div>
      </div>
      {model && res && v !== null && (
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th />
                <th>Peak at</th>
                <th>Peak error</th>
                <th>Spatial dispersion</th>
                <th>At the source / at the peak</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>PSF</td>
                <td>{regionName(model.mesh, res.pkP)}</td>
                <td>{mm(res.mp.ple)}</td>
                <td>{mm(res.mp.sd)}</td>
                <td>{res.mp.relAmp.toFixed(2)}</td>
              </tr>
              <tr>
                <td>CTF</td>
                <td>{regionName(model.mesh, res.pkC)}</td>
                <td>{mm(res.mc.ple)}</td>
                <td>{mm(res.mc.sd)}</td>
                <td>{res.mc.relAmp.toFixed(2)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
      {model && res && v !== null && (
        <div className="demo-readout">
          <span>
            source: <b>{regionName(model.mesh, v)}</b> (vertex {v})
          </span>
          <span>
            CTF shape vs MNE’s: r = <b>{res.rCtf.toFixed(3)}</b>
          </span>
        </div>
      )}
      <p className="demo-note">
        fsaverage template, 64 electrodes, average reference, sources fixed normal to the cortex; background noise covariance (distributed cortical activity plus sensor
        noise), λ² = 1/9, depth weighting 0.8 except where stated; LCMV with a data covariance of background plus task activity. Maps: absolute value divided by the
        maximum, coloured above 10%. Black: the source; orange: the peak, when it is elsewhere. Spatial dispersion: the RMS distance of the map from the source,
        weighted by its squared values.
      </p>
      <CodeBlock code={psfCtfCode(method, v ?? 0)} title="MNE-Python: the same PSF and CTF" />
    </div>
  );
}
