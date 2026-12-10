/**
 * Multi-source beamformers: the same two correlated Heschl's-gyrus sources as BFCorrelation, scanned
 * with the ordinary LCMV filter, a nulling filter (zero gain at the right Heschl's gyrus for every
 * location) or a dual-source filter (each location passed jointly with its hemispheric mirror
 * partner). A second display shows the price: the extra noise each constrained filter passes.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider, fmt } from '../ui';
import { vertexDistance, vertexPlace } from '../../../lib/data/sourceModel';
import { backgroundNoiseCov, constrainedMap, mirrorPartners, pairEstimate, prepareMulti, twoSourceCov } from '../../../lib/dsp/beamformer';
import { argmax, labelCentre, useDeferred, useModel } from './bfShared';
import { multiSourceCode, type MultiFilter } from './code/beamformers';

type Show = 'power' | 'noise';
const AMP = 20; // nA·m RMS, each source

function median(x: ArrayLike<number>): number {
  const s = Array.from(x).filter(Number.isFinite).sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : NaN;
}

export default function BFMultiSource() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { model, error } = useModel('64');
  const [rho, setRho] = useState(0.95);
  const [filter, setFilter] = useState<MultiFilter>('dual');
  const [show, setShow] = useState<Show>('power');

  const base = useMemo(() => {
    if (!ready || !model) return null;
    const { mesh, lf, gain } = model;
    const a = labelCentre(mesh, 'transversetemporal', 'lh');
    const b = labelCentre(mesh, 'transversetemporal', 'rh');
    const col = (j: number) => Float64Array.from({ length: lf.nChan }, (_, c) => lf.G[c * lf.nSrc + j]);
    const mirror = mirrorPartners(mesh.pos, mesh.nLh, mesh.nVertices);
    const close = Array.from(mirror, (p, j) => vertexDistance(mesh, j, p) < 0.02);
    return { a, b, ga: col(a), gb: col(b), N: backgroundNoiseCov(gain), mirror, close };
  }, [ready, model]);

  const { value: out, busy } = useDeferred(
    model && base
      ? () => {
          const C = twoSourceCov(base.ga, base.gb, AMP, AMP, rho, base.N);
          const prep = prepareMulti(model.gain, C, base.N, { reg: 0.05 });
          const single = constrainedMap(prep, () => []);
          const map = filter === 'single' ? single : filter === 'null' ? constrainedMap(prep, () => [base.b]) : constrainedMap(prep, (j) => [base.mirror[j]]);
          const ratioDb = new Float32Array(map.db.length);
          for (let j = 0; j < ratioDb.length; j++) ratioDb[j] = 10 * Math.log10(map.noiseGain[j] / single.noiseGain[j]);
          const ratio = Array.from(map.noiseGain, (x, j) => x / single.noiseGain[j]);
          const k = argmax(Array.from(map.db, (x) => (Number.isFinite(x) ? x : -Infinity)));
          return {
            db: map.db,
            ratioDb,
            k,
            atA: map.db[base.a],
            atB: map.db[base.b],
            max: map.db[k],
            ratioA: ratio[base.a],
            ratioMed: median(ratio),
            ratioClose: median(ratio.filter((_, j) => base.close[j])),
            pair: filter === 'dual' ? pairEstimate(prep, base.a, base.b) : null,
          };
        }
      : null,
    [model, base, rho, filter],
  );

  const markers = useMemo(
    () =>
      base
        ? [
            { vertex: base.a, color: 'var(--fig-accent)', ghost: true },
            { vertex: base.b, color: filter === 'null' ? 'var(--fig-neg)' : 'var(--fig-accent)', ghost: true },
          ]
        : [],
    [base, filter],
  );

  const controls = (
    <div className="demo-controls">
      <Slider label="Correlation between the two sources" value={rho} min={0} max={1} step={0.01} format={(v) => fmt(v, 2)} onChange={setRho} />
      <Segmented<MultiFilter>
        label="Filter"
        value={filter}
        onChange={setFilter}
        options={[
          { value: 'single', label: 'Single-source' },
          { value: 'null', label: 'Nulling' },
          { value: 'dual', label: 'Dual-source' },
        ]}
      />
      <Segmented<Show>
        label="Show"
        value={show}
        onChange={setShow}
        options={[
          { value: 'power', label: 'Power over noise' },
          { value: 'noise', label: 'Extra noise' },
        ]}
      />
    </div>
  );
  const code = <CodeBlock title="Nulling and dual-source filters with NumPy, on the same forward model and covariance" code={multiSourceCode(rho, filter, base ? [base.a, base.b] : [0, 0])} />;
  if (error) return <p className="demo-readout">Could not load the head model: {error}</p>;
  const power = show === 'power';
  return (
    <div>
      {controls}
      <BrainView
        mesh={model?.mesh ?? null}
        values={out ? (power ? out.db : out.ratioDb) : null}
        colormap="sequential"
        limits={power ? [0, 6] : [0, 10]}
        threshold={power ? 0.25 * (out?.max ?? 1) : 0.5}
        surface="inflated"
        views={['lateral-left', 'lateral-right', 'medial-left', 'medial-right']}
        columns={2}
        markers={markers}
        colorbar={power ? { label: 'power over noise', unit: 'dB', format: (v) => fmt(v, 1) } : { label: 'noise passed, relative to the single-source filter', unit: 'dB', format: (v) => fmt(v, 1) }}
        ariaLabel={power ? 'Map of source power over noise power, lateral and medial views' : 'Map of the extra noise passed by the constrained filter, lateral and medial views'}
      />
      {model && base && out && !busy ? (
        <div className="demo-readout">
          <span>
            left auditory cortex <b>{fmt(out.atA, 2)} dB</b>
          </span>
          <span>
            right auditory cortex <b>{Number.isFinite(out.atB) ? `${fmt(out.atB, 2)} dB` : '—'}</b>
            {filter === 'null' ? ' (the null: this filter has zero gain there)' : ''}
          </span>
          <span>
            peak <b>{fmt(out.max, 2)} dB</b> in the {vertexPlace(model.mesh, out.k)} ({fmt(100 * Math.min(vertexDistance(model.mesh, out.k, base.a), vertexDistance(model.mesh, out.k, base.b)), 2)} cm from the nearest source)
          </span>
          {out.pair && (
            <span>
              correlation of the two outputs at the true pair <b>{fmt(out.pair.rhoSource, 1)}</b> after subtracting the noise they pass ({fmt(out.pair.rho, 1)} raw)
            </span>
          )}
          {filter !== 'single' && (
            <span>
              noise passed vs the single-source filter: <b>×{out.ratioA.toFixed(2)}</b> at the left source, ×{out.ratioMed.toFixed(2)} (median) over the cortex
              {filter === 'dual' ? <>, ×{out.ratioClose.toFixed(2)} for mirror pairs less than 2 cm apart</> : null}
            </span>
          )}
        </div>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
