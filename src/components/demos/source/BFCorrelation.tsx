/**
 * Correlated sources cancel in a beamformer: two sources in the left and right auditory cortex with
 * a correlation slider. The LCMV map (unit-noise-gain, power over noise in dB) loses both sources as
 * the correlation grows; a minimum-norm estimate (dSPM) on the same covariance does not.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider, fmt } from '../ui';
import { vertexDistance, vertexPlace } from '../../../lib/data/sourceModel';
import { backgroundNoiseCov, twoSourceCov } from '../../../lib/dsp/beamformer';
import { filterPower, makeLcmv, makeMinNorm, type LinearInverse } from '../../../lib/dsp/inverse';
import { argmax, labelCentre, useModel } from './bfShared';
import { correlationCode } from './code/beamformers';

type Method = 'lcmv' | 'dspm';
const AMP = 20; // nA·m RMS, each source

export default function BFCorrelation() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { model, error } = useModel('64');
  const [rho, setRho] = useState(0);
  const [method, setMethod] = useState<Method>('lcmv');

  const base = useMemo(() => {
    if (!ready || !model) return null;
    const { mesh, lf, gain } = model;
    const a = labelCentre(mesh, 'transversetemporal', 'lh');
    const b = labelCentre(mesh, 'transversetemporal', 'rh');
    const col = (j: number) => Float64Array.from({ length: lf.nChan }, (_, c) => lf.G[c * lf.nSrc + j]);
    const N = backgroundNoiseCov(gain);
    const dspm = makeMinNorm(gain, N, 'dSPM');
    return { a, b, ga: col(a), gb: col(b), N, dspm, dspmNoise: filterPower(dspm, N) };
  }, [ready, model]);

  const out = useMemo(() => {
    if (!model || !base) return null;
    const C = twoSourceCov(base.ga, base.gb, AMP, AMP, rho, base.N);
    let inv: LinearInverse;
    let pn: Float64Array;
    if (method === 'lcmv') {
      inv = makeLcmv(model.gain, C, base.N, { reg: 0.05 });
      pn = filterPower(inv, base.N);
    } else {
      inv = base.dspm;
      pn = base.dspmNoise;
    }
    const p = filterPower(inv, C);
    const db = new Float32Array(p.length);
    for (let j = 0; j < p.length; j++) db[j] = 10 * Math.log10(p[j] / pn[j]);
    const k = argmax(db);
    return { db, k, atA: db[base.a], atB: db[base.b], max: db[k] };
  }, [model, base, rho, method]);

  const markers = useMemo(
    () =>
      base
        ? [
            { vertex: base.a, color: 'var(--fig-accent)', label: 'source 1', ghost: true },
            { vertex: base.b, color: 'var(--fig-accent)', label: 'source 2', ghost: true },
          ]
        : [],
    [base],
  );

  const controls = (
    <div className="demo-controls">
      <Slider label="Correlation between the two sources" value={rho} min={0} max={1} step={0.01} format={(v) => fmt(v, 2)} onChange={setRho} />
      <Segmented<Method>
        label="Method"
        value={method}
        onChange={setMethod}
        options={[
          { value: 'lcmv', label: 'LCMV beamformer' },
          { value: 'dspm', label: 'dSPM (minimum norm)' },
        ]}
      />
    </div>
  );
  const code = <CodeBlock title="Two correlated sources, LCMV and dSPM on the same covariance" code={correlationCode(rho, method, base ? [base.a, base.b] : [0, 0])} />;
  if (error) return <p className="demo-readout">Could not load the head model: {error}</p>;
  const limits: [number, number] = [0, 6];
  return (
    <div>
      {controls}
      <BrainView
        mesh={model?.mesh ?? null}
        values={out?.db ?? null}
        colormap="sequential"
        limits={limits}
        threshold={0.25 * (out?.max ?? 1)}
        views={['lateral-left', 'lateral-right']}
        columns={2}
        markers={markers}
        colorbar={{ label: 'power over noise', unit: 'dB', format: (v) => fmt(v, 1) }}
        ariaLabel="Map of source power over noise power, left and right hemispheres"
      />
      {model && base && out ? (
        <div className="demo-readout">
          <span>
            left auditory cortex <b>{fmt(out.atA, 2)} dB</b>
          </span>
          <span>
            right auditory cortex <b>{fmt(out.atB, 2)} dB</b>
          </span>
          <span>
            peak <b>{fmt(out.max, 2)} dB</b> in the {vertexPlace(model.mesh, out.k)} ({fmt(100 * Math.min(vertexDistance(model.mesh, out.k, base.a), vertexDistance(model.mesh, out.k, base.b)), 2)} cm from the nearest source)
          </span>
        </div>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
